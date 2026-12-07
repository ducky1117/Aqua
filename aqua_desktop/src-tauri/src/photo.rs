use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use rust_aqua::{
    Config, Image, attenuation, backscatter,
    depth::{self, DepthSession},
    illuminant, io,
    util::resize_area,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Instant,
};

pub type TuneParams = Config;

pub fn validate(p: &TuneParams) -> Result<()> {
    ensure!(
        p.max_gain.is_finite() && (1.0..=256.0).contains(&p.max_gain),
        "max_gain must be in [1,256]"
    );
    ensure!(
        p.z_clip.is_none_or(|z| z.is_finite() && z > 0.0),
        "z_clip must be positive"
    );
    for v in [
        p.strength,
        p.bluewater_protect,
        p.far_desat_strength,
        p.far_desat_start_frac,
        p.contrast_strength,
        p.camera_matrix_weight,
    ] {
        ensure!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "strengths must be in [0,1]"
        );
    }
    ensure!(
        p.near_preserve_z.is_finite() && p.near_preserve_z >= 0.0,
        "invalid near_preserve_z"
    );
    ensure!(
        p.chroma_denoise_strength.is_finite() && (0.0..=256.0).contains(&p.chroma_denoise_strength),
        "invalid denoise"
    );
    ensure!(
        ["gray_world", "percentile", "none"].contains(&p.wb_mode.as_str()),
        "invalid wb_mode"
    );
    Ok(())
}

#[derive(Clone, Serialize)]
pub struct PhotoTelemetry {
    pub photo_id: String,
    pub path: String,
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub preview_width: usize,
    pub preview_height: usize,
    pub cache_hit: bool,
    pub fit_count: usize,
    pub provider: String,
    pub timings_sec: BTreeMap<String, f64>,
    pub backscatter: backscatter::Params,
    pub atten: attenuation::Params,
    pub original_jpeg_b64: String,
    pub depth_jpeg_b64: String,
}
#[derive(Serialize)]
pub struct RenderResult {
    pub jpeg_b64: String,
    pub render_ms: f64,
    pub width: usize,
    pub height: usize,
    pub gain_cap_fraction: f64,
    pub water_mask_mean: f64,
}
#[derive(Serialize)]
pub struct SaveResult {
    pub output_path: String,
    pub width: usize,
    pub height: usize,
    pub elapsed_sec: f64,
}

struct Tier {
    linear: Image,
    preview: Vec<u8>,
    guide: Image,
    depth: Image,
    direct: Image,
}
impl Tier {
    fn new(
        linear: Image,
        preview: Vec<u8>,
        depth: Image,
        bs: &backscatter::Params,
    ) -> Result<Self> {
        let guide = Image::new(
            linear.w,
            linear.h,
            3,
            preview.iter().map(|&x| x as f32 / 255.0).collect(),
        )?;
        let direct = backscatter::remove_backscatter(&linear, &depth, bs).0;
        Ok(Self {
            linear,
            preview,
            guide,
            depth,
            direct,
        })
    }
    fn scaled(&self, edge: usize, bs: &backscatter::Params) -> Result<Self> {
        let scale = (edge as f64 / self.linear.w.max(self.linear.h) as f64).min(1.0);
        let w = (self.linear.w as f64 * scale).round().max(1.0) as usize;
        let h = (self.linear.h as f64 * scale).round().max(1.0) as usize;
        let guide = resize_area(&self.guide, w, h);
        Self::new(
            resize_area(&self.linear, w, h),
            guide
                .data
                .iter()
                .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                .collect(),
            resize_area(&self.depth, w, h),
            bs,
        )
    }
}
struct Photo {
    full: Tier,
    preview: Tier,
    draft: Tier,
    camera_matrix: Option<[[f32; 3]; 3]>,
    atten: attenuation::Params,
    masks: HashMap<(String, u32), Image>,
    telemetry: PhotoTelemetry,
    model_key: (PathBuf, String, bool),
}
impl Photo {
    fn render(&mut self, tier: &str, p: &TuneParams) -> Result<(Vec<u8>, f64, f64, usize, usize)> {
        validate(p)?;
        let t = match tier {
            "draft" => &self.draft,
            "preview" => &self.preview,
            "full" => &self.full,
            _ => anyhow::bail!("tier must be draft or preview"),
        };
        let key = (tier.to_owned(), p.far_desat_start_frac.to_bits());
        // Bounded even if a slider visits every floating point value.
        if self.masks.len() >= 12 && !self.masks.contains_key(&key) {
            self.masks.clear();
        }
        let mask = self.masks.entry(key).or_insert_with(|| {
            attenuation::compute_open_water_mask(
                &t.linear,
                &t.direct,
                &t.depth,
                p.far_desat_start_frac,
                &t.guide,
            )
        });
        let (recovered, gain) = recover_cached(&t.direct, &t.depth, &self.atten, &t.linear, p);
        let rgb = crate::finish::photo_finish(
            &recovered,
            &t.depth,
            mask,
            &t.preview,
            self.camera_matrix,
            p,
        );
        let mean = mask.data.iter().map(|&v| v as f64).sum::<f64>() / mask.data.len() as f64;
        Ok((
            rgb,
            gain.iter().sum::<f64>() / 3.0,
            mean,
            t.linear.w,
            t.linear.h,
        ))
    }
}

/// Same photo recovery equations as the engine, fusing gain diagnostics into
/// the parallel pixel pass and skipping exactly zero noise/protection weights.
/// This avoids the engine CLI's serial second exponential pass during tuning.
pub fn recover_cached(
    direct: &Image,
    depth: &Image,
    params: &attenuation::Params,
    original: &Image,
    cfg: &TuneParams,
) -> (Image, [f64; 3]) {
    use rust_aqua::util::{percentile, smooth};
    let cap = cfg
        .z_clip
        .or_else(|| cfg.auto_z_clip.then(|| percentile(&depth.data, 95.) as f32));
    let far = attenuation::far_depth_weight(depth, cfg.far_desat_start_frac);
    let mut out = direct.clone();
    let counts = out
        .data
        .par_chunks_mut(3)
        .enumerate()
        .map(|(i, p)| {
            let z = cap.map_or(depth.data[i], |c| depth.data[i].min(c));
            let raw: [f32; 3] = std::array::from_fn(|c| {
                (attenuation::evaluate_attenuation(z, &params[c]) * z)
                    .clamp(0., 15.)
                    .exp()
            });
            let counts = raw.map(|v| usize::from(v > 0.95 * cfg.max_gain));
            let mut gain = [1.; 3];
            if cfg.max_gain > 1. {
                let knee = (0.75 * cfg.max_gain).max(1.);
                let headroom = (cfg.max_gain - knee).max(1e-6);
                gain = raw.map(|v| {
                    if v > knee {
                        knee + headroom * ((v - knee) / headroom).tanh()
                    } else {
                        v
                    }
                });
                let ratio = p[0] / p[1].max(p[2]).max(1e-5);
                let noise = smooth(
                    ((0.008 - p[0]) / 0.008).clamp(0., 1.) * ((0.12 - ratio) / 0.12).clamp(0., 1.),
                );
                if noise > 0. {
                    let red_log = gain[0].ln();
                    let mean_log = (red_log + gain[1].ln() + gain[2].ln()) / 3.;
                    gain[0] *= (-noise * (red_log - mean_log).max(0.)).exp();
                }
                if cfg.bluewater_protect > 0. {
                    let orig = &original.data[3 * i..3 * i + 3];
                    let ratio = orig[0].max(0.) / orig[1].max(orig[2]).max(1e-5);
                    let weight =
                        cfg.bluewater_protect * far.data[i] * smooth((0.35 - ratio) / 0.30);
                    if weight > 0. {
                        let target = gain[1].min(gain[2]).min(gain[0].max(1.).sqrt());
                        gain[0] -= weight * (gain[0] - target).max(0.);
                        gain[1] -= 0.5 * weight * (gain[1] - gain[2]).max(0.);
                    }
                }
                if cfg.near_preserve_z > 0. {
                    let t = smooth(depth.data[i] / cfg.near_preserve_z);
                    for g in &mut gain {
                        *g = 1. + (*g - 1.) * t;
                    }
                }
            }
            for c in 0..3 {
                p[c] = ((1. - cfg.strength) * original.data[3 * i + c]
                    + cfg.strength * p[c] * gain[c])
                    .max(0.);
            }
            counts
        })
        .reduce(|| [0usize; 3], |a, b| std::array::from_fn(|c| a[c] + b[c]));
    (out, counts.map(|n| n as f64 / depth.data.len() as f64))
}

#[derive(Default)]
pub struct PhotoCache {
    photos: HashMap<String, Photo>,
    lru: VecDeque<String>,
    session: Option<DepthSession>,
    session_key: Option<(PathBuf, String)>,
    fit_count: usize,
}
pub fn photo_id(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}
impl PhotoCache {
    pub fn contains(&self, path: &Path) -> bool {
        self.photos.contains_key(&photo_id(path))
    }
    pub fn evict(&mut self, id: &str) -> bool {
        let mut removed = self.photos.remove(id).is_some();
        self.lru.retain(|p| p != id);
        if !removed {
            if let Ok(canon) = std::fs::canonicalize(Path::new(id)) {
                let cid = photo_id(&canon);
                removed = self.photos.remove(&cid).is_some();
                self.lru.retain(|p| p != &cid);
            }
        }
        removed
    }
    pub fn clear(&mut self) -> usize {
        let count = self.photos.len();
        self.photos.clear();
        self.lru.clear();
        count
    }
    fn touch(&mut self, id: &str) {
        self.lru.retain(|p| p != id);
        self.lru.push_back(id.into());
    }
    pub fn load(
        &mut self,
        path: &Path,
        model: Option<&Path>,
        provider: &str,
        refit: bool,
        mock: bool,
    ) -> Result<PhotoTelemetry> {
        let start = Instant::now();
        let path = std::fs::canonicalize(path).context("open photo")?;
        let id = photo_id(&path);
        let key = (
            model.unwrap_or(Path::new("")).to_path_buf(),
            provider.into(),
            mock,
        );
        if !refit && self.photos.get(&id).is_some_and(|p| p.model_key == key) {
            self.touch(&id);
            let mut t = self.photos[&id].telemetry.clone();
            t.cache_hit = true;
            return Ok(t);
        }
        let mut timings = BTreeMap::new();
        let loaded = io::load(&path)?;
        timings.insert("load".into(), start.elapsed().as_secs_f64());
        let (w, h) = (loaded.linear.w, loaded.linear.h);
        let t = Instant::now();
        let depth = if mock {
            depth::mock_depth(w, h)?
        } else {
            let model = model.context("Depth Anything ONNX model required")?;
            let sk = (model.to_path_buf(), provider.to_owned());
            if self.session_key.as_ref() != Some(&sk) {
                self.session = Some(DepthSession::load(model, thread_count(), provider)?);
                self.session_key = Some(sk);
            }
            self.session
                .as_mut()
                .context("depth session unavailable")?
                .infer(&loaded.preview, w, h)?
        };
        timings.insert("depth".into(), t.elapsed().as_secs_f64());
        let t = Instant::now();
        // Fit at a bounded resolution; all render tiers share these optical parameters.
        let scale = (640.0 / w.max(h) as f64).min(1.0);
        let (fw, fh) = (
            (w as f64 * scale).round().max(1.0) as usize,
            (h as f64 * scale).round().max(1.0) as usize,
        );
        let src = resize_area(&loaded.linear, fw, fh);
        let z = resize_area(&depth, fw, fh);
        let bs = backscatter::fit_backscatter(&backscatter::sample_dark_pixels(&src, &z)?)?;
        let direct = backscatter::remove_backscatter(&src, &z, &bs).0;
        let atten =
            attenuation::fit_attenuation(&illuminant::estimate_illuminant(&direct, &z), &z)?;
        self.fit_count += 1;
        timings.insert("fit".into(), t.elapsed().as_secs_f64());
        let full = Tier::new(loaded.linear, loaded.preview, depth, &bs)?;
        let preview = full.scaled(1280, &bs)?;
        let draft = full.scaled(640, &bs)?;
        let original_jpeg_b64 = jpeg(&preview.preview, preview.linear.w, preview.linear.h)?;
        let depth_jpeg_b64 = inferno_jpeg(&preview.depth)?;
        timings.insert("total".into(), start.elapsed().as_secs_f64());
        let telemetry = PhotoTelemetry {
            photo_id: id.clone(),
            path: id.clone(),
            name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            width: w,
            height: h,
            preview_width: preview.linear.w,
            preview_height: preview.linear.h,
            cache_hit: false,
            fit_count: self.fit_count,
            provider: if mock {
                "mock".into()
            } else {
                self.session.as_ref().unwrap().provider.clone()
            },
            timings_sec: timings,
            backscatter: bs,
            atten,
            original_jpeg_b64,
            depth_jpeg_b64,
        };
        let mut photo = Photo {
            full,
            preview,
            draft,
            camera_matrix: loaded.camera_matrix,
            atten,
            masks: HashMap::new(),
            telemetry: telemetry.clone(),
            model_key: key,
        };
        for (name, tier) in [("draft", &photo.draft), ("preview", &photo.preview)] {
            photo.masks.insert(
                (name.into(), 0.65f32.to_bits()),
                attenuation::compute_open_water_mask(
                    &tier.linear,
                    &tier.direct,
                    &tier.depth,
                    0.65,
                    &tier.guide,
                ),
            );
        }
        self.photos.insert(id.clone(), photo);
        self.touch(&id);
        while self.lru.len() > 2 {
            if let Some(old) = self.lru.pop_front() {
                self.photos.remove(&old);
            }
        }
        Ok(telemetry)
    }
    pub fn render(&mut self, id: &str, tier: &str, p: &TuneParams) -> Result<RenderResult> {
        static RENDER_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
        let pool = RENDER_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(thread_count().min(4))
                .thread_name(|i| format!("aqua-render-{i}"))
                .build()
                .expect("create photo render pool")
        });
        pool.install(|| self.render_inner(id, tier, p))
    }
    fn render_inner(&mut self, id: &str, tier: &str, p: &TuneParams) -> Result<RenderResult> {
        ensure!(["draft", "preview"].contains(&tier), "invalid render tier");
        ensure!(self.photos.contains_key(id), "photo evicted; load it again");
        let start = Instant::now();
        self.touch(id);
        let photo = self
            .photos
            .get_mut(id)
            .context("photo evicted; load it again")?;
        let (rgb, gain, mean, w, h) = photo.render(tier, p)?;
        let jpeg_b64 = jpeg(&rgb, w, h)?;
        Ok(RenderResult {
            jpeg_b64,
            render_ms: start.elapsed().as_secs_f64() * 1000.0,
            width: w,
            height: h,
            gain_cap_fraction: gain,
            water_mask_mean: mean,
        })
    }
    pub fn save(&mut self, id: &str, path: &Path, p: &TuneParams) -> Result<SaveResult> {
        let start = Instant::now();
        ensure!(self.photos.contains_key(id), "photo evicted; load it again");
        let ext = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        ensure!(
            ["png", "jpg", "jpeg"].contains(&ext.as_str()),
            "save as JPEG or PNG"
        );
        let canonical_output = if path.exists() {
            std::fs::canonicalize(path)?
        } else {
            path.to_path_buf()
        };
        ensure!(
            canonical_output != Path::new(id),
            "output must differ from source photo"
        );
        self.touch(id);
        let photo = self
            .photos
            .get_mut(id)
            .context("photo evicted; load it again")?;
        let (rgb, _, _, w, h) = photo.render("full", p)?;
        io::save(path, w, h, &rgb)?;
        Ok(SaveResult {
            output_path: path.to_string_lossy().into_owned(),
            width: w,
            height: h,
            elapsed_sec: start.elapsed().as_secs_f64(),
        })
    }
}
pub fn thread_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16)
}
pub fn jpeg(rgb: &[u8], w: usize, h: usize) -> Result<String> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 88).encode(
        rgb,
        w as u32,
        h as u32,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(STANDARD.encode(bytes))
}
pub fn inferno_jpeg(depth: &Image) -> Result<String> {
    let lo = depth.data.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = depth.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let stops: [[f32; 3]; 9] = [
        [0., 0., 4.],
        [31., 12., 72.],
        [85., 15., 109.],
        [136., 34., 106.],
        [186., 54., 85.],
        [227., 89., 51.],
        [249., 140., 10.],
        [249., 201., 50.],
        [252., 255., 164.],
    ];
    let rgb: Vec<u8> = depth
        .data
        .iter()
        .flat_map(|v| {
            let x = ((v - lo) / (hi - lo).max(1e-6)).clamp(0., 1.) * 8.;
            let i = (x as usize).min(7);
            let f = x - i as f32;
            std::array::from_fn::<_, 3, _>(|c| {
                (stops[i][c] * (1. - f) + stops[i + 1][c] * f).round() as u8
            })
        })
        .collect();
    jpeg(&rgb, depth.w, depth.h)
}
