//! Multi-core Sea-Thru image/video pipeline. Arrays are contiguous HWC float32.
pub mod attenuation;
pub mod backscatter;
pub mod depth;
pub mod illuminant;
pub mod io;
pub mod lm;
pub mod npy;
pub mod postprocess;
pub mod temporal;
pub mod util;
pub mod video;
pub mod video_io;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub max_gain: f32,
    pub z_clip: Option<f32>,
    pub auto_z_clip: bool,
    pub strength: f32,
    pub near_preserve_z: f32,
    pub bluewater_protect: f32,
    pub far_desat_strength: f32,
    pub far_desat_start_frac: f32,
    pub contrast_strength: f32,
    pub camera_matrix_weight: f32,
    pub chroma_denoise_strength: f32,
    pub wb_mode: String,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_gain: 8.0,
            z_clip: None,
            auto_z_clip: false,
            strength: 1.0,
            near_preserve_z: 0.0,
            bluewater_protect: 0.35,
            far_desat_strength: 0.25,
            far_desat_start_frac: 0.65,
            contrast_strength: 0.35,
            camera_matrix_weight: 0.35,
            chroma_denoise_strength: 6.0,
            wb_mode: "gray_world".into(),
        }
    }
}

/// Validated nonempty image. `c` is 1 (range) or 3 (RGB).
#[derive(Clone, Debug)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<f32>,
}
impl Image {
    pub fn new(w: usize, h: usize, c: usize, data: Vec<f32>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            w > 0 && h > 0 && matches!(c, 1..=3),
            "invalid image dimensions"
        );
        anyhow::ensure!(
            w.checked_mul(h).and_then(|n| n.checked_mul(c)) == Some(data.len()),
            "image length does not match shape"
        );
        Ok(Self { w, h, c, data })
    }
    pub fn zeros(w: usize, h: usize, c: usize) -> Self {
        Self::new(w, h, c, vec![0.0; w * h * c]).expect("internal image shape")
    }
    pub fn shape(&self) -> Vec<usize> {
        if self.c == 1 {
            vec![self.h, self.w]
        } else {
            vec![self.h, self.w, self.c]
        }
    }
    pub fn channel(&self, c: usize) -> Vec<f32> {
        self.data.chunks_exact(self.c).map(|p| p[c]).collect()
    }
    pub fn same_size(&self, other: &Self) -> bool {
        self.w == other.w && self.h == other.h
    }
    pub fn validate_finite(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.data.iter().all(|x| x.is_finite()),
            "image contains nonfinite values"
        );
        Ok(())
    }
}
