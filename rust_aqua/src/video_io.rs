//! FFmpeg RGB24 pipes. Stderr is drained concurrently to prevent pipe deadlocks.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread::{self, JoinHandle},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub nb_frames: usize,
    pub has_audio: bool,
    pub color_space: String,
    pub color_transfer: String,
    pub color_primaries: String,
    #[serde(default)]
    pub codec_name: String,
    #[serde(default)]
    pub pix_fmt: String,
}
pub fn probe_video(path: &Path) -> Result<VideoInfo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("start ffprobe")?;
    ensure!(
        out.status.success(),
        "ffprobe: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = json["streams"]
        .as_array()
        .context("missing video streams")?;
    let v = streams
        .iter()
        .find(|v| v["codec_type"] == "video")
        .context("no video stream")?;
    let rate = |name: &str| -> Option<f64> {
        let (n, d) = v[name].as_str()?.split_once('/')?;
        let rate = n.parse::<f64>().ok()? / d.parse::<f64>().ok()?;
        (rate.is_finite() && rate > 0.0).then_some(rate)
    };
    let fps = rate("avg_frame_rate")
        .or_else(|| rate("r_frame_rate"))
        .unwrap_or(30.0);
    let duration = v["duration"]
        .as_str()
        .or(json["format"]["duration"].as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let count = v["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| (duration * fps).round() as usize);
    let tag = |name: &str| v[name].as_str().unwrap_or("unknown").to_owned();
    let info = VideoInfo {
        width: v["width"].as_u64().context("missing width")? as usize,
        height: v["height"].as_u64().context("missing height")? as usize,
        fps,
        nb_frames: count,
        has_audio: streams.iter().any(|s| s["codec_type"] == "audio"),
        color_space: tag("color_space"),
        color_transfer: tag("color_transfer"),
        color_primaries: tag("color_primaries"),
        codec_name: tag("codec_name"),
        pix_fmt: tag("pix_fmt"),
    };
    ensure!(
        info.width > 0
            && info.height > 0
            && info
                .width
                .checked_mul(info.height)
                .and_then(|n| n.checked_mul(3))
                .is_some(),
        "invalid video dimensions"
    );
    Ok(info)
}
fn drain(child: &mut Child) -> JoinHandle<Vec<u8>> {
    let mut stderr = child.stderr.take().expect("piped stderr");
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.read_to_end(&mut bytes);
        bytes
    })
}
fn checked_wait(child: &mut Child, stderr: &mut Option<JoinHandle<Vec<u8>>>) -> Result<()> {
    let status = child.wait()?;
    let bytes = stderr
        .take()
        .map(|t| t.join().unwrap_or_default())
        .unwrap_or_default();
    ensure!(
        status.success(),
        "ffmpeg exited {status}: {}",
        String::from_utf8_lossy(&bytes)
    );
    Ok(())
}
pub struct VideoReader {
    pub info: VideoInfo,
    child: Child,
    stdout: BufReader<ChildStdout>,
    stderr: Option<JoinHandle<Vec<u8>>>,
    ended: bool,
}
impl VideoReader {
    pub fn open(path: &Path) -> Result<Self> {
        let info = probe_video(path)?;
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args([
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("start ffmpeg decoder")?;
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let stderr = Some(drain(&mut child));
        Ok(Self {
            info,
            child,
            stdout,
            stderr,
            ended: false,
        })
    }
    pub fn read_frame(&mut self) -> Result<Option<Vec<u8>>> {
        if self.ended {
            return Ok(None);
        }
        let mut bytes = vec![0; self.info.width * self.info.height * 3];
        let mut n = 0;
        while n < bytes.len() {
            match self.stdout.read(&mut bytes[n..]) {
                Ok(0) => {
                    self.ended = true;
                    checked_wait(&mut self.child, &mut self.stderr)?;
                    ensure!(n == 0, "incomplete RGB frame");
                    return Ok(None);
                }
                Ok(count) => n += count,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(bytes))
    }
}
impl Drop for VideoReader {
    fn drop(&mut self) {
        if !self.ended {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        if let Some(t) = self.stderr.take() {
            let _ = t.join();
        }
    }
}
pub struct VideoWriter {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr: Option<JoinHandle<Vec<u8>>>,
    frame_bytes: usize,
    finished: bool,
}
impl VideoWriter {
    pub fn create(
        path: &Path,
        info: &VideoInfo,
        source: Option<&Path>,
        crf: u8,
        preset: &str,
    ) -> Result<Self> {
        ensure!(
            info.width % 2 == 0 && info.height % 2 == 0,
            "yuv420p requires even video dimensions"
        );
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", info.width, info.height),
            "-r",
            &format!("{:.12}", info.fps),
            "-i",
            "-",
        ]);
        if let Some(src) = source.filter(|_| info.has_audio) {
            cmd.arg("-i").arg(src).args([
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:a",
                "copy",
                "-shortest",
            ]);
        }
        let known = |s: &str| !matches!(s, "unknown" | "unspecified" | "");
        let space = if known(&info.color_space) {
            info.color_space.as_str()
        } else {
            "bt709"
        };
        let transfer = if space == "bt709" || !known(&info.color_transfer) {
            "bt709"
        } else {
            &info.color_transfer
        };
        let primaries = if space == "bt709" || !known(&info.color_primaries) {
            "bt709"
        } else {
            &info.color_primaries
        };
        let filter = format!(
            "scale=out_color_matrix={space}:out_range=tv,setparams=color_primaries={primaries}:color_trc={transfer}:colorspace={space}"
        );
        cmd.args([
            "-vf",
            &filter,
            "-colorspace",
            space,
            "-color_trc",
            transfer,
            "-color_primaries",
            primaries,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            &crf.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("start ffmpeg encoder")?;
        let stdin = Some(BufWriter::new(child.stdin.take().unwrap()));
        let stderr = Some(drain(&mut child));
        Ok(Self {
            child,
            stdin,
            stderr,
            frame_bytes: info.width * info.height * 3,
            finished: false,
        })
    }
    pub fn write(&mut self, rgb: &[u8]) -> Result<()> {
        ensure!(rgb.len() == self.frame_bytes, "frame size mismatch");
        self.stdin
            .as_mut()
            .context("writer finished")?
            .write_all(rgb)?;
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        let flushed = self.stdin.take().map(|mut s| s.flush()).transpose();
        let result = checked_wait(&mut self.child, &mut self.stderr);
        self.finished = true;
        result?;
        flushed?;
        Ok(())
    }
}
impl Drop for VideoWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            self.stdin.take();
            let _ = self.child.wait();
            if let Some(t) = self.stderr.take() {
                let _ = t.join();
            }
        }
    }
}
