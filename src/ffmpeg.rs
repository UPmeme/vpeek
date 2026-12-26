use anyhow::{anyhow, bail, Context, Result};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoMeta {
    pub duration_sec: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SilenceSpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
}

/// An in-memory RGB frame decoded directly from FFmpeg's stdout pipe (zero temp disk I/O).
#[derive(Debug, Clone)]
pub struct MemFrame {
    pub index: usize,
    pub timestamp_sec: f64,
    pub image: RgbImage,
}

#[derive(Debug, Clone)]
pub struct DiskFrame {
    pub index: usize,
    pub timestamp_sec: f64,
    pub path: PathBuf,
}

pub fn ensure_ffmpeg() -> Result<()> {
    for bin in ["ffmpeg", "ffprobe"] {
        let ok = Command::new(bin)
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ok {
            bail!(
                "`{bin}` not found in PATH. Install FFmpeg first (e.g., `brew install ffmpeg` or `sudo apt install ffmpeg`)."
            );
        }
    }
    Ok(())
}

pub fn probe_video(video: &Path) -> Result<VideoMeta> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,avg_frame_rate",
            "-of",
            "json",
        ])
        .arg(video)
        .output()
        .context("failed to run ffprobe")?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("ffprobe failed: {}", stderr.trim());
    }

    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let duration_sec = v["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .ok_or_else(|| anyhow!("could not determine video duration"))?;

    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut fps = 30.0_f64;
    let mut has_audio = false;

    if let Some(streams) = v["streams"].as_array() {
        for s in streams {
            match s["codec_type"].as_str() {
                Some("video") if width == 0 => {
                    width = s["width"].as_u64().unwrap_or(0) as u32;
                    height = s["height"].as_u64().unwrap_or(0) as u32;
                    if let Some(rate) = s["avg_frame_rate"].as_str() {
                        fps = parse_fraction(rate).unwrap_or(30.0);
                    }
                }
                Some("audio") => has_audio = true,
                _ => {}
            }
        }
    }

    if width == 0 || height == 0 {
        bail!("no video stream found in {}", video.display());
    }

    Ok(VideoMeta {
        duration_sec,
        width,
        height,
        fps,
        has_audio,
    })
}

fn parse_fraction(s: &str) -> Option<f64> {
    if let Some((a, b)) = s.split_once('/') {
        let num = a.parse::<f64>().ok()?;
        let den = b.parse::<f64>().ok()?;
        if den > 0.0 {
            return Some(num / den);
        }
    }
    s.parse::<f64>().ok()
}

/// Compute exact even dimensions fitting `src_w x src_h` inside `max_edge`.
pub fn fit_even_dims(src_w: u32, src_h: u32, max_edge: u32) -> (u32, u32) {
    let sw = src_w.max(2) as f64;
    let sh = src_h.max(2) as f64;
    let max_dim = sw.max(sh);
    let scale = if max_dim > max_edge as f64 {
        (max_edge as f64) / max_dim
    } else {
        1.0
    };
    let w = (((sw * scale).round() as u32) / 2 * 2).max(2);
    let h = (((sh * scale).round() as u32) / 2 * 2).max(2);
    (w, h)
}

/// Stream decoded RGB frames directly from FFmpeg stdout into memory (zero temp JPEG disk I/O).
pub fn sample_frames_pipe(
    video: &Path,
    meta: &VideoMeta,
    sample_fps: f64,
    max_edge: u32,
    max_sec: Option<f64>,
) -> Result<Vec<MemFrame>> {
    let (out_w, out_h) = fit_even_dims(meta.width, meta.height, max_edge);
    let frame_bytes = (out_w as usize) * (out_h as usize) * 3;
    let vf = format!("fps={sample_fps:.6},scale={out_w}:{out_h}:flags=fast_bilinear");

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if let Some(limit) = max_sec {
        if limit > 0.0 {
            cmd.args(["-t", &format!("{limit:.3}")]);
        }
    }
    cmd.arg("-i")
        .arg(video)
        .args([
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .context("failed to spawn ffmpeg rawvideo pipe")?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("failed to open ffmpeg stdout"))?;

    let mut reader = BufReader::with_capacity(frame_bytes.max(256 * 1024), stdout);
    let mut frames = Vec::new();
    let step_sec = 1.0 / sample_fps;

    loop {
        let mut buf = vec![0_u8; frame_bytes];
        match read_exact_or_eof(&mut reader, &mut buf)? {
            true => {
                let image = RgbImage::from_raw(out_w, out_h, buf)
                    .ok_or_else(|| anyhow!("unexpected frame buffer size"))?;
                let index = frames.len();
                frames.push(MemFrame {
                    index,
                    timestamp_sec: (index as f64) * step_sec,
                    image,
                });
            }
            false => break,
        }
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "ffmpeg pipe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    Ok(frames)
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut read_total = 0_usize;
    while read_total < buf.len() {
        let n = reader.read(&mut buf[read_total..])?;
        if n == 0 {
            if read_total == 0 {
                return Ok(false);
            }
            // Truncated trailing partial frame -> stop cleanly.
            return Ok(false);
        }
        read_total += n;
    }
    Ok(true)
}

/// Fast input-seek extraction of full-resolution frames in [start_sec, end_sec].
pub fn extract_zoom_frames(
    video: &Path,
    start_sec: f64,
    end_sec: f64,
    fps: f64,
    max_width: Option<u32>,
    out_dir: &Path,
) -> Result<Vec<DiskFrame>> {
    let duration = (end_sec - start_sec).max(0.1);
    let vf = match max_width {
        Some(mw) => format!("fps={fps:.6},scale='min(iw,{mw})':-2"),
        None => format!("fps={fps:.6}"),
    };
    let pattern = out_dir.join("zoom_%04d.png");

    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            &format!("{start_sec:.3}"),
            "-t",
            &format!("{duration:.3}"),
            "-i",
        ])
        .arg(video)
        .args(["-vf", &vf])
        .arg(&pattern)
        .output()
        .context("failed to invoke ffmpeg for zoom extraction")?;

    if !out.status.success() {
        bail!(
            "ffmpeg zoom failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }

    let mut paths: Vec<PathBuf> = std::fs::read_dir(out_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("png" | "jpg" | "jpeg")
            )
        })
        .collect();
    paths.sort();

    let step_sec = 1.0 / fps;
    Ok(paths
        .into_iter()
        .enumerate()
        .map(|(i, path)| DiskFrame {
            index: i,
            timestamp_sec: start_sec + (i as f64) * step_sec,
            path,
        })
        .collect())
}

/// Detect audio silence spans via FFmpeg's `silencedetect` filter.
pub fn detect_silence(
    video: &Path,
    noise_db: f64,
    min_dur: f64,
    max_sec: Option<f64>,
) -> Result<Vec<SilenceSpan>> {
    let af = format!("silencedetect=noise={noise_db:.1}dB:d={min_dur:.2}");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-vn"]);
    if let Some(limit) = max_sec {
        if limit > 0.0 {
            cmd.args(["-t", &format!("{limit:.3}")]);
        }
    }
    let out = cmd
        .arg("-i")
        .arg(video)
        .args(["-af", &af, "-f", "null", "-"])
        .output()
        .context("failed to run ffmpeg silencedetect")?;

    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut spans = Vec::new();
    let mut current_start: Option<f64> = None;

    for line in stderr.lines() {
        if let Some(pos) = line.find("silence_start:") {
            let val = line[pos + "silence_start:".len()..]
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok());
            current_start = val;
        } else if let Some(pos) = line.find("silence_end:") {
            let rest = &line[pos + "silence_end:".len()..];
            let end = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok());
            if let (Some(start), Some(end_val)) = (current_start.take(), end) {
                spans.push(SilenceSpan {
                    start_sec: (start * 100.0).round() / 100.0,
                    end_sec: (end_val * 100.0).round() / 100.0,
                    duration_sec: ((end_val - start) * 100.0).round() / 100.0,
                });
            }
        }
    }
    Ok(spans)
}

/// Parse flexible timestamp strings like "90", "01:30", or "00:01:30.5".
pub fn parse_timestamp(s: &str) -> Result<f64> {
    let s = s.trim();
    let parts: Vec<&str> = s.split(':').collect();
    match parts.len() {
        1 => parts[0]
            .parse::<f64>()
            .map_err(|_| anyhow!("invalid timestamp `{s}`")),
        2 => {
            let m: f64 = parts[0].parse()?;
            let sec: f64 = parts[1].parse()?;
            Ok(m * 60.0 + sec)
        }
        3 => {
            let h: f64 = parts[0].parse()?;
            let m: f64 = parts[1].parse()?;
            let sec: f64 = parts[2].parse()?;
            Ok(h * 3600.0 + m * 60.0 + sec)
        }
        _ => bail!("invalid timestamp `{s}`"),
    }
}

pub fn format_ts(sec: f64) -> String {
    let total = sec.max(0.0).round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_timestamps() {
        assert!((parse_timestamp("45").unwrap() - 45.0).abs() < 1e-6);
        assert!((parse_timestamp("01:26").unwrap() - 86.0).abs() < 1e-6);
        assert!((parse_timestamp("01:02:03.5").unwrap() - 3723.5).abs() < 1e-6);
    }

    #[test]
    fn format_timestamps() {
        assert_eq!(format_ts(86.0), "01:26");
        assert_eq!(format_ts(3723.0), "01:02:03");
    }

    #[test]
    fn fit_even_dims_preserves_aspect_and_parity() {
        let (w, h) = fit_even_dims(1920, 1080, 360);
        assert_eq!((w, h), (360, 202));
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
    }
}
