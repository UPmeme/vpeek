use crate::ffmpeg::MemFrame;
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const THUMB_W: u32 = 96;
const THUMB_H: u32 = 54;

#[derive(Debug, Clone)]
pub struct FrameAnalysis {
    pub index: usize,
    pub timestamp_sec: f64,
    pub dhash: u64,
    pub roi_luma: Vec<u8>,
    pub is_black: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FrameDelta {
    pub hamming: u32,
    pub mae: f32,
    pub local_spike: f32,
    pub novelty: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectedKeyframe {
    pub tile_id: usize,
    pub frame_index: usize,
    pub timestamp_sec: f64,
    pub timestamp_fmt: String,
    pub delta_from_prev_selected: FrameDelta,
}

/// Analyze all in-memory frames in parallel using Rayon (zero disk I/O).
pub fn analyze_mem_frames(
    frames: &[MemFrame],
    ignore_top: f32,
    ignore_bottom: f32,
    black_luma_thresh: f32,
) -> Vec<FrameAnalysis> {
    let ignore_top = ignore_top.clamp(0.0, 0.45);
    let ignore_bottom = ignore_bottom.clamp(0.0, 0.45);

    frames
        .par_iter()
        .map(|f| {
            analyze_rgb(
                f.index,
                f.timestamp_sec,
                &f.image,
                ignore_top,
                ignore_bottom,
                black_luma_thresh,
            )
        })
        .collect()
}

fn analyze_rgb(
    index: usize,
    timestamp_sec: f64,
    rgb: &RgbImage,
    ignore_top: f32,
    ignore_bottom: f32,
    black_luma_thresh: f32,
) -> FrameAnalysis {
    let gray_full = DynamicImage::ImageRgb8(rgb.clone()).grayscale();

    // Crop optional vertical ROI (e.g. ignore bottom subtitle band when explicitly requested).
    let (gw, gh) = (gray_full.width(), gray_full.height());
    let y0 = ((gh as f32) * ignore_top).round() as u32;
    let y1 = ((gh as f32) * (1.0 - ignore_bottom))
        .round()
        .clamp((y0 + 1) as f32, gh as f32) as u32;
    let roi = if y0 > 0 || y1 < gh {
        gray_full.crop_imm(0, y0, gw, y1.saturating_sub(y0).max(1))
    } else {
        gray_full
    };

    // 9x8 grayscale for 64-bit difference hash (dHash).
    let dh_img = roi.resize_exact(9, 8, FilterType::Triangle).into_luma8();
    let mut dhash = 0_u64;
    let mut bit = 0_u32;
    for y in 0..8_u32 {
        for x in 0..8_u32 {
            let left = dh_img.get_pixel(x, y)[0];
            let right = dh_img.get_pixel(x + 1, y)[0];
            if left > right {
                dhash |= 1_u64 << bit;
            }
            bit += 1;
        }
    }

    // 96x54 grayscale for MAE, local spike detection, and black-frame detection.
    let thumb = roi
        .resize_exact(THUMB_W, THUMB_H, FilterType::Triangle)
        .into_luma8();
    let roi_luma = thumb.into_raw();

    let n = roi_luma.len().max(1) as f32;
    let mean_luma = roi_luma.iter().map(|&p| p as f32).sum::<f32>() / n;
    let var = roi_luma
        .iter()
        .map(|&p| {
            let d = p as f32 - mean_luma;
            d * d
        })
        .sum::<f32>()
        / n;
    let luma_std = var.sqrt();
    // Require 99th-percentile brightness to also be near-black so dark-theme UIs with bright
    // text/charts are never misclassified as black flash frames.
    let mut sorted = roi_luma.clone();
    sorted.sort_unstable();
    let p99 = sorted[(sorted.len() * 99 / 100).min(sorted.len().saturating_sub(1))];
    let is_black = mean_luma <= black_luma_thresh && luma_std <= 9.0 && p99 < 28;

    FrameAnalysis {
        index,
        timestamp_sec,
        dhash,
        roi_luma,
        is_black,
    }
}

pub fn compute_delta(a: &FrameAnalysis, b: &FrameAnalysis) -> FrameDelta {
    let hamming = (a.dhash ^ b.dhash).count_ones();
    let len = a.roi_luma.len().min(b.roi_luma.len()).max(1);
    let mut sum_abs = 0_u64;
    let mut spike_pixels = 0_u64;
    for i in 0..len {
        let diff = (a.roi_luma[i] as i32 - b.roi_luma[i] as i32).unsigned_abs();
        sum_abs += diff as u64;
        if diff >= 32 {
            spike_pixels += 1;
        }
    }
    let mae = (sum_abs as f32) / (len as f32);
    let local_spike = (spike_pixels as f32) / (len as f32);
    let novelty = mae + (hamming as f32) * 0.85 + local_spike * 70.0;
    FrameDelta {
        hamming,
        mae: (mae * 100.0).round() / 100.0,
        local_spike: (local_spike * 1000.0).round() / 1000.0,
        novelty: (novelty * 100.0).round() / 100.0,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SelectionParams {
    pub max_frames: usize,
    pub mae_threshold: f32,
    pub dhash_threshold: u32,
    pub spike_threshold: f32,
}

impl Default for SelectionParams {
    fn default() -> Self {
        Self {
            max_frames: 16,
            mae_threshold: 4.5,
            dhash_threshold: 7,
            spike_threshold: 0.025,
        }
    }
}

/// Content-aware keyframe deduplication & novelty selection.
pub fn select_keyframes(
    analyses: &[FrameAnalysis],
    params: SelectionParams,
) -> Vec<SelectedKeyframe> {
    if analyses.is_empty() {
        return Vec::new();
    }

    let max_frames = params.max_frames.max(1);
    let mut candidates: Vec<(usize, FrameDelta)> = Vec::new();

    let zero_delta = FrameDelta {
        hamming: 64,
        mae: 255.0,
        local_spike: 1.0,
        novelty: 999.0,
    };
    candidates.push((0, zero_delta));
    let mut last_kept = 0_usize;

    for i in 1..analyses.len() {
        let d = compute_delta(&analyses[last_kept], &analyses[i]);
        let is_novel = d.mae >= params.mae_threshold
            || d.hamming >= params.dhash_threshold
            || d.local_spike >= params.spike_threshold;
        if is_novel {
            candidates.push((i, d));
            last_kept = i;
        }
    }

    if candidates.len() == 1 && analyses.len() > 1 {
        let last = analyses.len() - 1;
        let d = compute_delta(&analyses[0], &analyses[last]);
        candidates.push((last, d));
    }

    let chosen_indices: Vec<(usize, FrameDelta)> = if candidates.len() <= max_frames {
        candidates
    } else {
        let mut chosen: Vec<(usize, FrameDelta)> = Vec::with_capacity(max_frames);
        chosen.push(candidates[0]);
        if max_frames >= 2 {
            chosen.push(*candidates.last().unwrap());
        }
        let middle = &candidates[1..candidates.len().saturating_sub(1)];
        let need = max_frames.saturating_sub(chosen.len());

        let mut ranked: Vec<(usize, FrameDelta)> = middle.to_vec();
        ranked.sort_by(|a, b| {
            b.1.novelty
                .partial_cmp(&a.1.novelty)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let total_dur = analyses
            .last()
            .map(|a| a.timestamp_sec)
            .unwrap_or(1.0)
            .max(1.0);
        let min_gap = (total_dur / (max_frames as f64 * 2.2)).min(1.5);

        let mut picked_middle: Vec<(usize, FrameDelta)> = Vec::with_capacity(need);
        for cand in &ranked {
            if picked_middle.len() >= need {
                break;
            }
            let ts = analyses[cand.0].timestamp_sec;
            let too_close = picked_middle
                .iter()
                .any(|p| (analyses[p.0].timestamp_sec - ts).abs() < min_gap);
            if !too_close {
                picked_middle.push(*cand);
            }
        }
        if picked_middle.len() < need {
            for cand in &ranked {
                if picked_middle.len() >= need {
                    break;
                }
                if !picked_middle.iter().any(|p| p.0 == cand.0) {
                    picked_middle.push(*cand);
                }
            }
        }

        chosen.extend(picked_middle);
        chosen.sort_by_key(|(idx, _)| *idx);
        chosen
    };

    chosen_indices
        .into_iter()
        .enumerate()
        .map(|(tile_i, (idx, delta))| {
            let a = &analyses[idx];
            SelectedKeyframe {
                tile_id: tile_i + 1,
                frame_index: a.index,
                timestamp_sec: (a.timestamp_sec * 100.0).round() / 100.0,
                timestamp_fmt: crate::ffmpeg::format_ts(a.timestamp_sec),
                delta_from_prev_selected: delta,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_frame(index: usize, ts: f64, luma_val: u8, dhash: u64) -> FrameAnalysis {
        FrameAnalysis {
            index,
            timestamp_sec: ts,
            dhash,
            roi_luma: vec![luma_val; (THUMB_W * THUMB_H) as usize],
            is_black: luma_val < 12,
        }
    }

    #[test]
    fn deduplicates_static_runs_and_catches_scene_changes() {
        let mut frames = Vec::new();
        for i in 0..10 {
            frames.push(fake_frame(i, i as f64, 50, 0x00FF_00FF));
        }
        frames.push(fake_frame(10, 10.0, 180, 0xFF00_FF00));
        for i in 11..20 {
            frames.push(fake_frame(i, i as f64, 180, 0xFF00_FF00));
        }
        frames.push(fake_frame(20, 20.0, 230, 0xAAAA_5555));
        frames.push(fake_frame(21, 21.0, 180, 0xFF00_FF00));

        let selected = select_keyframes(&frames, SelectionParams::default());
        let idxs: Vec<usize> = selected.iter().map(|s| s.frame_index).collect();
        assert_eq!(idxs, vec![0, 10, 20, 21]);
    }
}
