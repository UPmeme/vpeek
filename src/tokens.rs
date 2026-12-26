use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Vision token billing profile for major multimodal models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelProfile {
    Claude,
    Openai,
    Gemini,
}

impl ModelProfile {
    pub fn display_name(self) -> &'static str {
        match self {
            ModelProfile::Claude => "Claude Vision",
            ModelProfile::Openai => "OpenAI Vision (high)",
            ModelProfile::Gemini => "Gemini Vision",
        }
    }

    /// Estimate vision tokens for a single image of (width x height) under official tiling/scaling rules.
    pub fn estimate_image_tokens(self, width: u32, height: u32) -> u64 {
        let (w, h) = (width.max(1) as f64, height.max(1) as f64);
        match self {
            // Anthropic: downscales so max dimension <= 1568 and total pixels <= ~1.15MP (~1600 tokens).
            // Formula: ceil((w * h) / 750).
            ModelProfile::Claude => {
                let mut scale = 1.0_f64;
                let max_dim = w.max(h);
                if max_dim > 1568.0 {
                    scale = scale.min(1568.0 / max_dim);
                }
                let area = w * h * scale * scale;
                let max_area = 1_150_000.0;
                if area > max_area {
                    scale *= (max_area / area).sqrt();
                }
                let sw = (w * scale).round().max(1.0);
                let sh = (h * scale).round().max(1.0);
                ((sw * sh) / 750.0).ceil() as u64
            }
            // OpenAI GPT-4o / GPT-5 detail=high:
            // Fit inside 2048x2048, then scale shortest side to <= 768.
            // Cost = 85 + 170 * ceil(w/512) * ceil(h/512).
            ModelProfile::Openai => {
                let mut scale = 1.0_f64;
                let max_dim = w.max(h);
                if max_dim > 2048.0 {
                    scale = 2048.0 / max_dim;
                }
                let (mut sw, mut sh) = (w * scale, h * scale);
                let min_dim = sw.min(sh);
                if min_dim > 768.0 {
                    let s2 = 768.0 / min_dim;
                    sw *= s2;
                    sh *= s2;
                }
                let tiles_x = (sw / 512.0).ceil() as u64;
                let tiles_y = (sh / 512.0).ceil() as u64;
                85 + 170 * tiles_x * tiles_y
            }
            // Gemini 2.x/3.x Vision: <= 384px both dims -> 258 tokens; otherwise 768x768 tiles @ 258 each.
            ModelProfile::Gemini => {
                if width <= 384 && height <= 384 {
                    258
                } else {
                    let tiles_x = (w / 768.0).ceil() as u64;
                    let tiles_y = (h / 768.0).ceil() as u64;
                    258 * tiles_x * tiles_y
                }
            }
        }
    }

    /// Optimal canvas box (max_width, max_height) that maximizes legibility without wasting vision tiles.
    pub fn optimal_canvas_bounds(self) -> (u32, u32) {
        match self {
            // Fits inside ~1.15MP & max_dim 1568 without triggering platform downscale blur.
            ModelProfile::Claude => (1440, 810),
            // Exactly 3x2 = 6 tiles of 512x512 (or 2x2 = 1024x1024 for square/portrait).
            ModelProfile::Openai => (1536, 1024),
            // Exactly 2x2 = 4 tiles of 768x768 (1536x1536 max, or 1536x768 = 2 tiles for wide).
            ModelProfile::Gemini => (1536, 1024),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridPlan {
    pub cols: u32,
    pub rows: u32,
    pub cell_w: u32,
    pub cell_h: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub padding: u32,
    pub footer_h: u32,
}

/// Compute a token-aligned contact sheet layout for `n_frames` with source dimensions `(src_w, src_h)`.
pub fn plan_grid(
    n_frames: usize,
    src_w: u32,
    src_h: u32,
    model: ModelProfile,
    cols_override: Option<u32>,
    max_width_override: Option<u32>,
) -> GridPlan {
    let n = n_frames.max(1) as u32;
    let aspect = (src_w.max(1) as f64) / (src_h.max(1) as f64);

    let (default_max_w, default_max_h) = model.optimal_canvas_bounds();
    let max_w = max_width_override.unwrap_or(default_max_w).max(320);
    // Keep height proportional if user explicitly overrides width.
    let max_h = if let Some(mw) = max_width_override {
        ((mw as f64) * 0.85).round() as u32
    } else {
        default_max_h
    };

    let padding = 6_u32;
    let footer_h = 34_u32;

    let cols = if let Some(c) = cols_override {
        c.clamp(1, n)
    } else {
        // Choose cols that maximizes single-cell area inside (max_w, max_h).
        let mut best_cols = 1_u32;
        let mut best_cell_area = 0.0_f64;
        for c in 1..=n.min(8) {
            let r = (n + c - 1) / c;
            let avail_w = max_w.saturating_sub(padding * (c + 1)).max(64) as f64;
            let avail_h = max_h
                .saturating_sub(footer_h + padding * (r + 1))
                .max(64) as f64;
            let cw_by_w = avail_w / (c as f64);
            let ch_by_h = avail_h / (r as f64);
            let cw = cw_by_w.min(ch_by_h * aspect);
            let ch = cw / aspect;
            let area = cw * ch;
            if area > best_cell_area {
                best_cell_area = area;
                best_cols = c;
            }
        }
        best_cols
    };

    let rows = (n + cols - 1) / cols;
    let avail_w = max_w.saturating_sub(padding * (cols + 1)).max(64) as f64;
    let avail_h = max_h
        .saturating_sub(footer_h + padding * (rows + 1))
        .max(64) as f64;
    let cw = (avail_w / (cols as f64)).min((avail_h / (rows as f64)) * aspect);
    let cell_w = ((cw.floor() as u32) / 2 * 2).max(64);
    let cell_h = ((((cell_w as f64) / aspect).round() as u32) / 2 * 2).max(48);

    let canvas_w = cols * cell_w + padding * (cols + 1);
    let canvas_h = rows * cell_h + padding * (rows + 1) + footer_h;

    GridPlan {
        cols,
        rows,
        cell_w,
        cell_h,
        canvas_w,
        canvas_h,
        padding,
        footer_h,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenBill {
    pub model: ModelProfile,
    pub direct_raw_frames_count: usize,
    pub direct_raw_frames_tokens: u64,
    pub selected_individual_tokens: u64,
    pub vpeek_grid_tokens: u64,
    pub savings_vs_direct_pct: f64,
}

pub fn build_token_bill(
    model: ModelProfile,
    src_w: u32,
    src_h: u32,
    sampled_frames_count: usize,
    selected_frames_count: usize,
    grid_w: u32,
    grid_h: u32,
) -> TokenBill {
    let per_raw_frame = model.estimate_image_tokens(src_w, src_h);
    let direct_raw_frames_tokens = per_raw_frame * (sampled_frames_count.max(1) as u64);
    let selected_individual_tokens = per_raw_frame * (selected_frames_count.max(1) as u64);
    let vpeek_grid_tokens = model.estimate_image_tokens(grid_w, grid_h);
    let savings_vs_direct_pct = if direct_raw_frames_tokens > 0 {
        let saved = direct_raw_frames_tokens.saturating_sub(vpeek_grid_tokens) as f64;
        (saved / (direct_raw_frames_tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    TokenBill {
        model,
        direct_raw_frames_count: sampled_frames_count,
        direct_raw_frames_tokens,
        selected_individual_tokens,
        vpeek_grid_tokens,
        savings_vs_direct_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_caps_large_images_around_1568() {
        let t = ModelProfile::Claude.estimate_image_tokens(1920, 1080);
        assert!(t <= 1600 && t >= 1200, "unexpected claude tokens: {t}");
    }

    #[test]
    fn openai_tile_formula_matches_spec() {
        // 1024x1024 -> scales shortest side to 768 -> 768x768 -> 2x2 tiles -> 85 + 170*4 = 765
        assert_eq!(ModelProfile::Openai.estimate_image_tokens(1024, 1024), 765);
    }

    #[test]
    fn plan_grid_fits_model_bounds() {
        let plan = plan_grid(16, 1920, 1080, ModelProfile::Claude, None, None);
        assert_eq!(plan.cols * plan.rows, 16);
        assert!(plan.canvas_w <= 1568);
        assert!(plan.canvas_h <= 1000);
    }
}
