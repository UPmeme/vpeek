mod ffmpeg;
mod font;
mod grid;
mod tokens;
mod vision;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ffmpeg::{
    detect_silence, ensure_ffmpeg, extract_zoom_frames, format_ts, parse_timestamp, probe_video,
    sample_frames_pipe, SilenceSpan, VideoMeta,
};
use crate::grid::{render_overview_grid, render_review_page, ReviewCell};
use crate::tokens::{build_token_bill, plan_grid, GridPlan, ModelProfile, TokenBill};
use crate::vision::{analyze_mem_frames, compute_delta, select_keyframes, SelectionParams};

#[derive(Parser, Debug)]
#[command(
    name = "vpeek",
    version,
    about = "Give AI coding agents eyes to visually QA programmatic videos (Remotion, HyperFrames, Manim) & recordings."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Paginated, fixed-step visual review beatwall (default 2s/tile, max 16 crisp tiles/page) + STILL/BLACK/SILENCE flags.
    #[command(visible_alias = "qa")]
    Review {
        /// Path to input video file.
        video: PathBuf,
        /// Output image path (for multi-page reviews, `_p01`, `_p02` suffixes are added automatically).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Sampling interval in seconds per review tile (full coverage, no frames skipped).
        #[arg(long, default_value_t = 2.0)]
        interval: f64,
        /// Maximum tiles per page so every cell stays sharp and readable for vision models.
        #[arg(long, default_value_t = 16)]
        tiles_per_page: usize,
        /// Pixel MAE below this value marks a tile as visually still vs previous tile.
        #[arg(long, default_value_t = 2.2)]
        still_threshold: f32,
        /// Mean luminance below this value (with low std) marks a near-black frame.
        #[arg(long, default_value_t = 12.0)]
        black_luma: f32,
        /// Ignore bottom fraction of frame during still detection (e.g. 0.15 for burned-in subtitles).
        #[arg(long, default_value_t = 0.0)]
        ignore_bottom: f32,
        /// Skip audio silence scan for faster visual-only checks.
        #[arg(long)]
        no_audio: bool,
        /// Audio silence threshold in dB.
        #[arg(long, default_value_t = -38.0)]
        silence_db: f64,
        /// Minimum silence duration in seconds to report.
        #[arg(long, default_value_t = 1.2)]
        silence_min_sec: f64,
        /// Vision model profile for optimal page sizing & token billing.
        #[arg(short, long, value_enum, default_value_t = ModelProfile::Claude)]
        model: ModelProfile,
        /// Limit scan to the first N seconds (0 = full video).
        #[arg(long, default_value_t = 0.0)]
        max_sec: f64,
        /// Emit structured JSON report to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Extract native-resolution frames for a suspicious time range (e.g. `00:18..00:22`).
    Zoom {
        /// Path to input video file.
        video: PathBuf,
        /// Time range `START..END` (supports seconds or MM:SS, e.g. `01:26..01:32` or `12..18`).
        range: String,
        /// Output directory for zoomed high-res frames.
        #[arg(short, long)]
        out_dir: Option<PathBuf>,
        /// Frames per second to extract inside the zoomed window.
        #[arg(long, default_value_t = 2.0)]
        fps: f64,
        /// Optional maximum width for zoomed frames (omit for native resolution).
        #[arg(long)]
        max_width: Option<u32>,
        /// Emit structured JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Deduplicated 1-page visual overview for long videos or screen recordings + vision token bill.
    Overview {
        /// Path to input video file.
        video: PathBuf,
        /// Output contact sheet image path (default: <stem>_overview.jpg).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Vision token billing profile for grid alignment.
        #[arg(short, long, value_enum, default_value_t = ModelProfile::Claude)]
        model: ModelProfile,
        /// Maximum number of deduplicated keyframes in the overview grid.
        #[arg(long, default_value_t = 16)]
        max_frames: usize,
        /// Sampling rate in frames per second before deduplication (default: auto based on duration).
        #[arg(long)]
        sample_fps: Option<f64>,
        /// Optional fixed column count.
        #[arg(long)]
        cols: Option<u32>,
        /// Optional maximum canvas width in pixels.
        #[arg(long)]
        max_width: Option<u32>,
        /// Pixel MAE threshold (0..255) for novel scene detection.
        #[arg(long, default_value_t = 4.5)]
        mae_threshold: f32,
        /// dHash Hamming distance threshold (0..64) for structural change detection.
        #[arg(long, default_value_t = 7)]
        dhash_threshold: u32,
        /// Ignore bottom fraction of frame during diffing (e.g. 0.15 for burned-in subtitles).
        #[arg(long, default_value_t = 0.0)]
        ignore_bottom: f32,
        /// Ignore top fraction of frame during diffing.
        #[arg(long, default_value_t = 0.0)]
        ignore_top: f32,
        /// Limit scan to the first N seconds (0 = full video).
        #[arg(long, default_value_t = 0.0)]
        max_sec: f64,
        /// Emit structured JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Show supported multimodal vision token billing rules & optimal canvas bounds.
    Models,
}

#[derive(Serialize)]
struct ReviewPageEntry {
    page: usize,
    total_pages: usize,
    path: PathBuf,
    start: String,
    end: String,
    tile_range: String,
    tiles: usize,
    still_tiles: usize,
    black_tiles: usize,
    grid: GridPlan,
    estimated_tokens: u64,
}

#[derive(Serialize)]
struct StillSpan {
    start_sec: f64,
    end_sec: f64,
    start: String,
    end: String,
    tile_count: usize,
}

#[derive(Serialize)]
struct ReviewReport {
    video: PathBuf,
    elapsed_ms: u128,
    meta: VideoMeta,
    interval_sec: f64,
    tiles_per_page: usize,
    total_tiles: usize,
    still_tiles: usize,
    black_tiles: usize,
    total_estimated_tokens: u64,
    direct_frames_tokens: u64,
    savings_vs_direct_pct: f64,
    pages: Vec<ReviewPageEntry>,
    still_spans: Vec<StillSpan>,
    black_timestamps: Vec<String>,
    silence_spans: Vec<SilenceSpan>,
}

#[derive(Serialize)]
struct OverviewReport {
    video: PathBuf,
    output: PathBuf,
    elapsed_ms: u128,
    meta: VideoMeta,
    sample_fps: f64,
    sampled_frames: usize,
    selected_frames: usize,
    dedup_ratio_pct: f64,
    grid: GridPlan,
    tokens: TokenBill,
    keyframes: Vec<OverviewFrameEntry>,
}

#[derive(Serialize)]
struct OverviewFrameEntry {
    tile_id: usize,
    timestamp_sec: f64,
    timestamp: String,
    mae: f32,
    hamming: u32,
    local_spike: f32,
    novelty: f32,
}

#[derive(Serialize)]
struct ZoomReport {
    video: PathBuf,
    out_dir: PathBuf,
    start_sec: f64,
    end_sec: f64,
    fps: f64,
    elapsed_ms: u128,
    frames: Vec<ZoomFrameEntry>,
}

#[derive(Serialize)]
struct ZoomFrameEntry {
    index: usize,
    timestamp_sec: f64,
    timestamp: String,
    path: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Models => {
            print_models();
            Ok(())
        }
        Commands::Review {
            video,
            output,
            interval,
            tiles_per_page,
            still_threshold,
            black_luma,
            ignore_bottom,
            no_audio,
            silence_db,
            silence_min_sec,
            model,
            max_sec,
            json,
        } => {
            ensure_ffmpeg()?;
            run_review(
                &video,
                output,
                interval,
                tiles_per_page,
                still_threshold,
                black_luma,
                ignore_bottom,
                no_audio,
                silence_db,
                silence_min_sec,
                model,
                max_sec,
                json,
            )
        }
        Commands::Zoom {
            video,
            range,
            out_dir,
            fps,
            max_width,
            json,
        } => {
            ensure_ffmpeg()?;
            run_zoom(&video, &range, out_dir, fps, max_width, json)
        }
        Commands::Overview {
            video,
            output,
            model,
            max_frames,
            sample_fps,
            cols,
            max_width,
            mae_threshold,
            dhash_threshold,
            ignore_bottom,
            ignore_top,
            max_sec,
            json,
        } => {
            ensure_ffmpeg()?;
            run_overview(
                &video,
                output,
                model,
                max_frames,
                sample_fps,
                cols,
                max_width,
                mae_threshold,
                dhash_threshold,
                ignore_top,
                ignore_bottom,
                max_sec,
                json,
            )
        }
    }
}

fn print_models() {
    println!("Supported Vision Token Profiles:");
    println!(
        "{:<10} {:<24} {:<16} {:<16}",
        "Profile", "Model", "Optimal Canvas", "Est. Tokens"
    );
    println!("{}", "-".repeat(70));
    for m in [
        ModelProfile::Claude,
        ModelProfile::Openai,
        ModelProfile::Gemini,
    ] {
        let (w, h) = m.optimal_canvas_bounds();
        let tok = m.estimate_image_tokens(w, h);
        println!(
            "{:<10} {:<24} {:<16} ~{} tok",
            format!("{m:?}").to_lowercase(),
            m.display_name(),
            format!("{w}x{h}"),
            tok
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_review(
    video: &Path,
    output: Option<PathBuf>,
    interval: f64,
    tiles_per_page: usize,
    still_threshold: f32,
    black_luma: f32,
    ignore_bottom: f32,
    no_audio: bool,
    silence_db: f64,
    silence_min_sec: f64,
    model: ModelProfile,
    max_sec: f64,
    json: bool,
) -> Result<()> {
    if !video.is_file() {
        bail!("video not found: {}", video.display());
    }
    let t0 = Instant::now();
    let meta = probe_video(video)?;
    let interval = interval.max(0.5);
    let tiles_per_page = tiles_per_page.clamp(4, 36);
    let base_out = output.unwrap_or_else(|| default_out_path(video, "review.jpg"));

    // Compute exact cell size needed for a full page so FFmpeg decodes directly at crisp cell size!
    let full_page_plan = plan_grid(tiles_per_page, meta.width, meta.height, model, None, None);
    let decode_edge = full_page_plan.cell_w.max(full_page_plan.cell_h).max(360);

    // Zero-disk-I/O memory pipe decoding directly from FFmpeg stdout.
    let sampled = sample_frames_pipe(
        video,
        &meta,
        1.0 / interval,
        decode_edge,
        if max_sec > 0.0 { Some(max_sec) } else { None },
    )?;
    if sampled.is_empty() {
        bail!("no frames sampled from {}", video.display());
    }

    let analyses = analyze_mem_frames(&sampled, 0.0, ignore_bottom, black_luma);
    let mut still_flags = vec![false; analyses.len()];
    let mut still_spans: Vec<StillSpan> = Vec::new();
    let mut black_timestamps: Vec<String> = Vec::new();
    let mut cur_still_start: Option<(usize, f64)> = None;

    for i in 0..analyses.len() {
        let a = &analyses[i];
        let is_still = if i == 0 {
            false
        } else {
            let d = compute_delta(&analyses[i - 1], a);
            d.mae < still_threshold && d.local_spike < 0.015
        };
        still_flags[i] = is_still;

        if a.is_black {
            black_timestamps.push(format_ts(a.timestamp_sec));
        }

        if is_still {
            if cur_still_start.is_none() {
                cur_still_start = Some((i - 1, analyses[i - 1].timestamp_sec));
            }
        } else if let Some((start_i, start_ts)) = cur_still_start.take() {
            let end_ts = analyses[i - 1].timestamp_sec + interval;
            still_spans.push(StillSpan {
                start_sec: (start_ts * 100.0).round() / 100.0,
                end_sec: (end_ts * 100.0).round() / 100.0,
                start: format_ts(start_ts),
                end: format_ts(end_ts),
                tile_count: i - start_i,
            });
        }
    }
    if let Some((start_i, start_ts)) = cur_still_start.take() {
        let end_ts = analyses.last().unwrap().timestamp_sec + interval;
        still_spans.push(StillSpan {
            start_sec: (start_ts * 100.0).round() / 100.0,
            end_sec: (end_ts * 100.0).round() / 100.0,
            start: format_ts(start_ts),
            end: format_ts(end_ts),
            tile_count: analyses.len() - start_i,
        });
    }

    let silence_spans = if !no_audio && meta.has_audio {
        detect_silence(
            video,
            silence_db,
            silence_min_sec,
            if max_sec > 0.0 { Some(max_sec) } else { None },
        )?
    } else {
        Vec::new()
    };

    let total_tiles = sampled.len();
    let total_pages = total_tiles.div_ceil(tiles_per_page);
    let mut pages = Vec::with_capacity(total_pages);
    let mut total_estimated_tokens = 0_u64;

    for p in 0..total_pages {
        let start_i = p * tiles_per_page;
        let end_i = ((p + 1) * tiles_per_page).min(total_tiles);
        let page_cells: Vec<ReviewCell<'_>> = (start_i..end_i)
            .map(|idx| ReviewCell {
                global_index: idx,
                timestamp_fmt: format_ts(sampled[idx].timestamp_sec),
                image: &sampled[idx].image,
                is_still: still_flags[idx],
                is_black: analyses[idx].is_black,
            })
            .collect();

        let page_path = paginated_path(&base_out, p + 1, total_pages);
        let plan = plan_grid(page_cells.len(), meta.width, meta.height, model, None, None);
        let est_tokens = model.estimate_image_tokens(plan.canvas_w, plan.canvas_h);
        total_estimated_tokens += est_tokens;

        let page_still = page_cells.iter().filter(|c| c.is_still).count();
        let page_black = page_cells.iter().filter(|c| c.is_black).count();
        let t_start = format_ts(sampled[start_i].timestamp_sec);
        let t_end = format_ts(sampled[end_i - 1].timestamp_sec);

        let footer = format!(
            "VPEEK REVIEW P{}/{} | {}..{} | {:.1}S STEP | STILL:{} BLACK:{} | ~{} TOK",
            p + 1,
            total_pages,
            t_start,
            t_end,
            interval,
            page_still,
            page_black,
            est_tokens
        );
        render_review_page(&page_cells, &plan, &footer, &page_path)?;

        pages.push(ReviewPageEntry {
            page: p + 1,
            total_pages,
            path: page_path,
            start: t_start,
            end: t_end,
            tile_range: format!("#{:02}..#{:02}", start_i + 1, end_i),
            tiles: page_cells.len(),
            still_tiles: page_still,
            black_tiles: page_black,
            grid: plan,
            estimated_tokens: est_tokens,
        });
    }

    let still_tiles = still_flags.iter().filter(|&&f| f).count();
    let black_tiles = analyses.iter().filter(|a| a.is_black).count();
    let direct_frames_tokens =
        model.estimate_image_tokens(meta.width, meta.height) * (total_tiles as u64);
    let savings_vs_direct_pct = if direct_frames_tokens > 0 {
        let saved = direct_frames_tokens.saturating_sub(total_estimated_tokens) as f64;
        (saved / (direct_frames_tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let elapsed_ms = t0.elapsed().as_millis();
    let report = ReviewReport {
        video: video.to_path_buf(),
        elapsed_ms,
        meta,
        interval_sec: interval,
        tiles_per_page,
        total_tiles,
        still_tiles,
        black_tiles,
        total_estimated_tokens,
        direct_frames_tokens,
        savings_vs_direct_pct,
        pages,
        still_spans,
        black_timestamps,
        silence_spans,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "vpeek review -> {} page(s), {} tiles ({:.1}s step) in {}ms",
            report.pages.len(),
            report.total_tiles,
            report.interval_sec,
            report.elapsed_ms
        );
        for pg in &report.pages {
            println!(
                "  page {}/{}: {} [{} | {}..{} | {}x{} | still={} black={} | ~{} tok]",
                pg.page,
                pg.total_pages,
                pg.path.display(),
                pg.tile_range,
                pg.start,
                pg.end,
                pg.grid.canvas_w,
                pg.grid.canvas_h,
                pg.still_tiles,
                pg.black_tiles,
                pg.estimated_tokens
            );
        }
        println!(
            "  tokens   : [{}] {} direct frames = ~{} tok | {} review page(s) = ~{} tok (-{:.1}%)",
            model.display_name(),
            report.total_tiles,
            report.direct_frames_tokens,
            report.pages.len(),
            report.total_estimated_tokens,
            report.savings_vs_direct_pct
        );
        println!(
            "  signals  : still_tiles={} | black_tiles={} | audio_silence={}",
            report.still_tiles,
            report.black_tiles,
            report.silence_spans.len()
        );
        if !report.still_spans.is_empty() {
            println!("  still    :");
            for s in &report.still_spans {
                println!("    - {}..{} ({} tiles)", s.start, s.end, s.tile_count);
            }
        }
        if !report.black_timestamps.is_empty() {
            println!("  black    : {}", report.black_timestamps.join(", "));
        }
        if !report.silence_spans.is_empty() {
            println!("  silence  :");
            for s in &report.silence_spans {
                println!(
                    "    - {}..{} ({:.1}s)",
                    format_ts(s.start_sec),
                    format_ts(s.end_sec),
                    s.duration_sec
                );
            }
        }
        println!(
            "  next     : spot an overlap or glitch? run `vpeek zoom {} START..END`",
            video.display()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_overview(
    video: &Path,
    output: Option<PathBuf>,
    model: ModelProfile,
    max_frames: usize,
    sample_fps_override: Option<f64>,
    cols: Option<u32>,
    max_width: Option<u32>,
    mae_threshold: f32,
    dhash_threshold: u32,
    ignore_top: f32,
    ignore_bottom: f32,
    max_sec: f64,
    json: bool,
) -> Result<()> {
    if !video.is_file() {
        bail!("video not found: {}", video.display());
    }
    let t0 = Instant::now();
    let meta = probe_video(video)?;
    let scan_dur = if max_sec > 0.0 {
        meta.duration_sec.min(max_sec)
    } else {
        meta.duration_sec
    };

    let auto_fps = if scan_dur <= 90.0 {
        2.0
    } else if scan_dur <= 600.0 {
        1.0
    } else if scan_dur <= 1800.0 {
        0.5
    } else {
        0.25
    };
    let sample_fps = sample_fps_override.unwrap_or(auto_fps);

    let out_path = output.unwrap_or_else(|| default_out_path(video, "overview.jpg"));

    // Single-pass memory pipe: decode directly at crisp target tile width (zero temp files, zero 2nd pass).
    let target_plan = plan_grid(max_frames, meta.width, meta.height, model, cols, max_width);
    let decode_edge = target_plan.cell_w.max(target_plan.cell_h).max(384);
    let sampled = sample_frames_pipe(
        video,
        &meta,
        sample_fps,
        decode_edge,
        if max_sec > 0.0 { Some(max_sec) } else { None },
    )?;
    if sampled.is_empty() {
        bail!("no frames were sampled from {}", video.display());
    }

    let analyses = analyze_mem_frames(&sampled, ignore_top, ignore_bottom, 12.0);
    let selected = select_keyframes(
        &analyses,
        SelectionParams {
            max_frames,
            mae_threshold,
            dhash_threshold,
            spike_threshold: 0.025,
        },
    );

    let plan = plan_grid(
        selected.len(),
        meta.width,
        meta.height,
        model,
        cols,
        max_width,
    );

    let crisp_images: Vec<_> = selected
        .iter()
        .map(|kf| sampled[kf.frame_index].image.clone())
        .collect();

    let bill = build_token_bill(
        model,
        meta.width,
        meta.height,
        sampled.len(),
        selected.len(),
        plan.canvas_w,
        plan.canvas_h,
    );

    let footer = format!(
        "VPEEK OVERVIEW | {} | {}->{} FRAMES | {} ~{} TOK (-{:.1}%)",
        format_ts(scan_dur),
        sampled.len(),
        selected.len(),
        format!("{model:?}").to_uppercase(),
        bill.vpeek_grid_tokens,
        bill.savings_vs_direct_pct
    );
    render_overview_grid(&selected, &crisp_images, &plan, &footer, &out_path)?;

    let elapsed_ms = t0.elapsed().as_millis();
    let dedup_ratio_pct =
        ((1.0 - (selected.len() as f64 / sampled.len().max(1) as f64)) * 1000.0).round() / 10.0;

    let report = OverviewReport {
        video: video.to_path_buf(),
        output: out_path.clone(),
        elapsed_ms,
        meta,
        sample_fps,
        sampled_frames: sampled.len(),
        selected_frames: selected.len(),
        dedup_ratio_pct,
        grid: plan,
        tokens: bill,
        keyframes: selected
            .iter()
            .map(|k| OverviewFrameEntry {
                tile_id: k.tile_id,
                timestamp_sec: k.timestamp_sec,
                timestamp: k.timestamp_fmt.clone(),
                mae: k.delta_from_prev_selected.mae,
                hamming: k.delta_from_prev_selected.hamming,
                local_spike: k.delta_from_prev_selected.local_spike,
                novelty: k.delta_from_prev_selected.novelty,
            })
            .collect(),
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("vpeek overview -> {}", report.output.display());
        println!(
            "  video    : {}x{} @ {:.1}fps ({})",
            report.meta.width,
            report.meta.height,
            report.meta.fps,
            format_ts(report.meta.duration_sec)
        );
        println!(
            "  frames   : {} sampled ({:.2} fps) -> {} keyframes ({:.1}% deduplicated) in {}ms",
            report.sampled_frames,
            report.sample_fps,
            report.selected_frames,
            report.dedup_ratio_pct,
            report.elapsed_ms
        );
        println!(
            "  canvas   : {}x{} ({}x{} grid, cell {}x{})",
            report.grid.canvas_w,
            report.grid.canvas_h,
            report.grid.cols,
            report.grid.rows,
            report.grid.cell_w,
            report.grid.cell_h
        );
        println!(
            "  tokens   : [{}] raw {} frames = ~{} tok | vpeek grid = ~{} tok (-{:.1}%)",
            report.tokens.model.display_name(),
            report.tokens.direct_raw_frames_count,
            report.tokens.direct_raw_frames_tokens,
            report.tokens.vpeek_grid_tokens,
            report.tokens.savings_vs_direct_pct
        );
        println!(
            "  tip      : spot an issue on tile #N? run `vpeek zoom {} START..END`",
            video.display()
        );
    }
    Ok(())
}

fn run_zoom(
    video: &Path,
    range: &str,
    out_dir: Option<PathBuf>,
    fps: f64,
    max_width: Option<u32>,
    json: bool,
) -> Result<()> {
    if !video.is_file() {
        bail!("video not found: {}", video.display());
    }
    let (a, b) = range
        .split_once("..")
        .context("range must be `START..END`, e.g. `01:26..01:32` or `12..18`")?;
    let start_sec = parse_timestamp(a)?;
    let end_sec = parse_timestamp(b)?;
    if end_sec <= start_sec {
        bail!("zoom end ({end_sec}s) must be greater than start ({start_sec}s)");
    }

    let t0 = Instant::now();
    let dir = out_dir.unwrap_or_else(|| {
        let stem = video
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let parent = video.parent().unwrap_or_else(|| Path::new("."));
        parent.join(format!(
            "{stem}_zoom_{}s_{}s",
            start_sec as u64, end_sec as u64
        ))
    });
    std::fs::create_dir_all(&dir)?;

    let frames = extract_zoom_frames(video, start_sec, end_sec, fps.max(0.2), max_width, &dir)?;
    let elapsed_ms = t0.elapsed().as_millis();

    let report = ZoomReport {
        video: video.to_path_buf(),
        out_dir: dir.clone(),
        start_sec,
        end_sec,
        fps,
        elapsed_ms,
        frames: frames
            .into_iter()
            .map(|f| ZoomFrameEntry {
                index: f.index + 1,
                timestamp_sec: (f.timestamp_sec * 100.0).round() / 100.0,
                timestamp: format_ts(f.timestamp_sec),
                path: f.path,
            })
            .collect(),
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "vpeek zoom {}..{} -> {} ({} frames in {}ms)",
            format_ts(start_sec),
            format_ts(end_sec),
            report.out_dir.display(),
            report.frames.len(),
            report.elapsed_ms
        );
        for f in &report.frames {
            println!("  #{:02} [{}] {}", f.index, f.timestamp, f.path.display());
        }
    }
    Ok(())
}

fn default_out_path(video: &Path, suffix: &str) -> PathBuf {
    let stem = video
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let parent = video.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{stem}_{suffix}"))
}

fn paginated_path(base: &Path, page: usize, total_pages: usize) -> PathBuf {
    if total_pages <= 1 {
        return base.to_path_buf();
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("review");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("jpg");
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{stem}_p{page:02}.{ext}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paginated_paths_skip_suffix_for_single_page() {
        let base = Path::new("/tmp/out/demo_review.jpg");
        assert_eq!(
            paginated_path(base, 1, 1),
            PathBuf::from("/tmp/out/demo_review.jpg")
        );
        assert_eq!(
            paginated_path(base, 2, 4),
            PathBuf::from("/tmp/out/demo_review_p02.jpg")
        );
    }
}
