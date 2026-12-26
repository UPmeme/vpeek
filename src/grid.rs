use crate::font::{draw_badge, draw_border, draw_text};
use crate::tokens::GridPlan;
use crate::vision::SelectedKeyframe;
use anyhow::{Context, Result};
use image::imageops::{resize, FilterType};
use image::{Rgb, RgbImage};
use rayon::prelude::*;
use std::path::Path;

const BG_COLOR: Rgb<u8> = Rgb([14, 17, 23]);
const CELL_BORDER: Rgb<u8> = Rgb([38, 44, 58]);
const BADGE_BG: Rgb<u8> = Rgb([10, 14, 22]);
const BADGE_FG: Rgb<u8> = Rgb([236, 244, 255]);
const FOOTER_FG: Rgb<u8> = Rgb([156, 170, 194]);

const STILL_RED: Rgb<u8> = Rgb([239, 68, 68]);
const BLACK_AMBER: Rgb<u8> = Rgb([245, 158, 11]);
const WHITE: Rgb<u8> = Rgb([255, 255, 255]);
const DARK_INK: Rgb<u8> = Rgb([18, 20, 26]);

#[derive(Debug, Clone)]
pub struct ReviewCell<'a> {
    pub global_index: usize,
    pub timestamp_fmt: String,
    pub image: &'a RgbImage,
    pub is_still: bool,
    pub is_black: bool,
}

/// Render the token-aligned overview contact sheet from pre-extracted RGB images.
pub fn render_overview_grid(
    selected: &[SelectedKeyframe],
    images: &[RgbImage],
    plan: &GridPlan,
    footer_text: &str,
    out_path: &Path,
) -> Result<()> {
    let resized: Vec<RgbImage> = images
        .par_iter()
        .map(|img| {
            if img.width() == plan.cell_w && img.height() == plan.cell_h {
                img.clone()
            } else {
                resize(img, plan.cell_w, plan.cell_h, FilterType::Triangle)
            }
        })
        .collect();

    let mut canvas = RgbImage::from_pixel(plan.canvas_w, plan.canvas_h, BG_COLOR);
    let badge_scale = if plan.cell_w >= 300 { 2 } else { 1 };

    for (i, (kf, cell_img)) in selected.iter().zip(resized.iter()).enumerate() {
        let col = (i as u32) % plan.cols;
        let row = (i as u32) / plan.cols;
        let x0 = plan.padding + col * (plan.cell_w + plan.padding);
        let y0 = plan.padding + row * (plan.cell_h + plan.padding);

        blit(&mut canvas, cell_img, x0, y0);
        draw_border(
            &mut canvas,
            x0,
            y0,
            plan.cell_w,
            plan.cell_h,
            1,
            CELL_BORDER,
        );

        let label = format!("#{:02} {}", kf.tile_id, kf.timestamp_fmt);
        draw_badge(
            &mut canvas,
            x0 + 6,
            y0 + 6,
            &label,
            badge_scale,
            BADGE_BG,
            0.78,
            BADGE_FG,
        );
    }

    draw_footer(&mut canvas, plan, footer_text);
    save_image(&canvas, out_path)
}

/// Render one page of the paginated visual review beatwall highlighting STILL (red) & BLACK (amber).
pub fn render_review_page(
    cells: &[ReviewCell<'_>],
    plan: &GridPlan,
    footer_text: &str,
    out_path: &Path,
) -> Result<()> {
    let resized: Vec<RgbImage> = cells
        .par_iter()
        .map(|cell| {
            if cell.image.width() == plan.cell_w && cell.image.height() == plan.cell_h {
                cell.image.clone()
            } else {
                resize(cell.image, plan.cell_w, plan.cell_h, FilterType::Triangle)
            }
        })
        .collect();

    let mut canvas = RgbImage::from_pixel(plan.canvas_w, plan.canvas_h, BG_COLOR);
    let badge_scale = if plan.cell_w >= 280 { 2 } else { 1 };

    for (i, (cell, cell_img)) in cells.iter().zip(resized.iter()).enumerate() {
        let col = (i as u32) % plan.cols;
        let row = (i as u32) / plan.cols;
        let x0 = plan.padding + col * (plan.cell_w + plan.padding);
        let y0 = plan.padding + row * (plan.cell_h + plan.padding);

        blit(&mut canvas, cell_img, x0, y0);

        if cell.is_black {
            draw_border(
                &mut canvas,
                x0,
                y0,
                plan.cell_w,
                plan.cell_h,
                4,
                BLACK_AMBER,
            );
        } else if cell.is_still {
            draw_border(&mut canvas, x0, y0, plan.cell_w, plan.cell_h, 4, STILL_RED);
        } else {
            draw_border(
                &mut canvas,
                x0,
                y0,
                plan.cell_w,
                plan.cell_h,
                1,
                CELL_BORDER,
            );
        }

        let label = format!("#{:02} {}", cell.global_index + 1, cell.timestamp_fmt);
        draw_badge(
            &mut canvas,
            x0 + 6,
            y0 + 6,
            &label,
            badge_scale,
            BADGE_BG,
            0.80,
            BADGE_FG,
        );

        if cell.is_black {
            let tag = "BLACK";
            let bw = crate::font::text_width(tag, badge_scale) + 10 * badge_scale;
            let bx = x0 + plan.cell_w.saturating_sub(bw + 6);
            draw_badge(
                &mut canvas,
                bx,
                y0 + 6,
                tag,
                badge_scale,
                BLACK_AMBER,
                0.92,
                DARK_INK,
            );
        } else if cell.is_still {
            let tag = "STILL";
            let bw = crate::font::text_width(tag, badge_scale) + 10 * badge_scale;
            let bx = x0 + plan.cell_w.saturating_sub(bw + 6);
            draw_badge(
                &mut canvas,
                bx,
                y0 + 6,
                tag,
                badge_scale,
                STILL_RED,
                0.92,
                WHITE,
            );
        }
    }

    draw_footer(&mut canvas, plan, footer_text);
    save_image(&canvas, out_path)
}

fn draw_footer(canvas: &mut RgbImage, plan: &GridPlan, footer_text: &str) {
    let scale = if plan.canvas_w >= 1100 { 2 } else { 1 };
    let y =
        plan.canvas_h.saturating_sub(plan.footer_h) + (plan.footer_h.saturating_sub(7 * scale)) / 2;
    draw_text(canvas, plan.padding + 4, y, footer_text, scale, FOOTER_FG);
}

fn blit(dst: &mut RgbImage, src: &RgbImage, x0: u32, y0: u32) {
    let (dw, dh) = dst.dimensions();
    let (sw, sh) = src.dimensions();
    for y in 0..sh {
        let dy = y0 + y;
        if dy >= dh {
            break;
        }
        for x in 0..sw {
            let dx = x0 + x;
            if dx >= dw {
                break;
            }
            dst.put_pixel(dx, dy, *src.get_pixel(x, y));
        }
    }
}

fn save_image(canvas: &RgbImage, out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to write image {}", out_path.display()))
}
