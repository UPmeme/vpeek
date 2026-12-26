# vpeek

**1.4 MB single-binary Rust CLI that gives AI coding agents eyes to visually QA programmatic videos (Remotion, HyperFrames, Manim) and screen recordings.**

AI coding agents can write 500 lines of Remotion / HyperFrames / Manim code and render an MP4 — **but they are blind to the output**. They cannot see overlapping text, clipped charts, frozen 4-second dead air, black flash frames, or audio dropouts. Dumping 90 raw frames blows up the context window; squeezing 90 frames into one naive `ffmpeg tile` turns text into unreadable mush.

`vpeek` closes the loop:

```text
  Write Animation Code & Render MP4
                 │
                 ▼
  vpeek review render.mp4 --interval 2.0 --json
   ├─ Zero-temp-file FFmpeg stdout memory pipe
   ├─ Auto-paginated crisp sheets (max 16 tiles/page, aligned to Claude/OpenAI/Gemini)
   └─ Objective flags: STILL (red) · BLACK (amber) · AUDIO SILENCE (JSON)
                 │
                 ▼
  Agent spots suspected glitch on #08 (00:14) -> vpeek zoom render.mp4 00:12..00:16
                 │
                 ▼
  Inspect native 1080p frame -> Fix code -> Re-render
```

---

## Core Capabilities

- **Zero Python / OpenCV / Node / Chromium runtime** — single **~1.4 MB** static Rust binary (requires only `ffmpeg`/`ffprobe` in `PATH`, streams decoded frames directly over an in-memory stdout pipe with **zero temp files**).
- **`vpeek review` (alias `qa`) — Full-Coverage Paginated Visual QA**
  - Samples every `N` seconds (default `2.0s`) with **zero skipped intervals**.
  - **Auto-paginates** to max `16` sharp tiles per page, sized to your target vision model (`claude`, `openai`, `gemini`) so small UI/caption text stays readable instead of shrinking into postage stamps.
  - Marks visually frozen spans (`STILL` red border), near-black frames (`BLACK` amber border), and audio silence dropouts in JSON.
- **`vpeek zoom` — Instant Native-Resolution Inspection**
  - Input-side fast seek extracts native-resolution PNGs for any suspicious window (`00:18..00:22`) in ~400–550ms.
- **`vpeek overview` — Deduplicated 1-Page Triage for Long Videos / Recordings**
  - Two-pass memory-pipe scan removes static runs while still catching 1-second localized UI popups (via dHash + MAE + local pixel spike detection), printing an exact vision token bill.
- **Agent-native** — `--json` output on every subcommand + drop-in [`SKILL.md`](./SKILL.md) for Claude Code, Codex, and Cursor.

---

## Visual Examples (`./bench/run_bench.sh`)

Reproducible 36s 1080p synthetic clip with static pauses, a 1-second bottom-right red error toast at `00:10`, a 2-second black flash at `00:18`, and a 4-second audio dropout at `00:32..00:36`:

### 1. `vpeek review --interval 2.0 --tiles-per-page 16` (Full-coverage paginated QA)
Every 2-second slot is checked without skipping, split cleanly across crisp model-aligned pages with automatic `STILL` and `BLACK` markers:

![vpeek review page 1](./assets/vpeek_review_p01.jpg)

### 2. `vpeek overview --model claude` vs naive `ffmpeg tile=4x4`
For long recordings with static footage, `vpeek overview` eliminates wasted duplicate tiles while catching the 1-second red toast at `#02 00:10`:

| Method | Canvas | Tiles | Redundant Tiles | Est. Claude Vision Tokens |
| :--- | :---: | :---: | :---: | :---: |
| Raw sampled frames (2 fps, 72 frames) | `1920×1080` × 72 | 72 | 66 (91.7%) | ~110,376 |
| `ffmpeg -vf "fps=16/36,scale=480:-2,tile=4x4"` | `1920×1080` | 16 | 10 (62.5%) | ~1,533 (platform downscaled) |
| **`vpeek overview --model claude`** | **`1440×584`** | **6** | **0 (0.0%)** | **~1,122** |

![vpeek overview](./assets/vpeek_overview.jpg)

---

## Quick Start

```bash
# 1. Visual QA for a freshly rendered Vibe / Remotion / HyperFrames video (auto-paginated)
vpeek review render.mp4 --interval 2.0 --model claude --json

# 2. Zoom into a flagged or suspicious window at native resolution
vpeek zoom render.mp4 00:18..00:22 --fps 2 --json

# 3. Fast 1-page deduplicated overview for a long screen recording
vpeek overview recording.mp4 --model claude --max-frames 16 --json

# 4. Inspect built-in vision token billing profiles
vpeek models
```

Useful flags for `review` and `overview`:
- `--model claude|openai|gemini` — align page dimensions to official vision tile rules
- `--tiles-per-page 16` — control max tiles per review page (default `16`)
- `--ignore-bottom 0.15` — mask bottom subtitle band when subtitles mask frozen backgrounds
- `--no-audio` — skip audio silence scan for faster visual-only runs

---

## Installation

### Prebuilt single-file binaries (macOS / Linux / Windows)
Download the latest archive (~1.4 MB) from [GitHub Releases](https://github.com/UPmeme/vpeek/releases/latest) and place `vpeek` in your `PATH`.

### Build from source (requires Rust 1.75+ and `ffmpeg`)
```bash
git clone https://github.com/UPmeme/vpeek.git
cd vpeek
cargo build --release
cp target/release/vpeek /usr/local/bin/
```

### Add to Claude Code / Codex / Cursor
Copy [`SKILL.md`](./SKILL.md) into your agent's skills directory (e.g., `~/.claude/skills/vpeek/SKILL.md` or `.agents/skills/vpeek/SKILL.md`).

---

## 中文速览

`vpeek` 是一个仅 **~1.4 MB** 的纯 Rust 单文件工具，核心解决 **AI 写代码生成视频（Remotion / HyperFrames / Manim / Vibe 动画）时“AI 自己是瞎的、没法自己审片改 Bug”** 的痛点：
- **`vpeek review`（别名 `qa`）**：每 2 秒一格全覆盖体检，**自动按大模型最佳分辨率分页（每页最多 16 格高清大图，绝不糊成邮票）**，红框自动标静止发呆、橙框标黑屏闪帧、JSON 报音频静音。
- **`vpeek zoom`**：在审片页看到哪一格疑似文字重叠或穿帮，半秒抽出对应时间段的原画 PNG 给 AI 精看修改。
- **`vpeek overview`**：长视频/录屏智能去重总览，内存管道零临时文件极速扫描，输出精确视觉 Token 账单。

## License

MIT
