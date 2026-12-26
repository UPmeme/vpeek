---
name: vpeek
description: Visually QA programmatic videos (Remotion, HyperFrames, Manim) and inspect screen recordings with paginated 2-second beatwalls, STILL/BLACK/SILENCE flags, and instant native-resolution zoom.
---

# vpeek — Visual QA Loop for AI Video & Recordings

Use `vpeek` whenever you render a programmatic video (Remotion, HyperFrames, Manim, FFmpeg pipelines) or need to inspect a video file without blowing up your vision token budget.

## Primary Workflow: Paginated Visual QA (`review` -> `zoom` -> fix)

### Step 1: Full-coverage paginated review (default 2s/tile, max 16 sharp tiles/page)
Never skip frames when auditing a rendered animation. Run `review` to inspect the entire timeline on sharp, model-aligned pages with automatic `STILL`, `BLACK`, and audio `SILENCE` flags:

```bash
vpeek review <render.mp4> --interval 2.0 --model claude --json
```

- Pass `--model openai` or `--model gemini` to match your active model's vision tiling bounds.
- Pass `--ignore-bottom 0.15` if burned-in bottom subtitles mask frozen backgrounds.
- Open each generated page (`pages[*].path` in JSON). Every cell is capped at 16 tiles/page so small text, chart labels, and layout overlaps remain crisp and legible.
- Check `still_spans`, `black_timestamps`, and `silence_spans` to decide whether flagged segments are intentional pauses or real glitches.

### Step 2: Zoom into suspicious timestamps at native resolution
Whenever a tile `#NN` on a review page shows suspected text overlap, clipping, or layout drift, pull native-resolution frames for that exact window before editing code:

```bash
vpeek zoom <render.mp4> 00:18..00:22 --fps 2 --json
```

Inspect only the returned high-resolution frame(s), fix the animation/layout code, and re-render.

## Secondary Workflow: Fast 1-Page Overview for Long Videos / Screen Recordings

When triaging an unfamiliar long video or screen recording where static runs can be collapsed:

```bash
vpeek overview <recording.mp4> --model claude --max-frames 16 --json
```

Deduplicates static footage and catches brief localized UI popups, then pair with `vpeek zoom` for details.
