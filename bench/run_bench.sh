#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VPEEK="${VPEEK_BIN:-$ROOT/target/release/vpeek}"
OUT="${1:-/tmp/vpeek-bench}"
mkdir -p "$OUT"

DEMO="$OUT/synthetic_demo_36s.mp4"

echo "==> [1/4] Generating reproducible 36s 1080p test video..."
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i "color=c=#141A29:s=1920x1080:d=10,drawbox=x=120:y=140:w=1680:h=680:color=#1E293B:t=fill,drawbox=x=180:y=220:w=700:h=90:color=#38BDF8:t=fill,drawbox=x=180:y=360:w=1200:h=45:color=#94A3B8:t=fill,drawbox=x=180:y=440:w=960:h=45:color=#64748B:t=fill" \
  -f lavfi -i "color=c=#141A29:s=1920x1080:d=1,drawbox=x=120:y=140:w=1680:h=680:color=#1E293B:t=fill,drawbox=x=180:y=220:w=700:h=90:color=#38BDF8:t=fill,drawbox=x=180:y=360:w=1200:h=45:color=#94A3B8:t=fill,drawbox=x=1240:y=660:w=560:h=200:color=#EF4444:t=fill,drawbox=x=1270:y=700:w=500:h=40:color=#FFFFFF:t=fill" \
  -f lavfi -i "color=c=#141A29:s=1920x1080:d=7,drawbox=x=120:y=140:w=1680:h=680:color=#1E293B:t=fill,drawbox=x=180:y=220:w=700:h=90:color=#38BDF8:t=fill,drawbox=x=180:y=360:w=1200:h=45:color=#94A3B8:t=fill,drawbox=x=180:y=440:w=960:h=45:color=#64748B:t=fill" \
  -f lavfi -i "color=c=#020203:s=1920x1080:d=2" \
  -f lavfi -i "color=c=#0F172A:s=1920x1080:d=8,drawbox=x=100:y=100:w=820:h=880:color=#1E1B4B:t=fill,drawbox=x=980:y=100:w=840:h=880:color=#064E3B:t=fill,drawbox=x=160:y=180:w=620:h=70:color=#A78BFA:t=fill,drawbox=x=1040:y=180:w=620:h=70:color=#34D399:t=fill" \
  -f lavfi -i "color=c=#052E16:s=1920x1080:d=8,drawbox=x=200:y=200:w=1520:h=680:color=#14532D:t=fill,drawbox=x=280:y=300:w=420:h=420:color=#22C55E:t=fill,drawbox=x=760:y=300:w=860:h=180:color=#FACC15:t=fill,drawbox=x=760:y=540:w=680:h=180:color=#F97316:t=fill" \
  -f lavfi -i "sine=frequency=440:duration=32" \
  -f lavfi -i "anullsrc=r=44100:cl=mono:d=4" \
  -filter_complex "[0:v][1:v][2:v][3:v][4:v][5:v]concat=n=6:v=1:a=0[v];[6:a][7:a]concat=n=2:v=0:a=1[a]" \
  -map "[v]" -map "[a]" -c:v libx264 -preset veryfast -pix_fmt yuv420p -r 30 -c:a aac "$DEMO"

echo "==> [2/4] Baseline: naive ffmpeg tile=4x4..."
T0=$(date +%s%3N)
ffmpeg -hide_banner -loglevel error -y -i "$DEMO" -vf "fps=16/36,scale=480:-2,tile=4x4" "$OUT/baseline_ffmpeg_tile.jpg"
T1=$(date +%s%3N)
echo "  ffmpeg baseline -> $OUT/baseline_ffmpeg_tile.jpg in $((T1 - T0))ms"

echo "==> [3/4] Running vpeek review (paginated) / overview / zoom..."
"$VPEEK" review "$DEMO" -o "$OUT/vpeek_review.jpg" --interval 2.0 --tiles-per-page 16 --model claude
"$VPEEK" overview "$DEMO" -o "$OUT/vpeek_overview.jpg" --model claude
"$VPEEK" zoom "$DEMO" 00:09..00:12 -o "$OUT/zoom_bug" --fps 2

echo "==> [4/4] Done! Artifacts in $OUT"
