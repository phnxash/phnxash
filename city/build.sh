#!/usr/bin/env bash
# Render the night city in Blender, draw the animation over it and pack it for the profile page.
# Usage: city/build.sh OUTPUT_DIR
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"
work="$(mktemp -d)"
python="${PYTHON:-python}"
"$python" "$here/scene.py" "$here/../profile/data.json" "$work/plate" --width "${PLATE_WIDTH:-1920}" --samples "${SAMPLES:-80}" > "$work/blender.log" \
  || { tail -40 "$work/blender.log"; exit 1; }
"$python" "$here/bird.py" "$work/plate" "$work/bird" --samples "${BIRD_SAMPLES:-16}" >> "$work/blender.log" \
  || { tail -40 "$work/blender.log"; exit 1; }
"$python" "$here/compose.py" "$work/plate" "$work/bird" "$work/frames"
mkdir -p "$out"
"$python" "$here/pack.py" "$work/frames/full" "$out/city.webp"
"$python" "$here/pack.py" "$work/frames/small" "$out/city-small.webp"
rm -rf "$work"
