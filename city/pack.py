"""Turns the frames into an animated WebP.

    python pack.py FRAMES_DIR OUT.webp [--fps 12] [--quality 52]

Blocks of the picture that have hardly changed since the last frame are left
exactly as they were, which lets the encoder skip them.
"""
import argparse
import glob

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("out")
ap.add_argument("--fps", type=int, default=12)
ap.add_argument("--quality", type=int, default=52)
ap.add_argument("--still", type=int, default=8, help="changes this small (of 255) are ignored")
args = ap.parse_args()

canvas, frames = None, []
for path in sorted(glob.glob(args.frames + "/f*.png")):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    if canvas is None:
        canvas = a.copy()
    else:
        h, w = a.shape[:2]
        diff = np.zeros(((h + 7) // 8 * 8, (w + 7) // 8 * 8), np.int16)
        diff[:h, :w] = np.abs(a - canvas).max(axis=2)
        blocks = diff.reshape(diff.shape[0] // 8, 8, diff.shape[1] // 8, 8).transpose(0, 2, 1, 3)
        score = np.sort(blocks.reshape(blocks.shape[0], blocks.shape[1], 64), axis=2)[:, :, -5]
        move = np.kron(score > args.still, np.ones((8, 8), bool))[:h, :w]
        canvas[move] = a[move]
    frames.append(Image.fromarray(canvas.astype(np.uint8)))

frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps), loop=0,
               quality=args.quality, method=4, minimize_size=True)
