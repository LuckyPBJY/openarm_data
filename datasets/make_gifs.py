#!/usr/bin/env python3
"""Convert the exported visualization mp4s into GIFs (for slides / chat).

Usage:
    python datasets/make_gifs.py <mp4_dir> <out_dir> [--fps 12.5] [--width 720]
                                 [--max-seconds 0] [--colors 256]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image


def convert(src: Path, dst: Path, fps: float, width: int, max_seconds: float, colors: int):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1.0, src_fps / fps)
    limit = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_seconds > 0:
        limit = min(limit, int(max_seconds * src_fps))

    frames = []
    idx = 0
    next_keep = 0
    while idx < limit:
        ok, fr = cap.read()
        if not ok:
            break
        if idx >= next_keep:
            h, w = fr.shape[:2]
            nh = max(1, round(h * width / w))
            if (w, h) != (width, nh):
                fr = cv2.resize(fr, (width, nh), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            frames.append(img.quantize(colors=colors, method=Image.MEDIANCUT))
            next_keep = round(len(frames) * step)
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"no frames decoded from {src}")

    delay = max(2, round(100.0 / fps))  # GIF delay unit = 10 ms
    frames[0].save(dst, save_all=True, append_images=frames[1:], loop=0,
                   duration=delay * 10, optimize=True, disposal=2)
    return len(frames), delay


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mp4_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--colors", type=int, default=256)
    args = ap.parse_args()

    src_dir = Path(args.mp4_dir)
    mp4s = sorted(src_dir.glob("*.mp4"))
    if not mp4s:
        print(f"no mp4 under {src_dir}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{len(mp4s)} 个 mp4 -> {out_dir}  (fps={args.fps}, 宽={args.width})")
    total = 0
    for k, p in enumerate(mp4s, 1):
        dst = out_dir / (p.stem + ".gif")
        n, delay = convert(p, dst, args.fps, args.width, args.max_seconds, args.colors)
        size = dst.stat().st_size / 1e6
        total += size
        print(f"  [{k:>2}/{len(mp4s)}] {p.name:<20} {n:>4} 帧  {n / args.fps:5.1f}s  "
              f"{size:5.1f}MB (delay {delay}cs)")
    print(f"完成，共 {total:.0f}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
