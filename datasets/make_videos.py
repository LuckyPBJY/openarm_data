#!/usr/bin/env python3
"""Export visualization videos for a sample of processed (cropped) OpenArm episodes.

Layout (1440x540):
    +--------------------------+------------+
    |                          | left_wrist |
    |          head            +------------+
    |                          | right_wrist|
    +--------------------------+------------+

Usage:
    python datasets/make_videos.py <crop_dir> <out_dir> [--n 10] [--fps 30]
                                   [--files a.hdf5,b.hdf5] [--scale 1.0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")
CANVAS_W, CANVAS_H = 1440, 540
HEAD_W, HEAD_H = 960, 540
SIDE_W, SIDE_H = 480, 270
GREEN, WHITE, GREY = (80, 220, 80), (255, 255, 255), (150, 150, 150)


def decode(img, lens, i):
    row = np.asarray(img[i])
    return cv2.imdecode(np.frombuffer(row[:int(lens[i])].tobytes(), np.uint8),
                        cv2.IMREAD_COLOR)


def pick_even(files, n):
    """Sample n episodes evenly across the duration range (short -> long)."""
    dur = []
    for p in files:
        with h5py.File(p, "r") as h:
            d = h["data"][next(iter(h["data"]))]
            t = d["timestamp"]
            dur.append(float(t[len(t) - 1] - t[0]))
    order = sorted(range(len(files)), key=lambda i: dur[i])
    if n >= len(order):
        return [files[i] for i in order]
    k = sorted({round(j * (len(order) - 1) / (n - 1)) for j in range(n)})
    return [files[i] for i in k]


def render(path, out_path, fps, scale):
    name = Path(path).name
    bad = 0
    with h5py.File(path, "r") as h:
        d = h["data"][next(iter(h["data"]))]
        obs = d["observations"]
        img = obs["images"]
        ts = np.asarray(d["timestamp"][:], np.float64)
        q = np.asarray(obs["qpos"][:], np.float64)
        lens = {c: np.asarray(img[f"{c}_lengths"][:], np.int32) for c in CAMERAS}
        n = len(ts)
        t0 = ts[0]

        w = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (CANVAS_W, CANVAS_H))
        if not w.isOpened():
            raise RuntimeError(f"cannot open video writer for {out_path}")

        for i in range(n):
            canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
            head = decode(img["head"], lens["head"], i)
            if head is not None:
                canvas[0:HEAD_H, 0:HEAD_W] = cv2.resize(head, (HEAD_W, HEAD_H))
            else:
                bad += 1
            for c, y in (("left_wrist", 0), ("right_wrist", SIDE_H)):
                im = decode(img[c], lens[c], i)
                if im is not None:
                    canvas[y:y + SIDE_H, HEAD_W:HEAD_W + SIDE_W] = cv2.resize(im, (SIDE_W, SIDE_H))
                else:
                    bad += 1

            cv2.line(canvas, (HEAD_W, 0), (HEAD_W, CANVAS_H), GREY, 1)
            cv2.line(canvas, (HEAD_W, SIDE_H), (CANVAS_W, SIDE_H), GREY, 1)
            for txt, org in (("head", (10, 28)),
                             ("left_wrist", (HEAD_W + 10, 28)),
                             ("right_wrist", (HEAD_W + 10, SIDE_H + 28))):
                cv2.putText(canvas, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)

            cv2.putText(canvas, f"{name}   frame {i + 1}/{n}   t={ts[i] - t0:6.2f}s",
                        (12, CANVAS_H - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)
            if q.ndim == 2 and q.shape[1] >= 16:
                cv2.putText(canvas, f"gripper  L={q[i, 7]:.3f}   R={q[i, 15]:.3f}",
                            (12, CANVAS_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)

            cv2.rectangle(canvas, (0, CANVAS_H - 4), (int(CANVAS_W * (i + 1) / n), CANVAS_H),
                          GREEN, -1)
            if scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            w.write(canvas)
        w.release()
    return n, bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("crop_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--files", default="", help="comma separated names; overrides --n")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    root = Path(args.crop_dir)
    files = sorted(root.glob("episode_*.hdf5"))
    if not files:
        print(f"no episodes under {root}", file=sys.stderr)
        return 2

    if args.files:
        chosen = [root / x.strip() for x in args.files.split(",") if x.strip()]
    else:
        chosen = pick_even(files, args.n)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"选中 {len(chosen)} 集 -> {out_dir}")
    total_bad = 0
    for k, p in enumerate(chosen, 1):
        outp = out_dir / (p.stem + ".mp4")
        n, bad = render(p, outp, args.fps, args.scale)
        total_bad += bad
        print(f"  [{k:>2}/{len(chosen)}] {p.name:<20} {n:>4} 帧 {n / args.fps:5.1f}s "
              f"{outp.stat().st_size / 1e6:5.1f}MB 坏帧 {bad}")
    print(f"完成，解码失败 {total_bad} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
