#!/usr/bin/env python3
"""Work out what `qvel` actually corresponds to.

`check_alignment.py` used median|fd - v| / median|v|, which degenerates to
1.000 because most frames are frozen. This script instead restricts the
comparison to frames where the joint really moved, and scans for the lag /
scaling that best explains qvel from qpos.

Usage:  python datasets/analyze_qvel.py <dir> [--image-free]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def load(path: Path):
    with h5py.File(path, "r") as h:
        d = h["data/demo_0"]
        ts = np.asarray(d["timestamp"][:], dtype=np.float64)
        q = np.asarray(d["observations/qpos"][:], dtype=np.float64)
        v = np.asarray(d["observations/qvel"][:], dtype=np.float64)
    return ts, q, v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--limit", type=int, default=0, help="use only first N episodes")
    ap.add_argument("--min-move", type=float, default=1e-4,
                    help="rad of per-frame motion to count a joint as moving")
    args = ap.parse_args()

    root = Path(args.target)
    files = sorted(root.glob("episode_*.hdf5"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no episodes under {root}", file=sys.stderr)
        return 2

    MOVE_TOL = args.min_move

    lags = list(range(-3, 4))
    lag_err = {k: [] for k in lags}
    lag_corr = {k: [] for k in lags}
    ratio_all = []
    impl_dt = []
    move_frac = []
    n_moving = 0
    n_total = 0
    vf_pairs = []

    for p in files:
        ts, q, v = load(p)
        n = len(ts)
        if n < 10:
            continue
        dt = np.diff(ts)
        with np.errstate(invalid="ignore", divide="ignore"):
            fd = np.diff(q, axis=0) / dt[:, None]      # fd[i] ~ i -> i+1
        moved = np.abs(np.diff(q, axis=0)) > MOVE_TOL  # per joint
        n_total += moved.size
        n_moving += int(moved.sum())
        move_frac.append(float(moved.mean()))

        for k in lags:
            i = np.arange(len(fd))
            j = i + k
            ok = (j >= 0) & (j < len(v))
            a = fd[i[ok]]
            b = v[j[ok]]
            m = moved[i[ok]]
            a, b = a[m], b[m]
            if a.size < 50:
                continue
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            if a.size < 50 or np.std(b) == 0:
                continue
            lag_err[k].append(float(np.median(np.abs(a - b)) /
                                    (np.median(np.abs(b)) + 1e-12)))
            lag_corr[k].append(float(np.corrcoef(a, b)[0, 1]))
            if k == 0:
                vf_pairs.append((a, b))

        # implied dt: if v is a true velocity, dq / v should equal the real dt
        with np.errstate(invalid="ignore", divide="ignore"):
            dq = np.diff(q, axis=0)
            r = np.abs(dq / v[:-1])
        r = r[moved & np.isfinite(r) & (np.abs(v[:-1]) > 1e-3)]
        if r.size:
            impl_dt.append(r)

        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = v[:-1][moved] / fd[moved]
        ratio = ratio[np.isfinite(ratio)]
        if ratio.size:
            ratio_all.append(np.clip(ratio, -5, 5))

    print(f"episodes analysed      : {len(files)}")
    print(f"joint-frame samples    : {n_total}")
    print(f"  of which moving      : {n_moving} ({n_moving / max(n_total,1):.1%})")
    if move_frac:
        print(f"  per-episode moving   : median {np.median(move_frac):.1%}")
    print()
    print("lag scan  (fd[t+k] vs qvel[t], restricted to moving joints)")
    print(f"  {'lag':>4} {'rel err':>9} {'corr':>7}  episodes")
    for k in lags:
        if not lag_err[k]:
            continue
        print(f"  {k:>4} {np.median(lag_err[k]):>9.3f} "
              f"{np.median(lag_corr[k]):>7.3f}  {len(lag_err[k])}")
    print()
    if ratio_all:
        rr = np.concatenate(ratio_all)
        print(f"qvel / (d qpos/dt) on moving joints : "
              f"median {np.median(rr):.3f}  IQR "
              f"[{np.percentile(rr,25):.3f}, {np.percentile(rr,75):.3f}]")
    if impl_dt:
        dd = np.concatenate(impl_dt)
        print(f"implied dt = |dq / qvel|             : "
              f"median {np.median(dd)*1000:.2f} ms  (nominal 33.33 ms)"
              f"  IQR [{np.percentile(dd,25)*1000:.2f}, {np.percentile(dd,75)*1000:.2f}] ms")
    if vf_pairs:
        a = np.concatenate([x for x, _ in vf_pairs])
        b = np.concatenate([y for _, y in vf_pairs])
        print()
        print(f"on moving joints: |qvel| median {np.median(np.abs(b)):.5f}   "
              f"|fd| median {np.median(np.abs(a)):.5f}   "
              f"corr {np.corrcoef(a, b)[0,1]:.3f}")
        slope = float(np.polyfit(a, b, 1)[0])
        print(f"linear fit qvel ~ {slope:.3f} * fd + c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
