#!/usr/bin/env python3
"""Verify that images / actions / states really share one timeline.

For every episode it checks
  1. every stream has the same length as `timestamp` (1:1 indexing)
  2. per-camera duplicate consecutive JPEG payloads (a slow camera that gets
     repeated would show up here)
  3. per-camera JPEG payload size variation over time
  4. qpos vs qvel consistency (qvel ~= d qpos / dt) as an independent proof
     that states and timestamps describe the same instant
  5. the sync settings embedded in meta/config (sync_slop, control_hz)

Usage:
  python datasets/check_alignment.py <dir> [--bytes-sample 15] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")
QVEL_MOVE_TOL = 0.01      # rad per frame: only compare where the joint really moved


def decode_str(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def check_one(path: Path, bytes_sample: bool) -> dict:
    r = {"file": path.name, "ok": True, "problems": [], "notes": []}
    with h5py.File(path, "r") as h5:
        demos = sorted(h5["data"].keys())
        if not demos:
            r["ok"] = False
            r["problems"].append("no demos")
            return r
        d = h5[f"data/{demos[0]}"]
        obs = d["observations"]
        img = obs["images"]

        ts = np.asarray(d["timestamp"][:], dtype=np.float64)
        n = int(ts.size)
        r["frames"] = n

        declared = {
            "timestamp": n,
            "observations/qpos": int(obs["qpos"].shape[0]),
        }
        for k in ("actions", "actions_base", "actions_eef"):
            if k in d:
                declared[k] = int(d[k].shape[0])
        for k in ("qvel", "eef", "odom", "cmd_vel"):
            if k in obs:
                declared[f"observations/{k}"] = int(obs[k].shape[0])
        for c in CAMERAS:
            declared[f"images/{c}"] = int(img[c].shape[0])
            if f"{c}_lengths" in img:
                declared[f"images/{c}_lengths"] = int(img[f"{c}_lengths"].shape[0])
        r["streams"] = declared

        mismatched = {k: v for k, v in declared.items() if v != n}
        if mismatched:
            r["ok"] = False
            r["problems"].append(f"length mismatch vs timestamp({n}): {mismatched}")

        # --- duplicate frames, cheap pass on JPEG payload lengths ---------
        r["cam"] = {}
        for c in CAMERAS:
            key = f"{c}_lengths"
            if key not in img:
                continue
            lens = np.asarray(img[key][:], dtype=np.int64)
            same = np.count_nonzero(np.diff(lens) == 0)
            entry = {
                "dup_len": int(same),
                "dup_len_ratio": float(same / max(lens.size - 1, 1)),
                "len_min": int(lens.min()), "len_max": int(lens.max()),
                "len_std": float(lens.std()),
            }
            if bytes_sample:
                rows = np.asarray(img[c][:])
                eq = sum(1 for i in range(1, rows.shape[0])
                         if np.array_equal(rows[i], rows[i - 1]))
                entry["dup_identical"] = int(eq)
                entry["dup_identical_ratio"] = float(eq / max(rows.shape[0] - 1, 1))
                del rows
            r["cam"][c] = entry
            if entry["dup_len_ratio"] > 0.02:
                r["notes"].append(
                    f"{c}: {entry['dup_len']} identical-length consecutive frames "
                    f"({entry['dup_len_ratio']:.1%})")
            if entry["len_std"] == 0:
                r["ok"] = False
                r["problems"].append(f"{c}: every frame has the same byte length (frozen camera?)")

        # --- qvel vs qpos self-consistency -------------------------------
        # Restrict to joints that actually moved: over all frames the medians
        # are dominated by frozen samples and the ratio degenerates to 1.0.
        if "qvel" in obs and n > 5:
            q = np.asarray(obs["qpos"][:], dtype=np.float64)
            v = np.asarray(obs["qvel"][:], dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                center = np.full_like(q, np.nan)
                center[1:-1] = (q[2:] - q[:-2]) / (ts[2:, None] - ts[:-2, None])
            moved = np.abs(np.diff(q, axis=0)) > QVEL_MOVE_TOL
            mask = np.zeros_like(q, dtype=bool)
            mask[1:-1] = moved[:-1] & moved[1:]
            a, b = center[mask], v[mask]
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            r["qvel_moving_samples"] = int(a.size)
            if a.size >= 50 and np.std(a) > 0 and np.std(b) > 0:
                corr = float(np.corrcoef(a, b)[0, 1])
                r["qvel_corr"] = corr
                r["qvel_slope"] = float(np.polyfit(a, b, 1)[0])
                if corr < 0.8:
                    r["notes"].append(
                        f"qvel weakly correlated with d(qpos)/dt (corr {corr:.2f})")

        # --- embedded sync config ----------------------------------------
        cfg = None
        if "meta" in h5 and "config" in h5["meta"]:
            try:
                cfg = json.loads(decode_str(h5["meta/config"][()]))
            except Exception:
                cfg = None
        if cfg:
            r["sync_slop"] = cfg.get("sync_slop")
            r["control_hz"] = cfg.get("control_hz")
            r["jpeg_quality"] = cfg.get("jpeg_quality")
        r["actual_hz"] = float((n - 1) / (ts[-1] - ts[0])) if n > 1 and ts[-1] > ts[0] else 0.0
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--bytes-sample", type=int, default=0,
                    help="fully compare frames in the N smallest episodes")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    target = Path(args.target)
    files = sorted(target.glob("episode_*.hdf5")) if target.is_dir() else [target]
    if not files:
        print(f"no episodes under {target}", file=sys.stderr)
        return 2

    if args.bytes_sample:
        files_for_bytes = set(
            p.name for p in sorted(files, key=lambda p: p.stat().st_size)[:args.bytes_sample])
    else:
        files_for_bytes = set()

    reps = []
    for i, p in enumerate(files, 1):
        try:
            reps.append(check_one(p, bytes_sample=p.name in files_for_bytes))
        except Exception as exc:
            reps.append({"file": p.name, "ok": False,
                         "problems": [f"unreadable: {type(exc).__name__}: {exc}"],
                         "notes": []})

    bad = [r for r in reps if not r["ok"]]
    noted = [r for r in reps if r["notes"]]
    print(f"episodes checked : {len(reps)}")
    print(f"length mismatch  : {len(bad)}")
    print(f"with notes       : {len(noted)}")
    for r in bad[:15]:
        print(f"  [FAIL] {r['file']}: {'; '.join(r['problems'])}")
    for r in noted[:15]:
        print(f"  [NOTE] {r['file']}: {'; '.join(r['notes'])}")

    keys = ("sync_slop", "control_hz", "jpeg_quality", "actual_hz")
    print("\nper-episode recording settings (unique values):")
    for k in keys:
        vals = {round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)
                for r in reps if r.get(k) is not None}
        print(f"  {k:14s}: {sorted(vals, key=str)}")

    corrs = [r["qvel_corr"] for r in reps if "qvel_corr" in r]
    slopes = [r["qvel_slope"] for r in reps if "qvel_slope" in r]
    if corrs:
        print(f"\nqvel vs central d(qpos)/dt (moving joints only)")
        print(f"  corr  : median={np.median(corrs):.3f}  min={np.min(corrs):.3f}")
        print(f"  slope : median={np.median(slopes):.3f} "
              f"(<1 means qvel is a smoothed/attenuated estimate)")
    dups = {c: np.mean([r["cam"][c]["dup_len_ratio"] for r in reps if c in r.get("cam", {})])
            for c in CAMERAS}
    if dups:
        print("mean dup-length ratio per camera :",
              {k: round(float(v), 5) for k, v in dups.items()})
    identical = {c: sum(r["cam"][c].get("dup_identical", 0)
                        for r in reps if c in r.get("cam", {}))
                 for c in CAMERAS}
    print("total byte-identical consecutive frames (sampled episodes):", identical)

    if args.json:
        Path(args.json).write_text(json.dumps(reps, indent=2))
        print(f"\nwrote {args.json}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
