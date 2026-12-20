#!/usr/bin/env python3
"""VLA dataset quality checker for RBM OpenArm HDF5 episodes.

Scans episode_*.hdf5 files and reports structural, temporal, kinematic and
visual quality per episode, plus dataset-level coverage / duplication stats.

Usage:
  conda activate g1dwaq
  python datasets/qc_check.py datasets/
  python datasets/qc_check.py datasets/ --image-stride 10 --json qc_report.json
  python datasets/qc_check.py episode_18.hdf5 --verbose

Exit code: 0 if no episode is FAIL, 1 otherwise.

Thresholds live in THRESHOLDS below; override with flags where exposed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

try:
    import cv2
except ImportError:  # image checks become optional
    cv2 = None

CAMERAS = ("head", "left_wrist", "right_wrist")

THRESHOLDS = {
    "min_frames": 20,
    "min_duration_s": 2.0,
    "max_duration_s": 120.0,
    "dt_jitter_warn": 0.25,
    "dt_jitter_fail": 0.60,
    "gap_factor": 3.0,
    "gap_ratio_warn": 0.02,
    "frozen_std": 1e-6,
    "low_motion_std": 0.01,
    "low_motion_frac": 0.25,
    "spike_rad_per_frame": 0.35,
    "spike_ratio_warn": 0.01,
    "dark_mean": 6.0,
    "flat_std": 3.0,
    "blur_var": 15.0,
    "dark_ratio_warn": 0.02,
    "dup_ratio_warn": 0.01,
    "action_identical_tol": 1e-9,
}

LANG_KEYS = ("instruction", "language", "task", "prompt", "text", "annotation", "caption")


def _decode_jpeg(padded_row: np.ndarray, length: int) -> Optional[np.ndarray]:
    if cv2 is None or length <= 0:
        return None
    buf = np.frombuffer(padded_row[: int(length)].tobytes(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _hashes(values: np.ndarray, stride: int) -> List[str]:
    out = []
    for row in values[::stride]:
        out.append(hashlib.md5(np.ascontiguousarray(row).tobytes()).hexdigest())
    return out


@dataclass
class EpisodeReport:
    path: str
    demo: str = ""
    ok: bool = True
    frames: int = 0
    duration_s: float = 0.0
    hz: float = 0.0
    dt_jitter: float = 0.0
    gaps: int = 0
    cameras: Dict[str, int] = field(default_factory=dict)
    cam_len_mismatch: int = 0
    decode_fail: int = 0
    dark_ratio: float = 0.0
    blur_median: float = 0.0
    dup_ratio: float = 0.0
    nan_fields: List[str] = field(default_factory=list)
    frozen_joints: List[str] = field(default_factory=list)
    low_motion_joints: List[str] = field(default_factory=list)
    joint_std: List[float] = field(default_factory=list)
    spike_frames: int = 0
    spike_ratio: float = 0.0
    gripper_cycles: int = 0
    n_demos: int = 0
    meta_num_episodes: int = -1
    action_shape_ok: bool = True
    action_identical_to_qpos: bool = False
    action_best_lag: int = -1
    eef_identical_to_obs: Optional[bool] = None
    static_channels: List[str] = field(default_factory=list)
    language: str = "absent"
    issues: List[str] = field(default_factory=list)
    warns: List[str] = field(default_factory=list)
    qhash: str = ""

    def fail(self, msg: str) -> None:
        self.ok = False
        self.issues.append(msg)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)


def check_episode(path: Path, demo_index: int = 0, image_stride: int = 10) -> EpisodeReport:
    rep = EpisodeReport(path=str(path))
    with h5py.File(path, "r") as h5:
        demo_names = sorted(h5["data"].keys()) if "data" in h5 else []
        if not demo_names:
            rep.fail("no data/* group")
            return rep
        if demo_index >= len(demo_names):
            rep.fail(f"demo index {demo_index} out of range ({len(demo_names)})")
            return rep
        rep.n_demos = len(demo_names)
        if "meta" in h5 and "num_episodes" in h5["meta"]:
            rep.meta_num_episodes = int(np.asarray(h5["meta/num_episodes"][()]).ravel()[0])
            if rep.meta_num_episodes != rep.n_demos:
                rep.warn(f"meta/num_episodes={rep.meta_num_episodes} but {rep.n_demos} demo(s) on disk")
        rep.demo = demo_names[demo_index]
        demo = h5[f"data/{rep.demo}"]

        if "timestamp" not in demo:
            rep.fail("missing timestamp")
            return rep
        ts = np.asarray(demo["timestamp"][:], dtype=np.float64)
        rep.frames = int(ts.size)
        if rep.frames == 0:
            rep.fail("empty episode (0 frames)")
            return rep
        if rep.frames < THRESHOLDS["min_frames"]:
            rep.warn(f"short episode: {rep.frames} frames")

        obs = demo["observations"]
        if "qpos" not in obs:
            rep.fail("missing observations/qpos")
            return rep
        qpos = np.asarray(obs["qpos"][:], dtype=np.float64)
        rep.duration_s = float(ts[-1] - ts[0]) if rep.frames > 1 else 0.0
        rep.hz = float((rep.frames - 1) / rep.duration_s) if rep.duration_s > 0 else 0.0

        for name, arr in (("timestamp", ts), ("qpos", qpos)):
            if not np.all(np.isfinite(arr)):
                rep.nan_fields.append(name)
        if rep.nan_fields:
            rep.fail(f"non-finite values in {','.join(rep.nan_fields)}")

        # ---- timing -------------------------------------------------------
        if rep.frames > 2:
            dt = np.diff(ts)
            med = float(np.median(dt))
            if med <= 0:
                rep.fail("non-increasing timestamp")
            else:
                rep.dt_jitter = float(np.std(dt) / med)
                if rep.dt_jitter > THRESHOLDS["dt_jitter_fail"]:
                    rep.fail(f"timestamp jitter {rep.dt_jitter:.2f} (> fail)")
                elif rep.dt_jitter > THRESHOLDS["dt_jitter_warn"]:
                    rep.warn(f"timestamp jitter {rep.dt_jitter:.2f}")
                gaps = np.where(dt > THRESHOLDS["gap_factor"] * med)[0]
                rep.gaps = int(gaps.size)
                if rep.gaps / max(rep.frames - 1, 1) > THRESHOLDS["gap_ratio_warn"]:
                    rep.warn(f"{rep.gaps} frame-drop gaps ({gaps.size / (rep.frames - 1):.1%})")
                if not np.all(dt > 0):
                    rep.fail("timestamp not strictly increasing")

        if rep.duration_s < THRESHOLDS["min_duration_s"]:
            rep.fail(f"duration {rep.duration_s:.2f}s too short")
        elif rep.duration_s > THRESHOLDS["max_duration_s"]:
            rep.warn(f"duration {rep.duration_s:.1f}s unusually long")

        # ---- kinematics ---------------------------------------------------
        if qpos.ndim != 2:
            rep.fail(f"qpos ndim={qpos.ndim}, expected 2")
        elif rep.frames > 1:
            std = np.nanstd(qpos, axis=0)
            rep.joint_std = [float(s) for s in std]
            rep.frozen_joints = [str(i) for i in np.where(std < THRESHOLDS["frozen_std"])[0]]
            if rep.frozen_joints:
                rep.warn(f"frozen joints (zero variance): {','.join(rep.frozen_joints)}")
            rep.low_motion_joints = [str(i) for i in
                                     np.where((std < THRESHOLDS["low_motion_std"])
                                              & (std >= THRESHOLDS["frozen_std"]))[0]]
            if len(rep.low_motion_joints) >= max(2, int(THRESHOLDS["low_motion_frac"] * qpos.shape[1])):
                rep.warn(f"{len(rep.low_motion_joints)}/{qpos.shape[1]} joints barely move "
                         f"(std<{THRESHOLDS['low_motion_std']}): {','.join(rep.low_motion_joints)}")
            dq = np.abs(np.diff(qpos, axis=0))
            spikes = np.where((dq > THRESHOLDS["spike_rad_per_frame"]).any(axis=1))[0]
            rep.spike_frames = int(spikes.size)
            rep.spike_ratio = rep.spike_frames / max(rep.frames - 1, 1)
            if rep.spike_ratio > THRESHOLDS["spike_ratio_warn"]:
                rep.warn(f"{rep.spike_frames} frames with >{THRESHOLDS['spike_rad_per_frame']} rad jump")
            if qpos.shape[1] >= 16:
                grip = np.stack([qpos[:, 7], qpos[:, 15]], axis=1)
                closed = np.nanmean(grip, axis=1) > np.nanmedian(grip)
                rep.gripper_cycles = int(np.count_nonzero(np.diff(closed.astype(int))))
            rep.qhash = hashlib.md5(np.ascontiguousarray(
                np.round(qpos, 4).astype(np.float32).tobytes())).hexdigest()

        # ---- action channel checks ---------------------------------------
        if "actions" not in demo:
            rep.fail("missing actions (no learning target)")
        else:
            act = np.asarray(demo["actions"][:], dtype=np.float64)
            if act.shape != qpos.shape:
                rep.action_shape_ok = False
                rep.fail(f"actions {act.shape} != qpos {qpos.shape}")
            elif not np.all(np.isfinite(act)):
                rep.fail("non-finite values in actions")
            elif rep.frames > 2:
                if np.max(np.abs(act - qpos)) <= THRESHOLDS["action_identical_tol"]:
                    rep.action_identical_to_qpos = True
                    rep.warn("actions are a bit-exact copy of qpos -> no supervision "
                             "beyond the observation (model can copy input to output)")
                else:
                    errs = {k: float(np.mean(np.abs(act[:-k] - qpos[k:]))) for k in (1, 2, 3)
                            if rep.frames > k}
                    best = min(errs, key=errs.get)
                    zero = float(np.mean(np.abs(act - qpos)))
                    rep.action_best_lag = int(best) if errs[best] < zero else 0
                    if rep.action_best_lag != 1:
                        rep.warn(f"action/next-state alignment lag={rep.action_best_lag} "
                                 f"(expected 1 for position targets)")

        for name in ("actions_base", "actions_eef"):
            if name in demo:
                arr = np.asarray(demo[name][:])
                if arr.size and np.max(np.abs(arr)) == 0.0:
                    rep.static_channels.append(name)
        for name in ("cmd_vel",):
            if name in obs:
                arr = np.asarray(obs[name][:])
                if arr.size and np.max(np.abs(arr)) == 0.0:
                    rep.static_channels.append(f"obs/{name}")
        if "actions_eef" in demo and "eef" in obs:
            rep.eef_identical_to_obs = bool(np.allclose(
                np.asarray(demo["actions_eef"][:]), np.asarray(obs["eef"][:])))
            if rep.eef_identical_to_obs:
                rep.warn("actions_eef is a copy of observations/eef (same degeneracy as actions)")
        if rep.static_channels:
            rep.warn(f"all-zero channels (never used): {','.join(rep.static_channels)}")

        # ---- cameras ------------------------------------------------------
        images = obs.get("images")
        if images is None:
            rep.fail("missing observations/images")
        else:
            hashes: List[str] = []
            laplacians: List[float] = []
            flat = dark = decoded = 0
            for cam in CAMERAS:
                if cam not in images:
                    rep.fail(f"missing camera '{cam}'")
                    continue
                n_rows = int(images[cam].shape[0])
                rep.cameras[cam] = n_rows
                if n_rows != rep.frames:
                    rep.cam_len_mismatch += 1
                    rep.fail(f"camera '{cam}' frames {n_rows} != timestamp {rep.frames}")
                key = f"{cam}_lengths"
                if key not in images:
                    rep.warn(f"missing images/{key}")
                    continue
                idx = np.arange(0, n_rows, max(1, image_stride))
                lens = np.asarray(images[key][idx], dtype=np.int32)
                if int(images[key].shape[0]) != n_rows:
                    rep.fail(f"images/{key} length {images[key].shape[0]} != rows {n_rows}")
                    continue
                if cv2 is None or n_rows == 0:
                    continue
                rows = np.asarray(images[cam][idx])
                for row, ln in zip(rows, lens):
                    img = _decode_jpeg(row, int(ln))
                    if img is None:
                        rep.decode_fail += 1
                        continue
                    decoded += 1
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if float(gray.mean()) < THRESHOLDS["dark_mean"]:
                        dark += 1
                    if float(gray.std()) < THRESHOLDS["flat_std"]:
                        flat += 1
                    laplacians.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                    hashes.append(hashlib.md5(img.tobytes()).hexdigest())
            if decoded:
                rep.dark_ratio = (dark + flat) / decoded
                rep.blur_median = float(np.median(laplacians))
                if decoded > 1:
                    dup = sum(1 for a, b in zip(hashes, hashes[1:]) if a == b)
                    rep.dup_ratio = dup / (decoded - 1)
                if rep.decode_fail:
                    rep.fail(f"{rep.decode_fail} JPEG frames failed to decode")
                if rep.dark_ratio > THRESHOLDS["dark_ratio_warn"]:
                    rep.fail(f"{rep.dark_ratio:.1%} black/blank frames")
                if rep.blur_median < THRESHOLDS["blur_var"]:
                    rep.warn(f"blurry video (lapvar median {rep.blur_median:.1f})")
                if rep.dup_ratio > THRESHOLDS["dup_ratio_warn"]:
                    rep.warn(f"{rep.dup_ratio:.1%} duplicated consecutive frames")

        # ---- language annotation -----------------------------------------
        found = []
        h5.visititems(lambda name, obj: found.append(name)
                      if isinstance(obj, h5py.Dataset) and any(k in name.lower() for k in LANG_KEYS)
                      else None)
        if found:
            rep.language = "present: " + ",".join(found[:3])
        else:
            rep.warn("no language/instruction field -> not directly VLA-supervisable")

    return rep


def find_episodes(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    files = sorted(target.glob("episode_*.hdf5"))
    files += sorted(p for p in target.glob("*.hdf5") if p not in files and "tmp" not in p.name)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description="QC for RBM OpenArm VLA episodes")
    ap.add_argument("target", nargs="?", default="datasets", help="dir or .hdf5 file")
    ap.add_argument("--demo", type=int, default=0, help="demo index inside each file")
    ap.add_argument("--image-stride", type=int, default=10,
                    help="decode every Nth frame per camera (0 = all)")
    ap.add_argument("--json", default="", help="write full report to this JSON path")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).expanduser()
    if not target.exists():
        print(f"path not found: {target}", file=sys.stderr)
        return 2
    files = find_episodes(target)
    if not files:
        print(f"no episode_*.hdf5 under {target}", file=sys.stderr)
        return 2

    stride = args.image_stride if args.image_stride > 0 else 1
    reports: List[EpisodeReport] = []
    for path in files:
        try:
            rep = check_episode(path, demo_index=args.demo, image_stride=stride)
        except Exception as exc:  # corrupt / truncated file
            rep = EpisodeReport(path=str(path))
            rep.fail(f"unreadable: {type(exc).__name__}: {exc}")
        reports.append(rep)
        flag = "FAIL" if not rep.ok else ("WARN" if rep.warns else "PASS")
        print(f"[{flag}] {path.name:24s} frames={rep.frames:<5d} "
              f"{rep.duration_s:6.2f}s {rep.hz:5.1f}Hz jitter={rep.dt_jitter:.2f} "
              f"drops={rep.gaps} spikes={rep.spike_frames} dark={rep.dark_ratio:.0%}")
        for msg in rep.issues:
            print(f"         x {msg}")
        if args.verbose:
            for msg in rep.warns:
                print(f"         ! {msg}")

    fails = [r for r in reports if not r.ok]
    warns = [r for r in reports if r.ok and r.warns]
    total_frames = sum(r.frames for r in reports)
    durations = [r.duration_s for r in reports if r.duration_s > 0]
    print("\n===== dataset summary =====")
    print(f"episodes      : {len(reports)}  PASS={len(reports)-len(fails)-len(warns)} "
          f"WARN={len(warns)} FAIL={len(fails)}")
    print(f"total frames  : {total_frames}  ({total_frames/30.0/60.0:.1f} min @30Hz)")
    if durations:
        print(f"duration      : min={min(durations):.2f}s median={np.median(durations):.2f}s "
              f"max={max(durations):.2f}s")

    dupes: Dict[str, List[str]] = {}
    for r in reports:
        if r.qhash:
            dupes.setdefault(r.qhash, []).append(Path(r.path).name)
    dup_groups = [v for v in dupes.values() if len(v) > 1]
    print(f"unique qpos   : {len(dupes)}  duplicate groups={len(dup_groups)}")
    for grp in dup_groups[:5]:
        print(f"  x near-duplicate trajectories: {', '.join(grp)}")

    langs = sum(1 for r in reports if r.language != "absent")
    print(f"language tags : {langs}/{len(reports)} episodes")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"episodes": [asdict(r) for r in reports],
             "summary": {"n": len(reports), "fails": len(fails), "warns": len(warns),
                         "total_frames": total_frames, "duplicate_groups": len(dup_groups)}},
            indent=2))
        print(f"wrote {args.json}")

    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
