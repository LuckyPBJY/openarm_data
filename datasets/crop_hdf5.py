#!/usr/bin/env python3
"""Crop RBM OpenArm episodes using a per-file frame index.

Selection file format (produced by datasets/viewer):
    {
      "episode_178.hdf5": {"start": 12, "end": 470},
      ...
    }

`start` and `end` are BOTH inclusive frame indices, so the kept frames are
`start .. end` and the output has `end - start + 1` frames. Every dataset whose first dimension
equals the episode frame count is sliced with the SAME index set, so all
streams stay 1:1 with `timestamp`. Nothing is resampled or re-indexed, and
original JPEG payloads are copied byte-for-byte (no re-encoding).

Usage:
  python datasets/crop_hdf5.py selection.json --src DIR --dst DIR
  python datasets/crop_hdf5.py selection.json --src DIR --dst DIR --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROW_BLOCK = 32          # rows copied per write (keeps memory bounded)


def _creation_kwargs(ds: h5py.Dataset, new_shape: tuple) -> dict:
    kw: dict = {}
    if ds.chunks is not None:
        kw["chunks"] = tuple(max(1, min(c, s)) for c, s in zip(ds.chunks, new_shape))
    if ds.compression is not None:
        kw["compression"] = ds.compression
        if ds.compression_opts is not None:
            kw["compression_opts"] = ds.compression_opts
    if ds.shuffle:
        kw["shuffle"] = True
    if ds.fletcher32:
        kw["fletcher32"] = True
    if ds.scaleoffset is not None:
        kw["scaleoffset"] = ds.scaleoffset
    return kw


def _copy_attrs(src, dst) -> None:
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def _copy_scalar(src_ds: h5py.Dataset, dst_grp: h5py.Group, name: str) -> None:
    out = dst_grp.create_dataset(name, data=src_ds[()], dtype=src_ds.dtype)
    _copy_attrs(src_ds, out)


def _copy_rows(src_ds: h5py.Dataset, dst_grp: h5py.Group, name: str, lo: int, hi: int) -> None:
    """Copy src_ds[lo:hi] into a new dataset preserved exactly."""
    n = hi - lo
    new_shape = (n,) + src_ds.shape[1:]
    out = dst_grp.create_dataset(name, shape=new_shape, dtype=src_ds.dtype,
                                 **_creation_kwargs(src_ds, new_shape))
    for a in range(lo, hi, ROW_BLOCK):
        b = min(a + ROW_BLOCK, hi)
        out[a - lo:b - lo] = src_ds[a:b]
    _copy_attrs(src_ds, out)


def crop_episode(src: Path, dst: Path, start: int, end: int, dry_run: bool = False) -> dict:
    rep = {"src": src.name, "dst": dst.name, "start": start, "end": end,
           "sliced": [], "copied": [], "ok": True, "problems": []}
    with h5py.File(src, "r") as hin:
        demos = sorted(hin["data"].keys())
        if not demos:
            rep["ok"] = False
            rep["problems"].append("no demos")
            return rep
        demo = hin[f"data/{demos[0]}"]
        n = int(demo["timestamp"].shape[0])
        rep["src_frames"] = n
        if not (0 <= start <= end < n):
            rep["ok"] = False
            rep["problems"].append(f"index [{start},{end}] out of range for N={n} frames")
            return rep
        lo, hi = start, end + 1          # half-open slice internally
        rep["out_frames"] = end - start + 1

        plan: list[tuple[str, str, int, int, str]] = []

        def walk(src_obj, path: str) -> None:
            for key in src_obj:
                child_path = f"{path}/{key}"
                node = src_obj[key]
                if isinstance(node, h5py.Group):
                    plan.append(("group", child_path, 0, 0, ""))
                    walk(node, child_path)
                else:
                    dim0 = node.shape[0] if node.shape != () else -1
                    if dim0 == n:
                        plan.append(("slice", child_path, lo, hi, str(node.dtype)))
                    else:
                        plan.append(("copy", child_path, 0, 0, str(node.dtype)))

        walk(demo, "data/demo_0")
        for key in hin:
            if key == "data":
                continue
            node = hin[key]
            if isinstance(node, h5py.Group):
                plan.append(("group", key, 0, 0, ""))
                walk(node, key)
            else:
                dim0 = node.shape[0] if node.shape != () else -1
                plan.append(("copy", key, 0, 0, str(node.dtype)))

        if dry_run:
            rep["sliced"] = [p[1] for p in plan if p[0] == "slice"]
            rep["copied"] = [p[1] for p in plan if p[0] == "copy"]
            return rep

        dst.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(dst, "w") as hout:
            _copy_attrs(hin, hout)
            for kind, path, lo, hi, _dtype in plan:
                src_node = hin[path]
                if kind == "group":
                    g = hout.require_group(path)
                    _copy_attrs(src_node, g)
                    continue
                parent_path, _, name = path.rpartition("/")
                parent = hout.require_group(parent_path) if parent_path else hout
                if kind == "slice":
                    _copy_rows(src_node, parent, name, lo, hi)
                    rep["sliced"].append(path)
                else:
                    _copy_scalar(src_node, parent, name)
                    rep["copied"].append(path)

    rep["ok"] = _verify(dst, rep["out_frames"], rep["problems"])
    return rep


def _verify(path: Path, expected: int, problems: list) -> bool:
    """Re-open the output and prove every per-frame stream still matches."""
    ok = True
    with h5py.File(path, "r") as h:
        ts = h["data/demo_0/timestamp"].shape[0]
        if ts != expected:
            problems.append(f"timestamp {ts} != expected {expected}")
            ok = False
        offenders = []

        def walk(obj, p=""):
            for k in obj:
                cp = f"{p}/{k}"
                node = obj[k]
                if isinstance(node, h5py.Group):
                    walk(node, cp)
                elif node.shape != () and node.shape[0] == expected:
                    pass

        dims = {}
        h.visititems(lambda n, o: dims.__setitem__(n, o.shape) if isinstance(o, h5py.Dataset) else None)
        for name, shape in dims.items():
            if len(shape) and shape[0] > 0 and shape[0] != expected and name.startswith("data/demo_0/"):
                offenders.append(f"{name}={shape[0]}")
        if offenders:
            problems.append("frames not aligned: " + ", ".join(offenders))
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Crop episodes by per-file frame index")
    ap.add_argument("selection", help="selection.json from the viewer")
    ap.add_argument("--src", required=True, help="directory with original episodes")
    ap.add_argument("--dst", required=True, help="output directory")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sel = json.loads(Path(args.selection).read_text())
    src_dir, dst_dir = Path(args.src), Path(args.dst)
    out = []
    bad = 0
    for name, spec in sel.items():
        src = src_dir / name
        if not src.exists():
            print(f"[MISS] {name}: not found in {src_dir}")
            bad += 1
            continue
        start, end = int(spec["start"]), int(spec["end"])
        dst = dst_dir / name
        rep = crop_episode(src, dst, start, end, dry_run=args.dry_run)
        out.append(rep)
        flag = "OK" if rep["ok"] else "FAIL"
        print(f"[{flag}] {name:24s} [{start:5d},{end:5d}] "
              f"{rep.get('src_frames','?')} -> {rep.get('out_frames','?')} frames")
        for p in rep["problems"]:
            print(f"        x {p}")
        if not rep["ok"]:
            bad += 1

    total_out = sum(r.get("out_frames", 0) for r in out if r["ok"])
    print(f"\n{len(out)} files, {bad} failed, {total_out} frames written"
          + (" (dry run)" if args.dry_run else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
