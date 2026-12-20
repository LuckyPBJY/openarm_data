#!/usr/bin/env python3
"""A-E quality metrics for schema v1.2 OpenArm episodes.

This script deliberately does NOT reuse the v1.0 assumptions.  Schema v1.2
changes both key names and semantics:

    actions                 (N,16)  commands the arm controllers actually received
                                    (rad; gripper in m).  NOT a copy of qpos.
    actions_eef             (N,14)  FK(actions) -> hand_tcp pose, world, quat xyzw
    actions_eef_intent      (N,14)  VR IK target hand_tcp pose, world, quat xyzw;
                                    NaN when the VR target is stale
    actions_eef_intent_valid(N,2)   freshness mask [left, right]
    meta/cmd_age            (N,4)   command age, one column per arm/gripper
    meta/intent_age         (N,2)   intent age [left, right]
    actions_base            --      removed
    qpos/qvel/eef/odom/cmd_vel/images -- unchanged

Usage:
    python datasets/metrics_report_v12.py <crop_dir> [--image-samples 12]
                                          [--csv out.csv] [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import h5py
import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")
CHUNK_H = 50
SPIKE_RAD = 0.35
MOVE_SMALL = 1e-4
MOVE_LARGE = 0.01
FLAT_JOINT = 0.05
STREAMS = (
    "timestamp", "observations/qpos", "observations/qvel", "observations/eef",
    "observations/odom", "observations/cmd_vel", "actions", "actions_eef",
    "actions_eef_intent", "actions_eef_intent_valid",
    "meta/cmd_age", "meta/intent_age",
)


def decode(img, lens, i):
    row = np.asarray(img[i])
    return cv2.imdecode(np.frombuffer(row[:int(lens[i])].tobytes(), np.uint8), cv2.IMREAD_COLOR)


def analyze(path: Path, image_samples: int) -> dict:
    m: dict = {"file": path.name}
    with h5py.File(path, "r") as h:
        m["schema"] = str(h.attrs.get("schema_version", "?"))
        d = h["data"][next(iter(h["data"].keys()))]
        o = d["observations"]
        img = o["images"]
        ts = np.asarray(d["timestamp"][:], np.float64)
        q = np.asarray(o["qpos"][:], np.float64)
        v = np.asarray(o["qvel"][:], np.float64)
        a = np.asarray(d["actions"][:], np.float64)
        ae = np.asarray(d["actions_eef"][:], np.float64)
        ai = np.asarray(d["actions_eef_intent"][:], np.float64)
        av = np.asarray(d["actions_eef_intent_valid"][:], bool)
        cmd_age = np.asarray(h["meta/cmd_age"][:], np.float64)
        int_age = np.asarray(h["meta/intent_age"][:], np.float64)
        lens = {c: np.asarray(img[f"{c}_lengths"][:], np.int32) for c in CAMERAS}
        n = int(ts.size)
        m["frames"] = n
        m["duration"] = float(ts[-1] - ts[0]) if n > 1 else 0.0
        m["state_dim"] = int(q.shape[1])

        # ---- A/B: alignment & timing -------------------------------------
        counts = {"timestamp": n}
        for p in STREAMS[1:]:
            obj = h[p] if p in h else d[p] if p in d else o[p] if p in o else None
            if obj is not None:
                counts[p] = int(obj.shape[0])
        for c in CAMERAS:
            counts[f"images/{c}"] = int(img[c].shape[0])
            counts[f"images/{c}_lengths"] = int(lens[c].size)
        m["n_streams"] = len(counts)
        m["bad_streams"] = {k: x for k, x in counts.items() if x != n}
        m["aligned"] = not m["bad_streams"]
        m["nonfinite_q"] = int(np.count_nonzero(~np.isfinite(q)))
        m["nonfinite_actions"] = int(np.count_nonzero(~np.isfinite(a)))

        if n > 2:
            dt = np.diff(ts)
            med = float(np.median(dt))
            gd = dt[dt < 3.0 * med]
            m["dt_median_ms"] = med * 1000
            m["dt_mean_ms"] = float(gd.mean() * 1000)
            m["jitter"] = float(np.std(gd) / med)
            m["beat_short"] = float(np.mean((gd >= 0.028) & (gd < 0.032)))
            m["beat_long"] = float(np.mean((gd >= 0.0355) & (gd < 0.042)))
            m["drops"] = int(np.count_nonzero(dt > 3.0 * med))
            m["max_gap_ratio"] = float(dt.max() / med)
            m["monotonic"] = bool(np.all(dt > 0))
            big = (dt > 3.0 * med).astype(np.int64)
            cs = np.concatenate([[0], np.cumsum(big)])
            if n > CHUNK_H:
                st = np.arange(0, n - CHUNK_H)
                en = np.minimum(st + CHUNK_H - 1, dt.size)
                m["gap_chunks"] = int(np.count_nonzero(cs[en] - cs[st]))
            else:
                m["gap_chunks"] = 0
        else:
            m.update(dt_median_ms=0.0, dt_mean_ms=0.0, jitter=0.0, beat_short=0.0,
                     beat_long=0.0, drops=0, max_gap_ratio=0.0, monotonic=True, gap_chunks=0)

        # ---- D1: state ----------------------------------------------------
        std = q.std(axis=0)
        span = np.percentile(q, 99, axis=0) - np.percentile(q, 1, axis=0)
        m["frozen_joints"] = int(np.count_nonzero(std == 0))
        m["flat_joints"] = int(np.count_nonzero(span < FLAT_JOINT))
        m["span_min"], m["span_max"] = float(span.min()), float(span.max())
        dq = np.abs(np.diff(q, axis=0))
        m["spike_ratio"] = float(np.count_nonzero((dq > SPIKE_RAD).any(axis=1)) / max(n - 1, 1))

        # ---- D2: command semantics (v1.2) ---------------------------------
        # placeholder: frames identical to the very first command row
        same = np.abs(a - a[0]).max(axis=1) < 1e-12
        pref = 0
        while pref < n and same[pref]:
            pref += 1
        m["placeholder_prefix"] = pref
        m["placeholder_ratio"] = pref / max(n, 1)
        m["placeholder_value"] = ",".join(f"{x:.3f}" for x in a[0])

        err = np.abs(a - q)
        m["track_err_med"] = float(np.median(err))
        m["track_err_p95"] = float(np.percentile(err, 95))
        m["track_err_max"] = float(err.max())
        m["action_step_med"] = float(np.median(np.abs(np.diff(a, axis=0))))

        # lag: command leading measurement.  Use the real-command segment only.
        lag_corr = {}
        if n - pref > 10:
            da = np.diff(a, axis=0)[pref:]
            dqq = np.diff(q, axis=0)[pref:]
            for k in range(-1, 5):
                if k >= 0:
                    x, y = da[:len(da) - k], dqq[k:]
                else:
                    x, y = da[-k:], dqq[:len(dqq) + k]
                msk = np.abs(x).max(axis=1) > 1e-3
                if msk.sum() < 20:
                    continue
                cs2 = [np.corrcoef(x[msk, j], y[msk, j])[0, 1]
                       for j in range(16)
                       if x[msk, j].std() > 1e-6 and y[msk, j].std() > 1e-6]
                lag_corr[k] = float(np.mean(cs2))
        m["lag_corr"] = json.dumps(lag_corr) if lag_corr else ""
        m["lag_best"] = max(lag_corr, key=lag_corr.get) if lag_corr else None
        m["lag_best_corr"] = max(lag_corr.values()) if lag_corr else None

        # gripper commands (m)
        if q.shape[1] >= 16:
            gl, gr = a[:, 7], a[:, 15]
            m["gripper_cmd_min"] = float(min(gl.min(), gr.min()))
            m["gripper_cmd_max"] = float(max(gl.max(), gr.max()))
            ev = 0
            for g in (gl, gr):
                lo, hi = g.min(), g.max()
                if hi - lo > 1e-4:
                    closed = g < (lo + hi) / 2
                    ev += int(np.count_nonzero(np.diff(closed.astype(int))))
            m["gripper_events"] = ev

        # qvel consistency
        cen = np.full_like(q, np.nan)
        cen[1:-1] = (q[2:] - q[:-2]) / (ts[2:, None] - ts[:-2, None])
        moved = np.abs(np.diff(q, axis=0)) > MOVE_LARGE
        mask = np.zeros_like(q, bool)
        mask[1:-1] = moved[:-1] & moved[1:]
        x, y = cen[mask], v[mask]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 50 and x[ok].std() > 0 and y[ok].std() > 0:
            m["qvel_corr"] = float(np.corrcoef(x[ok], y[ok])[0, 1])
            m["qvel_slope"] = float(np.polyfit(x[ok], y[ok], 1)[0])
        else:
            m["qvel_corr"] = m["qvel_slope"] = None

        # eef quaternion: metadata says xyzw, so w is the 7th/last component
        for arm, sl in (("L", slice(0, 7)), ("R", slice(7, 14))):
            qq = ae[:, sl][:, 3:7]
            m[f"eef_quat_norm_{arm}"] = float(np.nanmedian(np.linalg.norm(qq, axis=1)))

        # ---- D3: intent ---------------------------------------------------
        m["intent_valid_L"] = float(av[:, 0].mean())
        m["intent_valid_R"] = float(av[:, 1].mean())
        m["intent_valid_both"] = float(av.all(axis=1).mean())
        m["intent_nan_ratio"] = float(np.isnan(ai).mean())
        ageL = int_age[av[:, 0], 0]
        ageR = int_age[av[:, 1], 1]
        ages = np.concatenate([ageL, ageR]) if (ageL.size or ageR.size) else np.array([])
        m["intent_age_valid_med"] = float(np.median(ages)) if ages.size else None
        m["intent_age_valid_p95"] = float(np.percentile(ages, 95)) if ages.size else None
        dl = np.abs(ai[av[:, 0], :7] - ae[av[:, 0], :7]) if av[:, 0].any() else np.array([])
        dr = np.abs(ai[av[:, 1], 7:] - ae[av[:, 1], 7:]) if av[:, 1].any() else np.array([])
        dd = np.concatenate([dl.ravel(), dr.ravel()]) if (dl.size or dr.size) else np.array([])
        m["intent_minus_fk_med"] = float(np.nanmedian(dd)) if dd.size else None
        m["cmd_age_med"] = float(np.median(cmd_age))
        m["cmd_age_p95"] = float(np.percentile(cmd_age, 95))
        m["cmd_age_max"] = float(np.max(cmd_age))

        # ---- E: information density ---------------------------------------
        step = np.abs(np.diff(q, axis=0))
        m["move_small"] = float(np.count_nonzero(step > MOVE_SMALL) / step.size)
        m["move_large"] = float(np.count_nonzero(step > MOVE_LARGE) / step.size)
        whole = np.all(q[1:] == q[:-1], axis=1)
        m["static_frame_ratio"] = float(whole.mean())
        runs, cur = [], 0
        for s in whole:
            cur = cur + 1 if s else 0
            runs.append(cur)
        m["longest_static"] = int(max(runs) if runs else 0)
        if n > CHUNK_H + 1:
            starts = np.arange(0, n - CHUNK_H - 1, max(1, (n - CHUNK_H - 1) // 40 or 1))
            m["chunk_static_ratio"] = float(np.mean([np.all(q[s + 1:s + 1 + CHUNK_H] == q[s + 1])
                                                     for s in starts]))
        else:
            m["chunk_static_ratio"] = 1.0

        # ---- C: visual -----------------------------------------------------
        rng = np.random.default_rng(0)
        idx = np.unique(np.concatenate([[0, n - 2], rng.integers(0, n - 2, image_samples)]))
        dec_ok = dec_tot = dark = flat = 0
        lap, diffs = [], []
        res = {}
        for c in CAMERAS:
            prev = None
            for i in idx:
                dec_tot += 1
                im = decode(img[c], lens[c], i)
                if im is None:
                    prev = None
                    continue
                dec_ok += 1
                res[c] = f"{im.shape[1]}x{im.shape[0]}"
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                if float(g.mean()) < 6.0:
                    dark += 1
                if float(g.std()) < 3.0:
                    flat += 1
                lap.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
                if prev is not None and prev.shape == g.shape:
                    diffs.append(float(np.abs(g.astype(np.int16) - prev.astype(np.int16)).mean()))
                prev = g
        m["decode_ok"] = dec_ok
        m["decode_total"] = dec_tot
        m["dark_ratio"] = (dark + flat) / max(dec_ok, 1)
        m["blur_median"] = float(np.median(lap)) if lap else 0.0
        m["pixdiff_median"] = float(np.median(diffs)) if diffs else 0.0
        m["resolution"] = json.dumps(res)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--image-samples", type=int, default=12)
    ap.add_argument("--csv", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    root = Path(args.target)
    files = sorted(root.glob("episode_*.hdf5"))
    if not files:
        print(f"no episodes under {root}", file=sys.stderr)
        return 2

    reps = []
    for i, p in enumerate(files, 1):
        try:
            reps.append(analyze(p, args.image_samples))
        except Exception as exc:
            reps.append({"file": p.name, "error": f"{type(exc).__name__}: {exc}"})
        if i % 30 == 0:
            print(f"  ... {i}/{len(files)}", file=sys.stderr)

    ok = [r for r in reps if "error" not in r]

    def agg(k):
        return np.array([r[k] for r in ok if r.get(k) is not None], dtype=float)

    def line(label, val):
        print(f"  {label:<40} {val}")

    print("=" * 78)
    print(f"schema v1.2 裁剪数据质量报告   {root}")
    print(f"episode: {len(reps)}  可分析: {len(ok)}  异常: {len(reps) - len(ok)}")
    print("=" * 78)

    print("\n【schema v1.0 -> v1.2 差异（本报告按 v1.2 语义计算）】")
    print("  新增字段 : actions_eef_intent / actions_eef_intent_valid")
    print("             meta/cmd_age / meta/intent_age / meta/action_sources")
    print("  移除字段 : actions_base")
    print("  actions  : 控制器实际收到的命令（关节 rad，夹爪 m），不再是 qpos 拷贝")
    print("  actions_eef : FK(actions) 的 hand_tcp 位姿，world，四元数顺序 xyzw（旧为 qw 开头）")
    print("  占位命令 : 每集开头存在默认命令，单独统计为 placeholder 前缀")
    print("=" * 78)

    fr, du = agg("frames"), agg("duration")
    print("\n【A 数据集级】")
    line("episode 数", len(ok))
    line("总帧数", f"{int(fr.sum()):,}")
    line("总时长", f"{du.sum()/60:.1f} 分钟 ({du.sum()/3600:.2f} 小时)")
    line("单集帧数 min/中位/max", f"{int(fr.min())} / {int(np.median(fr))} / {int(fr.max())}")
    line("单集时长 min/中位/max", f"{du.min():.1f}s / {np.median(du):.1f}s / {du.max():.1f}s")
    line("帧率(中位)", f"{np.median(fr/np.maximum(du, 1e-9)):.2f} Hz")
    line("短于 chunk(50帧) 的集", int((fr < CHUNK_H).sum()))
    line("schema", ",".join(sorted({r["schema"] for r in ok})))
    print("  唯一任务数 / 语言指令              数据中不存在该字段")
    print("=" * 78)

    print("\n【B 工程层】")
    line("可读性", f"{len(ok)}/{len(reps)}")
    line("流完全对齐", f"{sum(r['aligned'] for r in ok)}/{len(ok)}")
    bad = [r["file"] for r in ok if not r["aligned"]]
    if bad:
        line("  不对齐", f"{len(bad)} 个, 例 {bad[:3]}")
    line("每集检查的按帧流数(含 v1.2 新字段)", int(np.median(agg("n_streams"))))
    ds, dm = agg("dt_median_ms"), agg("dt_mean_ms")
    line("帧间隔 中位/平均 (ms)", f"{np.median(ds):.2f} / {np.median(dm):.2f} -> {1000/np.median(dm):.2f} Hz")
    line("  节拍构成 短(30ms)/长(40ms)", f"{np.median(agg('beat_short')):.1%} / {np.median(agg('beat_long')):.1%}")
    line("帧间隔抖动 std/median", f"中位 {np.median(agg('jitter')):.3f}  最大 {agg('jitter').max():.3f}")
    dr = agg("drops")
    line("时间缺口数 / 有缺口的集", f"{int(dr.sum())} / {int((dr > 0).sum())}")
    line("最大缺口(相对帧间隔)", f"中位 {np.median(agg('max_gap_ratio')):.1f}x  最大 {agg('max_gap_ratio').max():.1f}x")
    line("跨缺口 chunk 数", int(agg("gap_chunks").sum()))
    line("非有限 qpos / actions", f"{int(agg('nonfinite_q').sum())} / {int(agg('nonfinite_actions').sum())}")
    line("时间戳严格递增", f"{sum(r['monotonic'] for r in ok)}/{len(ok)}")
    print("=" * 78)

    print("\n【C 视觉层】")
    line("JPEG 解码成功率", f"{int(agg('decode_ok').sum())}/{int(agg('decode_total').sum())}")
    line("黑屏/空白帧比例", f"中位 {np.median(agg('dark_ratio')):.3%}  最大 {agg('dark_ratio').max():.3%}")
    line("清晰度 Laplacian 方差", f"中位 {np.median(agg('blur_median')):.1f}  最小 {agg('blur_median').min():.1f}")
    line("相邻帧像素差", f"中位 {np.median(agg('pixdiff_median')):.2f}  最小 {agg('pixdiff_median').min():.2f}")
    line("分辨率(各相机)", "  ".join(sorted({r["resolution"] for r in ok})))
    print("=" * 78)

    print("\n【D 状态/动作层 (v1.2 语义)】")
    line("state 维度", str(sorted({r['state_dim'] for r in ok})))
    line("冻结关节(std=0) 的集", int((agg("frozen_joints") > 0).sum()))
    line("活动度不足关节数(q01-q99<0.05)", f"中位 {int(np.median(agg('flat_joints')))} / 16")
    line("q01-q99 跨度 最小/最大", f"{agg('span_min').min():.4f} / {agg('span_max').max():.4f} rad")
    line("单步 >0.35rad 的突变帧比例", f"中位 {np.median(agg('spike_ratio')):.4%}  最大 {agg('spike_ratio').max():.3%}")
    print("  --- actions = 控制器实际收到的命令（非 qpos 拷贝）---")
    line("占位前缀(帧) 中位/最大", f"{int(np.median(agg('placeholder_prefix')))} / {int(agg('placeholder_prefix').max())}"
         f"  (={np.median(agg('placeholder_prefix'))*np.median(dm)/1000:.2f}s)")
    line("占位前缀帧占比", f"中位 {np.median(agg('placeholder_ratio')):.1%}  最大 {agg('placeholder_ratio').max():.1%}")
    line("跟踪误差 |a-q| 中位/P95/最大", f"{np.median(agg('track_err_med')):.4f} / "
         f"{np.median(agg('track_err_p95')):.4f} / {agg('track_err_max').max():.4f} rad")
    lags = [r["lag_best"] for r in ok if r.get("lag_best") is not None]
    line("指令领先状态的最佳滞后", f"{dict(Counter(lags))} 帧  (峰值相关中位 "
         f"{np.median(agg('lag_best_corr')):.3f})")
    line("夹爪命令范围 (m)", f"{agg('gripper_cmd_min').min():.4f} ~ {agg('gripper_cmd_max').max():.4f}")
    line("夹爪开合事件 min/中位/max", f"{int(agg('gripper_events').min())} / "
         f"{int(np.median(agg('gripper_events')))} / {int(agg('gripper_events').max())}")
    line("qvel vs d(qpos)/dt 相关", f"中位 {np.median(agg('qvel_corr')):.3f}  最小 {agg('qvel_corr').min():.3f}")
    line("qvel 幅度斜率", f"中位 {np.median(agg('qvel_slope')):.3f}")
    line("eef 四元数模长 (xyzw) L/R",
         f"{np.median(agg('eef_quat_norm_L')):.5f} / {np.median(agg('eef_quat_norm_R')):.5f}")
    print("  --- v1.2 新增: intent / 延迟 ---")
    line("intent 有效比例 L/R/两侧同时", f"{np.median(agg('intent_valid_L')):.1%} / "
         f"{np.median(agg('intent_valid_R')):.1%} / {np.median(agg('intent_valid_both')):.1%}")
    line("intent NaN 比例", f"中位 {np.median(agg('intent_nan_ratio')):.1%}")
    line("intent_age (有效帧) 中位/P95", f"{np.median(agg('intent_age_valid_med'))*1000:.1f} / "
         f"{np.median(agg('intent_age_valid_p95'))*1000:.1f} ms")
    line("|intent - FK(actions)| 中位", f"{np.median(agg('intent_minus_fk_med'))*1000:.2f} mm")
    line("cmd_age 中位/P95/最大", f"{np.median(agg('cmd_age_med'))*1000:.1f} / "
         f"{np.median(agg('cmd_age_p95'))*1000:.1f} / {agg('cmd_age_max').max()*1000:.1f} ms")
    print("=" * 78)

    print("\n【E 信息密度】")
    line("运动帧占比 (关节>1e-4)", f"中位 {np.median(agg('move_small')):.2%}")
    line("运动帧占比 (关节>0.01)", f"中位 {np.median(agg('move_large')):.2%}  最小 {agg('move_large').min():.2%}")
    line("  低于 10% 的集", int((agg("move_large") < 0.10).sum()))
    line("整帧静止比例(16维全同)", f"中位 {np.median(agg('static_frame_ratio')):.2%}")
    line("最长静止段(帧) 中位/最大", f"{int(np.median(agg('longest_static')))} / {int(agg('longest_static').max())}")
    line("整段静止 chunk(H=50) 比例", f"中位 {np.median(agg('chunk_static_ratio')):.2%}  "
         f"最大 {agg('chunk_static_ratio').max():.2%}")
    print("=" * 78)

    if args.csv:
        keys = sorted({"file", "error"} | {k for r in ok for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in reps:
                w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})
        print(f"\n逐集表 -> {args.csv}")
    if args.json:
        Path(args.json).write_text(json.dumps(reps, indent=2, default=str))
        print(f"完整 JSON -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
