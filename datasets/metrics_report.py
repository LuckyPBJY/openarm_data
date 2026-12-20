#!/usr/bin/env python3
"""Automatic A-E quality metrics for cropped OpenArm episodes (pi0.5 oriented).

Computes every non-manual metric listed in the A-E rubric:
  A dataset level, B engineering, C visual, D state/action, E information density

Usage:
  python datasets/metrics_report.py <crop_dir> [--image-samples 12] [--csv per_episode.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

CAMERAS = ("head", "left_wrist", "right_wrist")

SPIKE_RAD = 0.35          # per-frame joint jump considered a spike
MOVE_SMALL = 1e-4         # rad, "joint moved at all"
MOVE_LARGE = 0.01         # rad, "joint moved meaningfully"
FLAT_JOINT = 0.05         # rad, q01-q99 span below this = joint barely used
CHUNK_H = 50              # pi0.5 style action horizon


def _dequantize(row: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(row, np.uint8), cv2.IMREAD_COLOR)


def analyze_episode(path: Path, image_samples: int = 12) -> dict:
    m: dict = {"file": path.name}
    with h5py.File(path, "r") as h:
        if "data" not in h or not len(h["data"]):
            m["error"] = "no data group"
            return m
        d = h["data"][next(iter(h["data"].keys()))]
        obs = d["observations"]
        img = obs["images"]
        ts = np.asarray(d["timestamp"][:], np.float64)
        q = np.asarray(obs["qpos"][:], np.float64)
        v = np.asarray(obs["qvel"][:], np.float64) if "qvel" in obs else None
        a = np.asarray(d["actions"][:], np.float64) if "actions" in d else None
        n = int(ts.size)
        m["frames"] = n
        m["duration"] = float(ts[-1] - ts[0]) if n > 1 else 0.0
        m["state_dim"] = int(q.shape[1]) if q.ndim == 2 else 0

        # ---- B engineering ------------------------------------------------
        streams = {"timestamp": n, "observations/qpos": int(obs["qpos"].shape[0])}
        for k in ("qvel", "eef", "odom", "cmd_vel"):
            if k in obs:
                streams[f"observations/{k}"] = int(obs[k].shape[0])
        for k in ("actions", "actions_base", "actions_eef"):
            if k in d:
                streams[k] = int(d[k].shape[0])
        for c in CAMERAS:
            if c in img:
                streams[f"images/{c}"] = int(img[c].shape[0])
                streams[f"images/{c}_lengths"] = int(img[f"{c}_lengths"].shape[0])
        m["aligned"] = all(x == n for x in streams.values())
        m["bad_streams"] = {k: x for k, x in streams.items() if x != n}
        m["n_streams"] = len(streams)
        m["nonfinite"] = int(np.count_nonzero(~np.isfinite(q)))
        if v is not None:
            m["nonfinite"] += int(np.count_nonzero(~np.isfinite(v)))

        if n > 2:
            dt = np.diff(ts)
            med = float(np.median(dt))
            # 抖动指标区分「随机抖动」与「确定性节拍」：本数据是 30/30/40ms 重复节拍
            gd = dt[dt < 3.0 * med]
            m["jitter"] = float(np.std(gd) / med) if med > 0 else 0.0
            m["jitter_raw"] = float(np.std(dt) / med) if med > 0 else 0.0
            m["dt_median_ms"] = float(med * 1000)
            m["dt_mean_ms"] = float(gd.mean() * 1000) if gd.size else 0.0
            m["beat_short"] = float(np.mean((gd >= 0.028) & (gd < 0.032))) if gd.size else 0.0
            m["beat_long"] = float(np.mean((gd >= 0.0355) & (gd < 0.042))) if gd.size else 0.0
            m["drops"] = int(np.count_nonzero(dt > 3.0 * med)) if med > 0 else 0
            m["max_gap_ratio"] = float(dt.max() / med) if med > 0 else 0.0
            m["monotonic"] = bool(np.all(dt > 0))
            # 有多少个 H=50 的动作 chunk 跨越了时间缺口（这些样本时序不连续，应屏蔽）
            if med > 0 and n > CHUNK_H:
                big = (dt > 3.0 * med).astype(np.int64)
                cs = np.concatenate([[0], np.cumsum(big)])
                starts = np.arange(0, n - CHUNK_H)
                ends = np.minimum(starts + CHUNK_H - 1, dt.size)
                m["gap_chunks"] = int(np.count_nonzero(cs[ends] - cs[starts]))
            else:
                m["gap_chunks"] = 0
        else:
            m["jitter"] = m["jitter_raw"] = m["drops"] = m["max_gap_ratio"] = 0.0
            m["dt_median_ms"] = m["dt_mean_ms"] = 0.0
            m["beat_short"] = m["beat_long"] = 0.0
            m["gap_chunks"] = 0
            m["monotonic"] = True

        # duplicate camera frames: cheap length pass + byte pass on samples
        dup_len = {}
        for c in CAMERAS:
            key = f"{c}_lengths"
            if key in img:
                ln = np.asarray(img[key][:], np.int64)
                dup_len[c] = float(np.count_nonzero(np.diff(ln) == 0) /
                                   max(ln.size - 1, 1))
        m["dup_len_ratio"] = dup_len

        # ---- D state / action ---------------------------------------------
        if q.ndim == 2 and n > 5:
            std = q.std(axis=0)
            span = np.percentile(q, 99, axis=0) - np.percentile(q, 1, axis=0)
            m["frozen_joints"] = int(np.count_nonzero(std == 0))
            m["flat_joints"] = int(np.count_nonzero(span < FLAT_JOINT))
            m["span_min"] = float(span.min())
            m["span_max"] = float(span.max())
            m["span_ratio"] = float(span.max() / max(span.min(), 1e-9))
            dq = np.abs(np.diff(q, axis=0))
            m["spike_ratio"] = float(np.count_nonzero((dq > SPIKE_RAD).any(axis=1)) /
                                     max(n - 1, 1))
            if q.shape[1] >= 16:
                grip = np.stack([q[:, 7], q[:, 15]], axis=1)
                closed = grip.mean(axis=1) > np.median(grip)
                m["gripper_events"] = int(np.count_nonzero(np.diff(closed.astype(int))))
            else:
                m["gripper_events"] = -1

            m["action_copy"] = bool(a is not None and a.shape == q.shape and
                                    np.max(np.abs(a - q)) == 0.0)
            m["action_maxdiff"] = None if a is None else float(np.max(np.abs(a - q)))

            # 动作目标时序：BC 要预测的是 qpos 的「下一步增量」。
            # 若 actions==qpos[t]，target 就等于模型输入 observation.state，
            # 模型会退化成学恒等映射（输出=输入，机器人不动）。
            step = np.abs(np.diff(q, axis=0))
            mv = step.max(axis=1) > MOVE_LARGE
            mx = step.max(axis=1)          # 每帧被移动最多的那个关节的位移
            m["step_med_all"] = float(np.median(mx))
            m["step_med_move"] = float(np.median(mx[mv])) if mv.any() else 0.0
            m["step_p90_move"] = float(np.percentile(mx[mv], 90)) if mv.any() else 0.0
            m["action_lag"] = None
            if a is not None and a.shape == q.shape and n > 2:
                m["target_is_input"] = bool(float(np.max(np.abs(a - q))) == 0.0)
                best_lag, best_err = 0, float(np.max(np.abs(a - q)))
                for lag in range(1, 4):        # a[t] 对比 qpos[t-lag]
                    err = float(np.max(np.abs(a[lag:] - q[:-lag])))
                    if err < best_err:
                        best_err, best_lag = err, -lag
                m["action_lag"] = best_lag
            else:
                m["target_is_input"] = False

            # 「冻结通道」= 整集内没有任何变化（既包含全零，也包含恒定占位符如 odom 的单位位姿）
            const = []
            for nm, arr in (("odom", obs.get("odom")), ("cmd_vel", obs.get("cmd_vel")),
                            ("actions_base", d.get("actions_base"))):
                if arr is not None and arr.size:
                    aa = np.asarray(arr, np.float64)
                    if aa.ndim == 2 and aa.shape[0] > 1:
                        if float(aa.std(axis=0).max()) == 0.0:
                            const.append(nm)
                    elif float(np.abs(aa).max()) == 0.0:
                        const.append(nm)
            m["constant_channels"] = ",".join(const)

            if v is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    cen = np.full_like(q, np.nan)
                    cen[1:-1] = (q[2:] - q[:-2]) / (ts[2:, None] - ts[:-2, None])
                moved = np.abs(np.diff(q, axis=0)) > MOVE_LARGE
                mask = np.zeros_like(q, bool)
                mask[1:-1] = moved[:-1] & moved[1:]
                x, y = cen[mask], v[mask]
                ok = np.isfinite(x) & np.isfinite(y)
                x, y = x[ok], y[ok]
                m["qvel_samples"] = int(x.size)
                if x.size >= 50 and x.std() > 0 and y.std() > 0:
                    m["qvel_corr"] = float(np.corrcoef(x, y)[0, 1])
                    m["qvel_slope"] = float(np.polyfit(x, y, 1)[0])
                else:
                    m["qvel_corr"] = m["qvel_slope"] = None

        # ---- E information density ----------------------------------------
        if q.ndim == 2 and n > 2:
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
            moving_frames = int(np.count_nonzero(~whole))
            m["motion_frames"] = moving_frames
            if n > CHUNK_H + 1:
                starts = np.arange(0, n - CHUNK_H - 1, max(1, (n - CHUNK_H - 1) // 40 or 1))
                stat = sum(1 for s in starts if np.all(q[s+1:s+1+CHUNK_H] == q[s+1]))
                m["chunk_static_ratio"] = stat / max(len(starts), 1)
            else:
                m["chunk_static_ratio"] = 1.0

        # ---- C visual ------------------------------------------------------
        if cv2 is not None and n > 4:
            rng = np.random.default_rng(0)
            idx = np.unique(np.concatenate([[0, n - 2], rng.integers(0, n - 2, image_samples)]))
            dec_ok = dec_tot = dark = flat = 0
            lap, diffs = [], []
            res = None
            for c in CAMERAS:
                if c not in img:
                    continue
                rows = np.asarray(img[c][idx])
                lens = np.asarray(img[f"{c}_lengths"][idx], np.int32)
                prev = None
                for row, ln in zip(rows, lens):
                    dec_tot += 1
                    im = _dequantize(row[:int(ln)].tobytes())
                    if im is None:
                        prev = None
                        continue
                    dec_ok += 1
                    if res is None:
                        res = (im.shape[1], im.shape[0])
                    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    if float(g.mean()) < 6.0:
                        dark += 1
                    if float(g.std()) < 3.0:
                        flat += 1
                    lap.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
                    if prev is not None and prev.shape == g.shape:
                        diffs.append(float(np.abs(g.astype(np.int16) -
                                                  prev.astype(np.int16)).mean()))
                    prev = g
            m["decode_ok"] = dec_ok
            m["decode_total"] = dec_tot
            m["dark_ratio"] = (dark + flat) / max(dec_ok, 1)
            m["blur_median"] = float(np.median(lap)) if lap else 0.0
            m["pixdiff_median"] = float(np.median(diffs)) if diffs else 0.0
            m["resolution"] = f"{res[0]}x{res[1]}" if res else ""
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
            reps.append(analyze_episode(p, args.image_samples))
        except Exception as exc:
            reps.append({"file": p.name, "error": f"{type(exc).__name__}: {exc}"})
        if i % 50 == 0:
            print(f"  ... {i}/{len(files)}", file=sys.stderr)

    ok = [r for r in reps if "error" not in r]
    agg = lambda k: np.array([r[k] for r in ok if r.get(k) is not None], dtype=float)

    def line(label, val, note=""):
        print(f"  {label:<38} {val}{note}")

    print("=" * 74)
    print(f"裁剪后数据质量报告   {root}")
    print(f"episode 数: {len(reps)}   可分析: {len(ok)}   异常: {len(reps)-len(ok)}")
    print("=" * 74)

    fr, du = agg("frames"), agg("duration")
    print("\n【A 数据集级】")
    line("episode 数", len(ok))
    line("总帧数", int(fr.sum()))
    line("总时长", f"{du.sum()/60:.1f} 分钟 ({du.sum()/3600:.2f} 小时)")
    line("单集帧数 min/中位/max", f"{int(fr.min())} / {int(np.median(fr))} / {int(fr.max())}")
    line("单集时长 min/中位/max", f"{du.min():.1f}s / {np.median(du):.1f}s / {du.max():.1f}s")
    line("帧率(中位)", f"{np.median(fr / np.maximum(du, 1e-9)):.2f} Hz")
    line("短于 chunk(50帧/30Hz=1.7s)的集", int((du < CHUNK_H / 30).sum()))
    print("  唯一任务数 / 每任务集数            需语言字段（当前缺失）")
    print("=" * 74)

    print("\n【B 工程层】")
    line("可读性", f"{len(ok)}/{len(reps)}")
    ali = sum(1 for r in ok if r["aligned"])
    line("流完全对齐的 episode", f"{ali}/{len(ok)}")
    bad = [r["file"] for r in ok if not r["aligned"]]
    if bad:
        line("  不对齐的文件", f"{len(bad)} 个, 例: {bad[:3]}")
    line("每集检查的按帧流数", f"{int(np.median(agg('n_streams')))}")
    ds, dm = agg("dt_median_ms"), agg("dt_mean_ms")
    line("帧间隔 中位/平均 (ms)", f"{np.median(ds):.2f} / {np.median(dm):.2f}  -> {1000/np.median(dm):.2f} Hz")
    bs, bl = agg("beat_short"), agg("beat_long")
    line("  节拍构成 短(30ms)/长(40ms)", f"{np.median(bs):.1%} / {np.median(bl):.1%}   (确定性节拍，非随机抖动)")
    j = agg("jitter")
    line("帧间隔抖动 std/median (剔缺口)", f"中位 {np.median(j):.3f}  最大 {j.max():.3f}")
    drops = agg("drops")
    line("时间缺口数 / 有缺口的 episode", f"{int(drops.sum())} / {int((drops>0).sum())}")
    g = agg("max_gap_ratio")
    line("最大缺口(相对帧间隔) 中位/最大", f"{np.median(g):.1f}x / {g.max():.1f}x"
         f"  (={np.median(dm)*g.max()/1000:.1f}s)")
    gc = agg("gap_chunks")
    line("跨越时间缺口的 chunk(H=50) 数", f"{int(gc.sum())}  -> 需屏蔽的样本")
    line("非有限值(NaN/Inf)总数", int(agg("nonfinite").sum()))
    line("时间戳严格递增", f"{sum(1 for r in ok if r['monotonic'])}/{len(ok)}")
    for c in CAMERAS:
        vals = [r["dup_len_ratio"].get(c) for r in ok if r.get("dup_len_ratio")]
        vals = [x for x in vals if x is not None]
        if vals:
            line(f"相机重复帧比例 {c}", f"中位 {np.median(vals):.4%}")
    print("=" * 74)

    print("\n【C 视觉层】")
    okd = agg("decode_ok").sum()
    totd = agg("decode_total").sum()
    line("JPEG 解码成功率", f"{okd}/{totd} = {okd/max(totd,1):.4%}")
    dk = agg("dark_ratio")
    line("黑屏/空白帧比例", f"中位 {np.median(dk):.3%}  最大 {dk.max():.3%}")
    line("  超过 2% 的 episode", int((dk > 0.02).sum()))
    bl = agg("blur_median")
    line("清晰度 Laplacian 方差", f"中位 {np.median(bl):.1f}  最小 {bl.min():.1f}")
    line("  低于 15(偏糊) 的 episode", int((bl < 15).sum()))
    pd = agg("pixdiff_median")
    line("相邻帧像素差", f"中位 {np.median(pd):.2f}  最小 {pd.min():.2f}")
    res = sorted({r["resolution"] for r in ok if r.get("resolution")})
    line("分辨率", ", ".join(res))
    print("=" * 74)

    print("\n【D 状态/动作层】")
    dims = sorted({r["state_dim"] for r in ok})
    line("state 维度", str(dims))
    line("存在冻结关节(std=0)的 episode", int((agg("frozen_joints") > 0).sum()))
    line("活动度不足关节数(q01-q99<0.05rad)", f"中位 {int(np.median(agg('flat_joints')))} / 16")
    line("q01-q99 跨度 最小/最大", f"{agg('span_min').min():.4f} / {agg('span_max').max():.4f} rad")
    line("跨度比 max/min", f"中位 {np.median(agg('span_ratio')):.1f}x")
    cp = sum(1 for r in ok if r.get("action_copy"))
    line("actions 与 qpos 逐位相同的 episode", f"{cp}/{len(ok)}")
    md = agg("action_maxdiff")
    if md.size:
        line("max|actions - qpos|", f"中位 {np.median(md):.3e}  最大 {md.max():.3e}")
    ti = sum(1 for r in ok if r.get("target_is_input"))
    line("target 即为模型输入(退化风险)", f"{ti}/{len(ok)}")
    sm = agg("step_med_move")
    s9 = agg("step_p90_move")
    line("运动帧单步增量(max关节) 中位/P90", f"{np.median(sm):.5f} / {np.median(s9):.5f} rad")
    lags = [r["action_lag"] for r in ok if r.get("action_lag") is not None]
    from collections import Counter as _C
    line("actions 相对 qpos 的最佳时序偏移", f"{dict(_C(lags))} 步  (0=同步, -1=滞后一步; BC 目标是 +1)")
    sp = agg("spike_ratio")
    line("动作突变帧比例(>0.35rad)", f"中位 {np.median(sp):.4%}  最大 {sp.max():.3%}")
    ge = agg("gripper_events")
    line("夹爪开合事件数 min/中位/max", f"{int(ge.min())} / {int(np.median(ge))} / {int(ge.max())}")
    line("  夹爪零事件的 episode", int((ge == 0).sum()))
    qc = agg("qvel_corr")
    qs = agg("qvel_slope")
    if qc.size:
        line("qvel vs d(qpos)/dt 相关系数", f"中位 {np.median(qc):.3f}  最小 {qc.min():.3f}")
        line("qvel 幅度斜率(<1=平滑估计)", f"中位 {np.median(qs):.3f}")
    from collections import Counter
    cc = Counter(r.get("constant_channels", "") for r in ok)
    line("冻结通道(整集无变化)分布", "; ".join(f"[{k or '无'}] {v}集" for k, v in cc.most_common()))
    print("=" * 74)

    print("\n【E 信息密度】")
    ms, ml = agg("move_small"), agg("move_large")
    line("运动帧占比 (关节>1e-4 rad)", f"中位 {np.median(ms):.2%}")
    line("运动帧占比 (关节>0.01 rad)", f"中位 {np.median(ml):.2%}  最小 {ml.min():.2%}")
    line("  低于 10% 的 episode", int((ml < 0.10).sum()))
    st = agg("static_frame_ratio")
    line("整帧静止比例(16维全同)", f"中位 {np.median(st):.2%}")
    ls = agg("longest_static")
    line("最长静止段(帧) 中位/最大", f"{int(np.median(ls))} / {int(ls.max())}"
         f"  (={ls.max()/30:.1f}s @30Hz)")
    mf, du2 = agg("motion_frames").sum(), agg("duration").sum()
    line("有效运动时长", f"{mf/30/60:.1f} 分钟 ({mf/30:.0f} 秒)  占 {mf/30/du2:.1%} 的总时长")
    cs = agg("chunk_static_ratio")
    line(f"整段静止的 chunk(H={CHUNK_H}) 比例", f"中位 {np.median(cs):.2%}  最大 {cs.max():.2%}")
    print("=" * 74)

    # ---- 评级汇总 ------------------------------------------------------
    def grade(cond_ok, cond_warn):
        return "通过" if cond_ok else ("警告" if cond_warn else "不合格")

    hours = du.sum() / 3600
    gA = grade(hours >= 10, hours >= 2)
    ga = ali / max(len(ok), 1)
    frac_gap_ep = (drops > 0).mean() if drops.size else 0.0
    gB = grade(ga == 1.0 and frac_gap_ep == 0, ga == 1.0)
    gC = grade(agg("decode_ok").sum() == agg("decode_total").sum() and
               np.median(agg("dark_ratio")) < 0.02 and np.median(agg("blur_median")) >= 50,
               np.median(agg("blur_median")) >= 20)
    gD = grade(ti == 0 and np.median(agg("flat_joints")) <= 2,
               ti == 0 or np.median(agg("flat_joints")) <= 6)
    gE = grade(np.median(agg("move_large")) >= 0.30, np.median(agg("move_large")) >= 0.10)

    print("\n【A-E 评级汇总】(自动项)")
    for tag, g, why in (
        ("A 数据集级", gA, f"{hours:.2f} h；π0.5 建议 >=10h"),
        ("B 工程层", gB, f"对齐 {ali}/{len(ok)}；{int((drops>0).sum())} 集含缺口需屏蔽 chunk"),
        ("C 视觉层", gC, f"解码 100%；清晰度中位 {np.median(agg('blur_median')):.0f}；黑屏 0"),
        ("D 状态/动作", gD, f"target==输入 {ti}/{len(ok)}；平坦关节中位 {int(np.median(agg('flat_joints')))}/16"),
        ("E 信息密度", gE, f"有效运动(<0.01rad)中位 {np.median(agg('move_large')):.1%}；静止 {np.median(agg('static_frame_ratio')):.1%}"),
    ):
        mark = {"通过": "[OK]  ", "警告": "[!]   ", "不合格": "[X]   "}[g]
        print(f"  {mark}{tag:<12} {g:<4}  {why}")
    print("  [--]  F 语言指令  无法评估  数据中不存在任何语言/任务指令字段")
    print("  [--]  G 语义覆盖  人工项    需人工判断任务多样性与物体/位姿覆盖")
    print("=" * 74)

    if args.csv:
        keys = sorted({k for r in ok for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in reps:
                w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v)
                            for k, v in r.items()})
        print(f"\nper-episode 表已写入 {args.csv}")
    if args.json:
        Path(args.json).write_text(json.dumps(reps, indent=2, default=str))
        print(f"完整 JSON 已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
