#!/usr/bin/env python3
"""Web viewer / annotator for RBM OpenArm HDF5 episodes.

Serves the browsing UI plus a small JSON API. Frames are streamed straight out
of the HDF5 file as their original JPEG bytes, so nothing is re-encoded.

  conda activate g1dwaq
  python datasets/viewer/server.py --data /path/to/datasets \
      --selection selection.json --port 8765

Then open http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import h5py
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

CAMERAS = ("head", "left_wrist", "right_wrist")
EPISODE_PATTERNS = ("episode_*.hdf5", "ep_*.h5", "*.hdf5")
HERE = Path(__file__).resolve().parent


def episode_files(root: Path) -> list[Path]:
    """All episode files in `root`, deduplicated and name-sorted."""
    found: dict[str, Path] = {}
    for pat in EPISODE_PATTERNS:
        for p in root.glob(pat):
            if p.is_file():
                found[p.name] = p
    return [found[k] for k in sorted(found)]


def parse_source_labels(raw) -> dict:
    """'0=model,1=pico,2=hold' -> {0: 'model', 1: 'pico', 2: 'hold'}"""
    if raw is None:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    out = {}
    for part in str(raw).split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[int(k.strip())] = v.strip()
            except ValueError:
                continue
    return out


def layout(h: h5py.File) -> dict:
    """Describe where the per-frame streams live.

    Two schemas are supported:

    * rbm      -- data/<demo>/timestamp + observations/qpos + observations/images/<cam>
                  with separate "<cam>_lengths" arrays (RBM OpenArm collector).
    * simple   -- t_mono_ns (ns) + obs/joints/qpos + obs/images/<cam>, where each
                  image row is a raw JPEG byte array (single-arm collector).
    """
    if "data" in h:
        demo = next(iter(h["data"].values()))
        imgs = demo["observations/images"]
        return {
            "kind": "rbm",
            "demo": demo,
            "n": int(demo["timestamp"].shape[0]),
            "ts": np.asarray(demo["timestamp"][:], np.float64).ravel(),
            "qpos": demo["observations/qpos"],
            "images": imgs,
            "cams": [k for k in imgs if not k.endswith("_lengths")],
            "joint_names": ("meta/joint_names" in h),
            "source": None,
        }
    if "obs" in h and "t_mono_ns" in h:
        n = int(h["t_mono_ns"].shape[0])
        src = h["action/source"] if ("action" in h and "source" in h["action"]) else None
        return {
            "kind": "simple",
            "demo": h,
            "n": n,
            "ts": np.asarray(h["t_mono_ns"][:], np.float64) / 1e9,
            "qpos": h["obs/joints/qpos"],
            "images": h["obs/images"],
            "cams": list(h["obs/images"].keys()),
            "joint_names": False,
            "source": src,
        }
    raise KeyError("unknown episode layout (no data/ and no obs/ group)")


class EpisodeStore:
    """Thread-safe, LRU-cached access to the episode files."""

    def __init__(self, root: Path, cache_size: int = 3):
        self.root = root
        self.cache_size = cache_size
        self._files: OrderedDict[str, h5py.File] = OrderedDict()
        self._thumbs: OrderedDict[tuple, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def _open(self, name: str) -> h5py.File:
        h = self._files.get(name)
        if h is not None:
            self._files.move_to_end(name)
            return h
        path = self.root / name
        if not path.is_file() or path.suffix not in (".hdf5", ".h5"):
            raise KeyError(f"unknown episode: {name}")
        h = h5py.File(path, "r")
        self._files[name] = h
        while len(self._files) > self.cache_size:
            _n, old = self._files.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return h

    def list_episodes(self) -> list:
        out = []
        for p in episode_files(self.root):
            try:
                with h5py.File(p, "r") as h:
                    L = layout(h)
                    n = L["n"]
                    t0, t1 = float(L["ts"][0]), float(L["ts"][-1])
                    cams = list(L["cams"])
                    success = int(h["success"][()]) if "success" in h else None
                    task = h.attrs.get("task_text")
                    task = task.decode("utf-8", "replace") if isinstance(task, bytes) else (
                        str(task) if task is not None else None)
                    src_mix = None
                    if "action" in h and "source" in h["action"]:
                        _s = np.asarray(h["action/source"][:], dtype=np.int32)
                        if _s.size and n:
                            vals, cnts = np.unique(_s, return_counts=True)
                            src_mix = {str(int(v)): round(c / _s.size, 3)
                                       for v, c in zip(vals, cnts)}
            except Exception as exc:
                out.append({"name": p.name, "error": str(exc)})
                continue
            item = {
                "name": p.name,
                "frames": n,
                "duration": t1 - t0,
                "hz": (n - 1) / (t1 - t0) if t1 > t0 else 0.0,
                "size": p.stat().st_size,
                "cameras": cams,
                "success": success,
                "task_text": task,
                "source_mix": src_mix,
            }
            out.append(item)
        return out

    def meta(self, name: str) -> dict:
        with self._lock:
            h = self._open(name)
            L = layout(h)
            n = L["n"]
            ts = np.asarray(L["ts"], dtype=np.float64)
            joint_names = []
            if L["joint_names"]:
                joint_names = [
                    v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
                    for v in h["meta/joint_names"][:]
                ]
            step = max(1, n // 600)
            idx = np.arange(0, n, step)
            try:
                qpos = np.asarray(L["qpos"][idx], dtype=np.float64)
            except Exception:
                qpos = np.zeros((0, 0))

            # per-frame motion amplitude (arm joints only, gripper excluded)
            motion = []
            try:
                q_all = np.asarray(L["qpos"][:], dtype=np.float64)
                if q_all.ndim == 2 and q_all.shape[0] > 1:
                    n_j = q_all.shape[1] - 1 if q_all.shape[1] > 6 else q_all.shape[1]
                    dq = np.abs(np.diff(q_all[:, :n_j], axis=0)).max(axis=1)
                    motion = [0.0] + [round(float(v), 6) for v in dq]
            except Exception:
                motion = []
            # ---- action source labels (recap_1 files carry a per-frame label) ----
            src_segments: list = []
            src_labels: dict = {}
            src_ds = L.get("source")
            if src_ds is not None:
                labels = parse_source_labels(src_ds.attrs.get("values"))
                src_labels = {str(k): v for k, v in sorted(labels.items())}
                s = np.asarray(src_ds[:], dtype=np.int32)
                if s.size:
                    cuts = np.flatnonzero(np.diff(s)) + 1
                    starts = np.concatenate([[0], cuts])
                    ends = np.concatenate([cuts, [s.size]])
                    src_segments = [[int(a), int(b), int(s[a])]
                                    for a, b in zip(starts, ends)]

            meta_attrs = {}
            if "success" in h:
                try:
                    meta_attrs["success"] = int(h["success"][()])
                except Exception:
                    pass
            for k in ("task_text", "aborted", "termination_reason", "duration_s"):
                if k in h.attrs:
                    v = h.attrs[k]
                    meta_attrs[k] = bool(v) if isinstance(v, (np.bool_, bool)) else (
                        int(v) if isinstance(v, (np.integer,)) else
                        float(v) if isinstance(v, (np.floating,)) else str(v))

            return {
                "name": name,
                "frames": n,
                "duration": float(ts[-1] - ts[0]) if n > 1 else 0.0,
                "timestamps": np.round(ts[idx] - ts[0], 4).tolist(),
                "timestamps_all": np.round(ts - ts[0], 4).tolist(),
                "sample_step": int(step),
                "qpos": np.round(qpos, 4).tolist(),
                "joint_names": joint_names,
                "cameras": list(L["cams"]),
                "schema": L["kind"],
                "source_segments": src_segments,
                "source_labels": src_labels,
                "attrs": meta_attrs,
                "motion": motion,
            }

    def frame(self, name: str, cam: str, i: int) -> bytes:
        with self._lock:
            h = self._open(name)
            L = layout(h)
            if cam not in L["cams"]:
                raise KeyError(f"no camera {cam}")
            imgs = L["images"]
            n = int(imgs[cam].shape[0])
            i = max(0, min(i, n - 1))
            if L["kind"] == "rbm":
                row = np.asarray(imgs[cam][i])
                ln = int(np.asarray(imgs[f"{cam}_lengths"][i]))
                return row[:ln].tobytes()
            return np.asarray(imgs[cam][i], np.uint8).tobytes()

    def thumb(self, name: str, cam: str, i: int, w: int) -> bytes:
        key = (name, cam, i, w)
        hit = self._thumbs.get(key)
        if hit is not None:
            self._thumbs.move_to_end(key)
            return hit
        raw = self.frame(name, cam, i)
        if cv2 is None:
            return raw
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return raw
        scale = w / max(img.shape[1], 1)
        small = cv2.resize(img, (w, max(1, int(img.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        out = buf.tobytes() if ok else raw
        self._thumbs[key] = out
        while len(self._thumbs) > 4000:
            self._thumbs.popitem(last=False)
        return out

    # ---- deleting -----------------------------------------------------
    @property
    def trash_dir(self) -> Path:
        return self.root / ".trash"

    def delete(self, name: str) -> dict:
        """Move an episode to <root>/.trash so it is out of the dataset but
        still recoverable."""
        if "/" in name or "\\" in name or not name.endswith((".hdf5", ".h5")):
            raise KeyError(f"bad file name: {name}")
        src = self.root / name
        if not src.is_file():
            raise KeyError(f"unknown episode: {name}")
        with self._lock:
            handle = self._files.pop(name, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        dst = self.trash_dir / name
        if dst.exists():
            dst = self.trash_dir / f"{Path(name).stem}.{int(time.time())}{Path(name).suffix}"
        shutil.move(str(src), str(dst))
        return {"file": name, "trash": str(dst), "bytes": dst.stat().st_size}

    def trash_info(self) -> dict:
        d = self.trash_dir
        if not d.is_dir():
            return {"count": 0, "bytes": 0, "path": str(d)}
        files = [f for f in d.iterdir() if f.suffix in (".hdf5", ".h5")]
        return {"count": len(files), "bytes": sum(f.stat().st_size for f in files),
                "path": str(d)}


class Selection:
    def __init__(self, path: Path, keep_backups: int = 80):
        self.path = path
        self.backup_dir = path.parent / "backups"
        self.keep_backups = keep_backups
        self._lock = threading.Lock()
        self._last_blob = None
        self.data: dict = {}
        if path.is_file():
            try:
                self.data = json.loads(path.read_text())
            except Exception:
                self.data = {}

    def _blob(self) -> str:
        return json.dumps(dict(sorted(self.data.items())), indent=2)

    def _write(self) -> None:
        blob = self._blob()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(blob)
        if blob == self._last_blob:
            return
        self._last_blob = blob
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            tag = hashlib.md5(blob.encode()).hexdigest()[:8]
            name = f"selection.{time.strftime('%Y%m%d-%H%M%S')}.{tag}.json"
            (self.backup_dir / name).write_text(blob)
            (self.backup_dir / "selection.latest.json").write_text(blob)
            olds = sorted(p for p in self.backup_dir.glob("selection.2*.json"))
            for old in olds[:-self.keep_backups]:
                old.unlink()
        except Exception:
            pass

    def get(self) -> dict:
        with self._lock:
            return dict(self.data)

    def update(self, payload: dict) -> dict:
        with self._lock:
            for name, spec in payload.items():
                if spec is None:
                    self.data.pop(name, None)
                else:
                    self.data[name] = {"start": int(spec["start"]),
                                       "end": int(spec["end"])}
            self._write()
            return dict(self.data)

    def remove(self, name: str) -> dict:
        with self._lock:
            if self.data.pop(name, None) is not None:
                self._write()
            return dict(self.data)


STORE: EpisodeStore
SELECTION: Selection


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, cache: str = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (HERE / "index.html").read_bytes(),
                                  "text/html; charset=utf-8", "no-store")
            if u.path == "/api/episodes":
                return self._json({"episodes": STORE.list_episodes(),
                                   "selection": SELECTION.get(),
                                   "trash": STORE.trash_info(),
                                   "data_root": str(STORE.root)})
            if u.path == "/api/meta":
                return self._json(STORE.meta(q["file"]))
            if u.path == "/api/frame":
                body = STORE.frame(q["file"], q.get("cam", "head"), int(q.get("i", 0)))
                return self._send(200, body, "image/jpeg", "public, max-age=600")
            if u.path == "/api/thumb":
                body = STORE.thumb(q["file"], q.get("cam", "head"),
                                   int(q.get("i", 0)), int(q.get("w", 160)))
                return self._send(200, body, "image/jpeg", "public, max-age=3600")
            return self._json({"error": "not found"}, 404)
        except KeyError as exc:
            return self._json({"error": str(exc)}, 404)
        except Exception as exc:
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/selection":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            return self._json({"selection": SELECTION.update(payload)})
        except Exception as exc:
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_DELETE(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path != "/api/episode":
            return self._json({"error": "not found"}, 404)
        try:
            res = STORE.delete(q["file"])
            res["selection"] = SELECTION.remove(q["file"])
            res["trash_info"] = STORE.trash_info()
            return self._json(res)
        except KeyError as exc:
            return self._json({"error": str(exc)}, 404)
        except Exception as exc:
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> int:
    ap = argparse.ArgumentParser(description="HDF5 episode viewer")
    ap.add_argument("--data", required=True, help="directory of episode_*.hdf5")
    ap.add_argument("--selection", default="selection.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    global STORE, SELECTION
    STORE = EpisodeStore(Path(args.data).expanduser())
    SELECTION = Selection(Path(args.selection).expanduser())
    eps = STORE.list_episodes()
    print(f"episodes: {len(eps)} under {STORE.root}")
    print(f"selection: {SELECTION.path}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"open http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
