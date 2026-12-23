"""Rendered shards + rollouts -> one memory-mapped latent store, and deterministic training windows."""
from __future__ import annotations
import gzip, io, json, subprocess, tarfile, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch

from .autoencoder import FrameAE, from_int8, to_int8
from .geometry import HEIGHT, WIDTH
from .rollouts import EV_DIM

LAT = (16, HEIGHT // 8, WIDTH // 8)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_mp4(data: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        raw = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-threads", "1", "-i", f.name, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def write_mp4(path, frames: np.ndarray, fps: float = 12.5, crf: int = 16) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-",
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], input=frames.tobytes(), check=True)


def read_rollouts(path) -> List[Dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def read_videos(tar_path) -> Dict[str, bytes]:
    with tarfile.open(tar_path) as t:
        return {m.name[:-4]: t.extractfile(m).read() for m in t.getmembers() if m.name.endswith(".mp4")}


def rendered_shards(data_dir) -> List[str]:
    d = Path(data_dir)
    return sorted(p.stem for p in (d / "video").glob("shard_*.tar") if (d / "rollouts" / (p.stem + ".jsonl.gz")).exists())


def truth_arrays(c: Dict) -> Dict[str, np.ndarray]:
    r, F = c["run"], c["frames"]
    tgt = np.full((F, 3), np.nan, np.float32)
    if c["task"] == "grasp_lift":
        tgt[:] = np.array([o[0][:3] for o in r["o"]])
    tro = np.full((F, 2, 2), np.nan, np.float32)
    for j, ob in enumerate(c["obstacles"]):
        tro[:, ob["slot"]] = np.array([b[j] for b in r["b"]])
    ev = np.asarray(r["ev"], np.float32)
    ev = np.pad(ev, ((0, 0), (0, EV_DIM - ev.shape[1])))            # shards 000-111 were written before the five new events existed
    return {"act": np.asarray(r["act"], np.float32).reshape(F, -1), "ev": ev, "r": np.asarray(r["r"], np.float32),
            "tgt": tgt, "tro": tro}


def build_store(data_dir, out_dir, ae: FrameAE, device, shards: Optional[List[str]] = None, keep_rgb: int = 0, workers: int = 4, amp=None, log=print) -> Dict:
    """Encodes every rendered clip. keep_rgb: number of raw train frames kept for decoder fine-tuning (plus 512 val frames)."""
    out, shards = Path(out_dir), shards or rendered_shards(data_dir)
    if (out / "store.json").exists():
        return json.loads((out / "store.json").read_text())
    if not shards:
        raise RuntimeError(f"no rendered shard in {data_dir}/video")
    out.mkdir(parents=True, exist_ok=True)
    clips, truth, off, clipped, total = [], [], 0, 0, 0
    keep = {"train": ([], []), "val": ([], [])}
    n_index = json.loads((Path(data_dir) / "index.json").read_text())["clips"]
    n_train = sum(c["frames"] for c in n_index if c["split"] == "train" and c["shard"].split(".")[0] in set(shards))
    p_keep = {"train": min(1.0, keep_rgb / max(n_train, 1)), "val": 0.05 if keep_rgb else 0.0, "test": 0.0}
    rng = np.random.default_rng(0)
    with open(out / "latents.i8", "wb") as f, ThreadPoolExecutor(workers) as pool:
        for k, s in enumerate(shards):
            meta, vids = read_rollouts(Path(data_dir) / "rollouts" / f"{s}.jsonl.gz"), read_videos(Path(data_dir) / "video" / f"{s}.tar")
            for c, v in zip(meta, pool.map(lambda c: decode_mp4(vids[c["id"]]), meta)):
                if len(v) != c["frames"]:
                    raise RuntimeError(f"{c['id']}: {len(v)} video frames but {c['frames']} simulator states")
                x = torch.from_numpy(v.copy())
                zs = []
                for i in range(0, len(x), 128):
                    with torch.autocast(torch.device(device).type, dtype=amp, enabled=amp is not None):
                        zs.append(ae.encode(x[i:i + 128].to(device)).float())
                z = torch.cat(zs)
                clipped += int((z.abs() > 127 / 32).sum())
                total += z.numel()
                q = to_int8(z).cpu().numpy()
                f.write(q.tobytes())
                pick = rng.random(len(v)) < p_keep[c["split"]]
                if keep_rgb and c["split"] == "val":
                    pick[rng.integers(len(v))] = True               # at least one frame of every val clip
                if pick.any():
                    keep[c["split"]][0].append(q[pick])
                    keep[c["split"]][1].append(v[pick])
                truth.append(truth_arrays(c))
                clips.append({"id": c["id"], "parent": c["parent"], "split": c["split"], "event": c["event"], "task": c["task"], "policy": c["run"]["policy"],
                              "severity": c["severity"], "success": c["run"]["success"], "reason": c["run"]["reason"], "end_frame": c["run"]["end_frame"],
                              "camera": c["camera"], "goal": c["env"]["goal_distance"], "offset": off, "frames": len(v)})
                off += len(v)
            if (k + 1) % 10 == 0 or k + 1 == len(shards):
                log(f"encoded {k + 1}/{len(shards)} shards, {off} frames")
    np.savez(out / "truth.npz", **{k: np.concatenate([t[k] for t in truth]) for k in truth[0]})
    for sp, (a, b) in keep.items():
        if a:
            np.save(out / f"ft_{sp}_z.npy", np.concatenate(a))
            np.save(out / f"ft_{sp}_rgb.npy", np.concatenate(b))
    info = {"frames": off, "latent": list(LAT), "clipped_fraction": clipped / max(total, 1), "shards": shards, "clips": clips}
    (out / "store.json").write_text(json.dumps(info))   # written last: marks the store as complete
    return info


class Store:
    def __init__(self, root):
        root = Path(root)
        self.info = json.loads((root / "store.json").read_text())
        self.z = np.memmap(root / "latents.i8", np.int8, "r", shape=(self.info["frames"], *LAT))
        with np.load(root / "truth.npz") as t:
            self.t = {k: t[k] for k in t.files}
        self.clips = self.info["clips"]

    def split(self, name: str) -> List[Dict]:
        return [c for c in self.clips if c["split"] == name]

    def latents(self, c: Dict) -> torch.Tensor:
        return from_int8(torch.from_numpy(np.array(self.z[c["offset"]:c["offset"] + c["frames"]])))

    def truth(self, c: Dict, k: str) -> np.ndarray:
        return self.t[k][c["offset"]:c["offset"] + c["frames"]]


class Windows:
    """Batches of [anchor frame 0] + (T-1) consecutive frames. batch(step) depends only on (seed, step), so a resumed run sees the same data.
    A share `focus` of the windows is placed on the moment an event acts, because slips and crossings are short. A share `first` starts right
    after the anchor, because every generated video begins there."""

    def __init__(self, store: Store, split: str, T: int, batch: int, seed: int, focus: float = 0.35, first: float = 0.15):
        self.s, self.T, self.B, self.seed, self.focus, self.first = store, T, batch, seed, focus, first
        self.clips = [c for c in store.split(split) if c["frames"] >= T]
        if not self.clips:
            raise RuntimeError(f"no clip with at least {T} frames in split {split}")
        self.p = np.array([c["frames"] for c in self.clips], float)
        self.p /= self.p.sum()
        self.on = []
        for c in self.clips:
            i = np.flatnonzero(np.abs(store.truth(c, "ev")).max(1) > 0)
            self.on.append(int(i[0]) if len(i) else -1)

    def batch(self, step: int) -> Dict[str, torch.Tensor]:
        rng, T = np.random.default_rng((self.seed, step)), self.T
        ids, start = rng.choice(len(self.clips), self.B, p=self.p), []
        rows = np.empty((self.B, T), np.int64)
        for b, i in enumerate(ids):
            c, hi = self.clips[i], self.clips[i]["frames"] - (T - 1)      # last valid first-frame index
            s = int(rng.integers(1, hi + 1))
            if self.on[i] > 0 and rng.random() < self.focus:
                s = int(np.clip(self.on[i] - rng.integers(1, T - 2), 1, hi))
            if rng.random() < self.first:
                s = 1
            start.append(s)
            rows[b] = c["offset"] + np.r_[0, np.arange(s, s + T - 1)]
        o = np.argsort(rows, None)                                        # sorted reads are kinder to the page cache
        z = np.empty((self.B * T, *LAT), np.int8)
        z[o] = self.s.z[rows.ravel()[o]]
        return {"z": from_int8(torch.from_numpy(z.reshape(self.B, T, *LAT))), "act": torch.from_numpy(self.s.t["act"][rows]),
                "ev": torch.from_numpy(self.s.t["ev"][rows]), "start": torch.tensor(start)}
