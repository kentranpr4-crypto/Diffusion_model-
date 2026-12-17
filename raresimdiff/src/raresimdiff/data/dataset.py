"""Loading frozen scenario tensors and exposing model-space tensors + condition dicts."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from ..scenarios.codec import Normalizer
from ..utils.io import read_json


@dataclass
class SplitData:
    split: str
    phys: np.ndarray
    slot_mask: np.ndarray
    asset_ids: np.ndarray
    task: np.ndarray
    event: np.ndarray
    robot: np.ndarray
    severity: np.ndarray
    env: np.ndarray
    success: np.ndarray
    term: np.ndarray
    labels: np.ndarray
    scenario_ids: np.ndarray
    parent_ids: np.ndarray

    def __len__(self):
        return len(self.phys)

    def cond_numpy(self) -> Dict[str, np.ndarray]:
        return {"task": self.task.astype(np.int64), "event": self.event.astype(np.int64),
                "robot": self.robot.astype(np.int64), "severity": self.severity.astype(np.float32),
                "env": self.env.astype(np.float32), "asset_ids": self.asset_ids.astype(np.int64),
                "slot_mask": self.slot_mask.astype(np.float32)}


def load_split(data_dir: str | Path, split: str) -> SplitData:
    z = np.load(Path(data_dir) / f"tensors_{split}.npz", allow_pickle=False)
    return SplitData(split=split, **{k: z[k] for k in ("phys", "slot_mask", "asset_ids", "task", "event", "robot", "severity",
                                                       "env", "success", "term", "labels", "scenario_ids", "parent_ids")})


def load_normalizer(data_dir: str | Path) -> Normalizer:
    return Normalizer.from_json(read_json(Path(data_dir) / "preprocessing_stats.json"))


class InMemoryDataset:
    """Whole split as device tensors (the dataset is small: tens of MB)."""

    def __init__(self, data: SplitData, normalizer: Normalizer, device: torch.device, max_samples: int | None = None):
        n = len(data) if max_samples is None else min(len(data), max_samples)
        self.n = n
        self.x = torch.from_numpy(normalizer.normalize(data.phys[:n].astype(np.float64))).to(device)
        c = data.cond_numpy()
        self.cond = {k: torch.from_numpy(v[:n]).to(device) for k, v in c.items()}

    def __len__(self):
        return self.n

    def batch(self, idx: torch.Tensor):
        return self.x[idx], {k: v[idx] for k, v in self.cond.items()}
