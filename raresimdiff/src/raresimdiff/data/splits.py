"""Parent-level split assignment (prevents trajectory / parent leakage across splits)."""
from __future__ import annotations
import hashlib

SPLITS = ("train", "val", "test", "ood_test")


def parent_hash_fraction(parent_id: str) -> float:
    h = hashlib.sha256(("split|" + parent_id).encode()).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64)


def assign_split(parent_id: str, ood: bool, fractions: dict) -> str:
    if ood:
        return "ood_test"
    u = parent_hash_fraction(parent_id)
    tr, va = fractions["train"], fractions["val"]
    if u < tr:
        return "train"
    if u < tr + va:
        return "val"
    return "test"
