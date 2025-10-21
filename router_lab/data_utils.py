# data_utils.py
import numpy as np
from typing import Dict, Tuple, List

REQUIRED = {"embed", "weak_correct", "strong_correct", "latency_weak_ms", "latency_strong_ms", "split"}

def _load_one(npz_path: str) -> Dict[str, np.ndarray]:
    dat = np.load(npz_path, allow_pickle=True)
    missing = REQUIRED - set(dat.files)
    if missing:
        raise ValueError(f"{npz_path} missing keys: {missing}")
    return {k: dat[k] for k in REQUIRED}

def load_and_concat(npz_paths: List[str]) -> Dict[str, np.ndarray]:
    """将多个 npz 按样本维度拼接（行拼接）"""
    bags = [_load_one(p) for p in npz_paths]
    out = {}
    for k in REQUIRED:
        out[k] = np.concatenate([b[k] for b in bags], axis=0)
    return out

def get_split(dat: Dict[str, np.ndarray], split_name: str):
    """split_name 支持 'train' / 'valid' / 'val' / 'test'"""
    split = dat["split"].astype(str)
    split_name = "vali" if split_name in ["val","valid"] else split_name
    split_name = "trai" if split_name in ["train","trai"] else split_name
    want=split_name
    if want not in {"trai", "vali", "test"}:
        raise ValueError(f"Unknown split: {split_name}")
    mask = (split == want)
    X = dat["embed"][mask]
    Y = np.stack([dat["weak_correct"][mask], dat["strong_correct"][mask]], axis=1).astype(np.float32)  # (N,2)
    L = np.stack([dat["latency_weak_ms"][mask], dat["latency_strong_ms"][mask]], axis=1).astype(np.float32)  # (N,2)
    return X, Y, L
