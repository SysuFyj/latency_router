#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
方法 2.1（长度做效用 + 同步阈值扫描 + 随机路由 + Ideal Baseline）：
- 主路线：用 sf_words_regressor.pt 预测 weak/strong 输出长度（词数或任意长度）
- 用“长度”做路由效用（Acc↑、Length↓），在验证集上用“理想点最近”（Acc↑、Length↓）选 cost_per_unit
- 阈值扫描（新规则）：若 p_strong - p_weak < τ ⇒ 走弱，否则走强
- 随机路由：以概率 P 路由到弱、否则强（逐请求采样，可复现）
- Ideal基线（新增）：“弱模型能答对就给弱，否则给强”——作为单点叠加到所有图上，并写入 CSV。
- 输出：
    A) 效用法(长度) 在 valid/test 上的 acc、长度统计、延迟统计
    B) 阈值法 的 F1_len（Acc_n 与 Len^up_n）最佳点；以及该点对应的延迟/长度
    C) 阈值扫描的两张图（Acc&Mean Length vs threshold、Acc&Mean Latency vs threshold）
    D) 以 routed_to_weak 为 X 轴，把 阈值/成本/随机 三条曲线画在同一张图（7 张：acc、len_mean、len_p95、len_p99、lat_mean、lat_p95、lat_p99）
    E) 7 张图：以 Length/Latency 各统计为 X、Accuracy 为 Y，叠加 cost/threshold/random 三条线
    F) 在所有图上叠加 Ideal 单点（若可能），并输出 ideal_point_<split>.csv
"""

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Sequence, Any, Callable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_utils import load_and_concat, get_split
from metrics import accuracy_from_choice, latency_stats, route_by_rule
from latency_predictor import load_latency_predictor, predict_latencies_ms

import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
torch.set_grad_enabled(False)

# ==================== Plotting ====================
def dual_x_cost_metric(x, acc, metric, xlabel, y2label, title, out_path,
                       invert_y2=True,
                       extra_points: Optional[List[Tuple[float, float, float, str]]] = None):
    """
    extra_points: list of (x_point, acc_point, metric_point, label)
    """
    x = np.asarray(x); acc = np.asarray(acc); metric = np.asarray(metric)
    order = np.argsort(x)
    x, acc, metric = x[order], acc[order], metric[order]
    fig, ax1 = plt.subplots()
    l1, = ax1.plot(x, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel(xlabel); ax1.set_ylabel("Accuracy")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2 = ax1.twinx()
    l2, = ax2.plot(x, metric, linestyle="--", marker="s", linewidth=1.8, label=y2label)
    ax2.set_ylabel(y2label)
    if invert_y2:
        ax2.invert_yaxis()
    # [IDEAL] scatter extra points
    if extra_points:
        for xp, ap, mp, lab in extra_points:
            if np.isfinite(xp) and np.isfinite(ap):
                ax1.scatter([xp], [ap], marker="*", s=120, label=f"{lab} (Acc)")
            if np.isfinite(xp) and np.isfinite(mp):
                ax2.scatter([xp], [mp], marker="X", s=80, label=f"{lab} ({y2label})")
    # 合并图例
    h1, lbl1 = ax1.get_legend_handles_labels()
    h2, lbl2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, lbl1+lbl2, loc="best")
    plt.title(title); fig.tight_layout(); plt.savefig(out_path, dpi=200); plt.close(fig)

def dual_x_threshold_metric(thr, acc, metric, xlabel, y2label, title, out_path,
                            invert_y2=True,
                            extra_points: Optional[List[Tuple[float, float, float, str]]] = None):
    dual_x_cost_metric(thr, acc, metric, xlabel, y2label, title, out_path,
                       invert_y2=invert_y2, extra_points=extra_points)

def overlay_vs_routed_ratio(df_cost: pd.DataFrame, df_thr: pd.DataFrame, df_rand: pd.DataFrame,
                            split_name: str, out_dir: Path,
                            ideal_point: Optional[Dict[str, float]] = None):
    metrics = [
        ("acc_router", "Accuracy"),
        ("len_mean", "Mean Length"),
        ("len_p95", "Length p95"),
        ("len_p99", "Length p99"),
        ("lat_mean", "Mean Latency (ms)"),
        ("lat_p95", "Latency p95 (ms)"),
        ("lat_p99", "Latency p99 (ms)"),
    ]
    label_map = {"utility_len":"cost (utility-len)","threshold_new":"threshold","random":"random"}
    dfs=[]
    if df_cost is not None and len(df_cost): a=df_cost.copy(); a["source"]="utility_len"; dfs.append(a)
    if df_thr  is not None and len(df_thr):  b=df_thr.copy();  b["source"]="threshold_new"; dfs.append(b)
    if df_rand is not None and len(df_rand): c=df_rand.copy(); c["source"]="random"; dfs.append(c)
    if not dfs: return
    base = pd.concat(dfs, ignore_index=True)
    for col, ylabel in metrics:
        if col not in base.columns: continue
        fig, ax = plt.subplots()
        for src, g in base.groupby("source"):
            g = g.sort_values("routed_to_weak_ratio")
            ax.plot(g["routed_to_weak_ratio"].to_numpy(), g[col].to_numpy(), marker="o", linewidth=1.6,
                    label=label_map.get(src, src))
        # [IDEAL] 单点
        if ideal_point and np.isfinite(ideal_point.get("routed_to_weak_ratio", np.nan)) and np.isfinite(ideal_point.get(col, np.nan)):
            ax.scatter([ideal_point["routed_to_weak_ratio"]], [ideal_point[col]],
                       marker="*", s=140, label="ideal (weak-if-correct)")
        ax.set_xlabel("Routed-to-Weak Ratio"); ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4); ax.legend(loc="best")
        ax.set_title(f"[{split_name}] {ylabel} vs routed_to_weak (cost/threshold/random + ideal)")
        fig.tight_layout(); out_path = out_dir / f"overlay_vs_ratio_{col}_{split_name}.png"
        fig.savefig(out_path, dpi=200); plt.close(fig)

def overlay_acc_vs_metric(df_cost: pd.DataFrame, df_thr: pd.DataFrame, df_rand: pd.DataFrame,
                          split_name: str, out_dir: Path,
                          ideal_point: Optional[Dict[str, float]] = None):
    metric_cols = [
        ("len_mean", "Mean Length", "len_mean"),
        ("len_p95",  "Length p95",  "len_p95"),
        ("len_p99",  "Length p99",  "len_p99"),
        ("lat_mean", "Mean Latency (ms)", "lat_mean"),
        ("lat_p95",  "Latency p95 (ms)",  "lat_p95"),
        ("lat_p99",  "Latency p99 (ms)",  "lat_p99"),
    ]
    label_map = {"utility_len":"cost (utility-len)","threshold_new":"threshold","random":"random"}
    dfs=[]
    if df_cost is not None and len(df_cost): a=df_cost.copy(); a["source"]="utility_len"; dfs.append(a)
    if df_thr  is not None and len(df_thr):  b=df_thr.copy();  b["source"]="threshold_new"; dfs.append(b)
    if df_rand is not None and len(df_rand): c=df_rand.copy(); c["source"]="random"; dfs.append(c)
    if not dfs: return
    base = pd.concat(dfs, ignore_index=True)
    for col, xlabel, suffix in metric_cols:
        if col not in base.columns: continue
        fig, ax = plt.subplots()
        for src, g in base.groupby("source"):
            g = g[np.isfinite(g[col])].sort_values(col)
            if not len(g): continue
            ax.plot(g[col].to_numpy(), g["acc_router"].to_numpy(), marker="o", linewidth=1.6,
                    label=label_map.get(src, src))
        # [IDEAL] 单点
        if ideal_point and np.isfinite(ideal_point.get(col, np.nan)) and np.isfinite(ideal_point.get("acc_router", np.nan)):
            ax.scatter([ideal_point[col]], [ideal_point["acc_router"]],
                       marker="*", s=140, label="ideal (weak-if-correct)")
        ax.set_xlabel(xlabel); ax.set_ylabel("Accuracy")
        ax.grid(True, linestyle="--", alpha=0.4); ax.legend(loc="best")
        ax.set_title(f"[{split_name}] Accuracy vs {xlabel} (cost/threshold/random + ideal)")
        fig.tight_layout(); out_path = out_dir / f"overlay_acc_vs_{suffix}_{split_name}.png"
        fig.savefig(out_path, dpi=200); plt.close(fig)

# ==================== Normalize & F1(len) ====================
def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float); rng = x.max() - x.min()
    return (x - x.min()) / (rng + 1e-12)

def f1_len(acc: np.ndarray, len_mean: np.ndarray, beta: float = 1.0) -> np.ndarray:
    acc_n = _normalize_01(acc)
    len_up = _normalize_01(len_mean.max() - len_mean)
    num = (1 + beta**2) * acc_n * len_up
    den = beta**2 * len_up + acc_n + 1e-12
    return num / den

# ==================== Generic helpers ====================
def _compute_stats_from_choice(choice: np.ndarray, Y: np.ndarray,
                               L_len: np.ndarray, overhead_len: float,
                               L_ms: np.ndarray = None, overhead_ms: float = 0.0):
    acc = accuracy_from_choice(choice, Y)
    routed_len = L_len[np.arange(len(choice)), choice] + overhead_len
    len_st = latency_stats(routed_len)
    lat_st = {"mean": np.nan, "p50": np.nan, "p90": np.nan, "p95": np.nan, "p99": np.nan}
    if L_ms is not None:
        routed_ms = L_ms[np.arange(len(choice)), choice] + overhead_ms
        lat_st = latency_stats(routed_ms)
    rweak = float((choice == 0).mean())
    return acc, rweak, len_st, lat_st

def _drop_metric_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = [c for c in [
        "routed_to_weak_ratio","acc_router",
        "len_mean","len_p95","len_p99",
        "lat_mean","lat_p95","lat_p99"
    ] if c in df.columns]
    return df.drop_duplicates(subset=key_cols, keep="first")

def _bisect_for_target(f: Callable[[float], float], target: float,
                       lo: float, hi: float, max_iter: int = 50, tol: float = 1e-4) -> float:
    f_lo, f_hi = f(lo), f(hi)
    expand = 0
    while not (f_lo <= target <= f_hi) and expand < 12:
        if target < f_lo:
            hi = lo; f_hi = f_lo
            lo = lo - (hi - lo) * 2.0
        elif target > f_hi:
            lo = hi; f_lo = f_hi
            hi = hi + (hi - lo if hi != lo else 1.0) * 2.0
        f_lo, f_hi = f(lo), f(hi)
        expand += 1
    if not (f_lo <= target <= f_hi):
        return lo if abs(f_lo - target) <= abs(f_hi - target) else hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm - target) <= tol:
            return mid
        if fm < target:
            lo, f_lo = mid, fm
        else:
            hi, f_hi = mid, fm
    return 0.5 * (lo + hi)

# ==================== Utility(len) & Rules ====================
def eval_at_cost(Pmat: np.ndarray, Y: np.ndarray,
                 L_route_len: np.ndarray, overhead_len: float, c_per_unit: float,
                 L_plot_ms: np.ndarray = None, overhead_ms: float = 0.0):
    choice, _ = route_by_rule(Pmat, L_route_len, rule="utility",
                              reward_correct=1.0, cost_per_ms=c_per_unit, overhead_ms=overhead_len)
    acc = accuracy_from_choice(choice, Y)
    routed_len = L_route_len[np.arange(len(L_route_len)), choice] + overhead_len
    len_stats = latency_stats(routed_len)
    lat_stats = None
    if L_plot_ms is not None:
        routed_ms = L_plot_ms[np.arange(len(L_plot_ms)), choice] + overhead_ms
        lat_stats = latency_stats(routed_ms)
    r_weak = float((choice == 0).mean())
    return acc, len_stats, lat_stats, r_weak, choice

def route_by_threshold(Pmat: np.ndarray, tau: float) -> np.ndarray:
    delta = Pmat[:, 1] - Pmat[:, 0]
    return np.where(delta < float(tau), 0, 1).astype(int)

def route_by_random(n: int, p_weak: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(n)
    return (u >= p_weak).astype(int)

# [IDEAL] 新增：弱能答对→弱，否则强（若两者都对，选弱；都错，选强）
def route_by_ideal(Y: np.ndarray) -> np.ndarray:
    """
    约定：Y 是 (N,2) 或类似能被 accuracy_from_choice 支持的形式。
    这里按“弱能对就走弱，否则走强”。若 Y 两列都是0（都错）则走强；两列都是1（都对）优先弱。
    """
    # 尝试按 (N,2) 二值正确矩阵处理
    if isinstance(Y, np.ndarray) and Y.ndim == 2 and Y.shape[1] >= 2:
        weak_ok = (Y[:, 0] > 0.5)
        return np.where(weak_ok, 0, 1).astype(int)
    # 后备：若 accuracy_from_choice 接口不同，可抛错以提醒调整
    raise ValueError("route_by_ideal 需要 Y 是 (N,2) 的逐模型正确性矩阵。")

# ======== 扫描：保证覆盖 0..1 的 routed_to_weak_ratio ========
def scan_cost_by_ratio(split_name: str, Pmat: np.ndarray, Y: np.ndarray,
                       L_len: np.ndarray, overhead_len: float,
                       L_ms: np.ndarray = None, overhead_ms: float = 0.0,
                       max_points: int = 101, out_dir: Path = None) -> pd.DataFrame:
    ratios = np.linspace(0.0, 1.0, max(3, int(max_points)))

    def ratio_at_cost(c: float) -> float:
        choice, _ = route_by_rule(Pmat, L_len, rule="utility",
                                  reward_correct=1.0, cost_per_ms=float(c), overhead_ms=overhead_len)
        return float((choice == 0).mean())

    rows = []
    lo, hi = 0.0, 1.0
    while ratio_at_cost(hi) < 1.0 - 1e-4 and hi < 1e12:
        hi *= 10.0

    for r_target in ratios:
        c_star = _bisect_for_target(ratio_at_cost, r_target, lo, hi, max_iter=60, tol=1e-4)
        choice, _ = route_by_rule(Pmat, L_len, rule="utility",
                                  reward_correct=1.0, cost_per_ms=float(c_star), overhead_ms=overhead_len)
        acc, rweak, len_st, lat_st = _compute_stats_from_choice(choice, Y, L_len, overhead_len, L_ms, overhead_ms)
        rows.append({
            "split": split_name, "rule": "utility_len",
            "cost_per_unit": float(c_star),
            "routed_to_weak_ratio": float(rweak),
            "acc_router": float(acc),
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
        })
    df = pd.DataFrame(rows)
    df = _drop_metric_duplicates(df)
    if out_dir is not None:
        df.to_csv(out_dir / f"utility_scan_len_based_{split_name}.csv", index=False)
        # 画 cost 双轴（后面会叠加 ideal 点）
    return df

def scan_threshold_by_ratio(split_name: str, Pmat: np.ndarray, Y: np.ndarray,
                            L_len: np.ndarray, overhead_len: float,
                            L_ms: np.ndarray = None, overhead_ms: float = 0.0,
                            max_points: int = 201, out_dir: Path = None) -> pd.DataFrame:
    ratios = np.linspace(0.0, 1.0, max(3, int(max_points)))

    def ratio_at_tau(tau: float) -> float:
        choice = route_by_threshold(Pmat, tau)
        return float((choice == 0).mean())

    rows = []
    lo, hi = -1.0, 1.0
    while ratio_at_tau(lo) > 0.0 + 1e-4: lo -= 1.0
    while ratio_at_tau(hi) < 1.0 - 1e-4: hi += 1.0

    for r_target in ratios:
        tau_star = _bisect_for_target(ratio_at_tau, r_target, lo, hi, max_iter=60, tol=1e-4)
        choice = route_by_threshold(Pmat, tau_star)
        acc, rweak, len_st, lat_st = _compute_stats_from_choice(choice, Y, L_len, overhead_len, L_ms, overhead_ms)
        rows.append({
            "split": split_name, "rule": "threshold_new",
            "threshold": float(tau_star),
            "routed_to_weak_ratio": float(rweak),
            "acc_router": float(acc),
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
        })
    df = pd.DataFrame(rows)
    df = _drop_metric_duplicates(df)
    df = df.sort_values("threshold").reset_index(drop=True)
    if out_dir is not None:
        df.to_csv(out_dir / f"threshold_scan_{split_name}.csv", index=False)
    return df

def scan_random(split_name: str, Y: np.ndarray,
                L_len: np.ndarray, overhead_len: float,
                L_ms: np.ndarray = None, overhead_ms: float = 0.0,
                probs_0to1: np.ndarray = None, seed: int = 1234,
                out_dir: Path = None) -> pd.DataFrame:
    probs_0to1 = probs_0to1 if probs_0to1 is not None else np.linspace(0.0, 1.0, 101)
    rng = np.random.default_rng(seed)
    rows = []
    n = L_len.shape[0]
    for p in probs_0to1:
        choice = route_by_random(n, float(p), rng)
        acc, rweak, len_st, lat_st = _compute_stats_from_choice(choice, Y, L_len, overhead_len, L_ms, overhead_ms)
        rows.append({
            "split": split_name, "rule": "random",
            "random_p_weak": float(p),
            "routed_to_weak_ratio": float(rweak),
            "acc_router": float(acc),
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
        })
    df = pd.DataFrame(rows)
    df = _drop_metric_duplicates(df)
    if out_dir is not None:
        df.to_csv(out_dir / f"random_scan_{split_name}.csv", index=False)
    return df

# ==================== Words regressor ====================
class STRegressor(nn.Module):
    def __init__(self, model_name="all-MiniLM-L6-v2", hidden_dim=128, device="cuda:0"):
        super().__init__()
        self.device = device
        self.encoder = SentenceTransformer(model_name, device=device)
        for p in self.encoder.parameters(): p.requires_grad = False
        embedding_dim = self.encoder.get_sentence_embedding_dimension()
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        features = self.encoder.tokenize(list(texts))
        features = {k: v.to(self.device) for k, v in features.items()}
        emb = self.encoder.forward(features)['sentence_embedding']
        preds = self.regressor(emb)
        return torch.relu(preds)

def load_words_regressor(pt_path: str, device: str = None) -> 'STRegressor':
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = STRegressor(device=dev)
    state = torch.load(pt_path, map_location=dev)
    if isinstance(state, dict) and "state_dict" in state: state = state["state_dict"]
    model.load_state_dict(state, strict=True); model.to(dev); model.eval()
    return model

def extract_texts(X: Any) -> List[str]:
    if isinstance(X, pd.DataFrame):
        if "text" in X.columns: return X["text"].astype(str).tolist()
        return X.iloc[:, 0].astype(str).tolist()
    if isinstance(X, dict) and "text" in X: return list(map(str, X["text"]))
    if isinstance(X, (list, tuple, np.ndarray)) and len(X) and isinstance(X[0], str): return list(map(str, X))
    try: return list(map(str, X))
    except Exception: raise ValueError("无法从 X 中提取文本。请确保 get_split 返回的 X 含有 'text'。")

@torch.inference_mode()
def predict_words_in_batches(model: STRegressor, texts: List[str], batch_size: int = 64) -> np.ndarray:
    preds = []
    for i in range(0, len(texts), batch_size):
        out = model(texts[i:i+batch_size]).detach().cpu().numpy()
        preds.append(out)
    return np.vstack(preds)

# ==================== Argparse ====================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True, help="逗号分隔 npz")
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--splits", type=str, default="valid,test")
    ap.add_argument("--reward_correct", type=float, default=1.0)
    ap.add_argument("--router_overhead_len", type=float, default=0.0)
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    ap.add_argument("--edge_tol", type=float, default=1e-3)
    ap.add_argument("--max_points", type=int, default=101)
    ap.add_argument("--latency_predictor_pkl", type=str, default="")
    ap.add_argument("--words_regressor_pt", type=str, required=True)
    ap.add_argument("--words_batch_size", type=int, default=64)
    ap.add_argument("--st_device", type=str, default="")
    ap.add_argument("--random_seed", type=int, default=1234)
    ap.add_argument("--random_steps", type=int, default=101)
    ap.add_argument("--out_dir", type=str, required=True)
    return ap.parse_args()

# ==================== Main ====================
def main():
    args = parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    router = payload["router"]

    predictor = load_latency_predictor(args.latency_predictor_pkl) if args.latency_predictor_pkl else None
    wr_model = load_words_regressor(args.words_regressor_pt, device=args.st_device if args.st_device else None)

    split_state = {}; df_utl = {}; df_thr = {}; df_rand = {}; ideal_map = {}
    for sp in splits:
        sub = out_dir / sp; sub.mkdir(parents=True, exist_ok=True)
        X, Y, L_ms_from_data = get_split(dat, sp)
        L_ms = predict_latencies_ms(predictor, X) if predictor is not None else L_ms_from_data
        texts = extract_texts(X)
        words = predict_words_in_batches(wr_model, texts, batch_size=args.words_batch_size)  # (N,2)
        L_len = words.astype(np.float32)
        Pmat = router.predict_proba(X)

        # 扫描（覆盖 0..1 ratio）
        df_utl[sp] = scan_cost_by_ratio(
            sp, Pmat, Y, L_len, args.router_overhead_len, L_ms=L_ms,
            overhead_ms=args.router_overhead_ms, max_points=args.max_points, out_dir=sub
        )
        df_thr[sp] = scan_threshold_by_ratio(
            sp, Pmat, Y, L_len, args.router_overhead_len, L_ms=L_ms,
            overhead_ms=args.router_overhead_ms, max_points=max(2*args.max_points, 201), out_dir=sub
        )
        probs = np.linspace(0.0, 1.0, args.random_steps)
        df_rand[sp] = scan_random(
            sp, Y, L_len, args.router_overhead_len, L_ms=L_ms,
            overhead_ms=args.router_overhead_ms, probs_0to1=probs,
            seed=args.random_seed, out_dir=sub
        )

        # [IDEAL] 基线：弱能答对→弱，否则强
        choice_ideal = route_by_ideal(np.asarray(Y))
        acc_i, rweak_i, len_st_i, lat_st_i = _compute_stats_from_choice(
            choice_ideal, Y, L_len, args.router_overhead_len, L_ms, args.router_overhead_ms
        )
        ideal_point = {
            "split": sp, "rule": "ideal_weak_if_correct",
            "routed_to_weak_ratio": float(rweak_i),
            "acc_router": float(acc_i),
            "len_mean": float(len_st_i["mean"]), "len_p95": float(len_st_i["p95"]), "len_p99": float(len_st_i["p99"]),
            "lat_mean": float(lat_st_i["mean"]), "lat_p95": float(lat_st_i["p95"]), "lat_p99": float(lat_st_i["p99"]),
        }
        ideal_map[sp] = ideal_point
        # 写独立 CSV
        pd.DataFrame([ideal_point]).to_csv(sub / f"ideal_point_{sp}.csv", index=False)

        # 叠加图（含 ideal 单点）
        overlay_vs_routed_ratio(df_utl[sp], df_thr[sp], df_rand[sp], sp, sub, ideal_point=ideal_point)
        overlay_acc_vs_metric(df_utl[sp], df_thr[sp], df_rand[sp], sp, sub, ideal_point=ideal_point)

        split_state[sp] = {"Pmat": Pmat, "Y": Y, "L_len": L_len, "L_ms": L_ms}

        # ====== 在 cost/threshold 双轴图里叠加 ideal 点（用 ratio 反求 cost 与 threshold 的 x 坐标） ======
        # cost 双轴
        if len(df_utl[sp]):
            x_cost = df_utl[sp]["cost_per_unit"].to_numpy()
            acc_cost = df_utl[sp]["acc_router"].to_numpy()
            len_cost = df_utl[sp]["len_mean"].to_numpy()
            lat_cost = df_utl[sp]["lat_mean"].to_numpy() if "lat_mean" in df_utl[sp] else None

            # 反求 cost*
            def _ratio_at_cost(c):
                ch, _ = route_by_rule(Pmat, L_len, rule="utility",
                                      reward_correct=1.0, cost_per_ms=float(c), overhead_ms=args.router_overhead_len)
                return float((ch == 0).mean())
            cost_star = _bisect_for_target(_ratio_at_cost, ideal_point["routed_to_weak_ratio"], 0.0, 1.0)
            # 对应 acc/len/lat（直接用 ideal 的数值做 Y）
            extra_pts = [(cost_star, ideal_point["acc_router"],
                          ideal_point["len_mean"], "ideal")]
            dual_x_cost_metric(
                x_cost, acc_cost, len_cost,
                "cost_per_unit", "Mean Length",
                f"[{sp}] UTL(len): Acc & Mean Length vs cost (+ ideal)",
                sub / f"utl_acc_length_vs_cost_{sp}.png",
                invert_y2=True,
                extra_points=extra_pts
            )
            if lat_cost is not None and np.isfinite(lat_cost).any():
                extra_pts_lat = [(cost_star, ideal_point["acc_router"],
                                  ideal_point["lat_mean"], "ideal")]
                dual_x_cost_metric(
                    x_cost, acc_cost, lat_cost,
                    "cost_per_unit", "Mean Latency (ms)",
                    f"[{sp}] UTL(len): Acc & Mean Latency vs cost (+ ideal)",
                    sub / f"utl_acc_latency_vs_cost_{sp}.png",
                    invert_y2=True,
                    extra_points=extra_pts_lat
                )
        # threshold 双轴
        if len(df_thr[sp]):
            x_thr = df_thr[sp]["threshold"].to_numpy()
            acc_thr = df_thr[sp]["acc_router"].to_numpy()
            len_thr = df_thr[sp]["len_mean"].to_numpy()
            lat_thr = df_thr[sp]["lat_mean"].to_numpy() if "lat_mean" in df_thr[sp] else None

            # 反求 tau*
            def _ratio_at_tau(tau):
                ch = route_by_threshold(Pmat, tau)
                return float((ch == 0).mean())
            # 先给个宽区间
            tau_star = _bisect_for_target(_ratio_at_tau, ideal_point["routed_to_weak_ratio"], -2.0, 2.0)

            extra_pts = [(tau_star, ideal_point["acc_router"],
                          ideal_point["len_mean"], "ideal")]
            dual_x_threshold_metric(
                x_thr, acc_thr, len_thr,
                "threshold", "Mean Length",
                f"[{sp}] THR(new): Acc & Mean Length vs threshold (+ ideal)",
                sub / f"thr_acc_length_vs_threshold_{sp}.png",
                invert_y2=True,
                extra_points=extra_pts
            )
            if lat_thr is not None and np.isfinite(lat_thr).any():
                extra_pts_lat = [(tau_star, ideal_point["acc_router"],
                                  ideal_point["lat_mean"], "ideal")]
                dual_x_threshold_metric(
                    x_thr, acc_thr, lat_thr,
                    "threshold", "Mean Latency (ms)",
                    f"[{sp}] THR(new): Acc & Mean Latency vs threshold (+ ideal)",
                    sub / f"thr_acc_latency_vs_threshold_{sp}.png",
                    invert_y2=True,
                    extra_points=extra_pts_lat
                )

    # valid/test
    val_name = "valid" if "valid" in df_utl else ("val" if "val" in df_utl else None)
    test_name = "test" if "test" in df_utl else None
    if val_name is None or test_name is None:
        raise ValueError("需要 splits 中同时包含 valid/val 与 test")

    # 仍用“理想点（Acc↑、Len↓）”在 valid 上选 cost
    def _normalize_01_local(x): 
        x = np.asarray(x, dtype=float); rng = x.max()-x.min(); return (x-x.min())/(rng+1e-12)
    def pick_cost_ideal(df_len: pd.DataFrame) -> Tuple[float, int]:
        acc = df_len["acc_router"].to_numpy()
        length_mean = df_len["len_mean"].to_numpy()
        acc_n = _normalize_01_local(acc)
        len_up = _normalize_01_local(length_mean.max() - length_mean)
        d = np.sqrt((1.0 - acc_n)**2 + (1.0 - len_up)**2)
        idx = int(np.argmin(d))
        return float(df_len["cost_per_unit"].iloc[idx]), idx

    best_cost, best_idx = pick_cost_ideal(df_utl[val_name])
    print(f"[IDEAL(len)] picked on {val_name}: cost_per_unit={best_cost:.8g}")

    rows = []
    best_f1_len_utl = None
    for sp in [val_name, test_name]:
        st = split_state[sp]
        acc, len_st, lat_st, rweak, choice = eval_at_cost(
            st["Pmat"], st["Y"], st["L_len"], args.router_overhead_len, best_cost,
            L_plot_ms=st["L_ms"], overhead_ms=args.router_overhead_ms
        )
        f1_val = float(f1_len(np.array([acc]), np.array([len_st["mean"]]))[0])
        if sp == val_name: best_f1_len_utl = f1_val
        row = {
            "method": "ideal_point_len", "chosen_on": val_name,
            "cost_per_unit": best_cost, "split": sp,
            "acc_router": float(acc), "routed_to_weak_ratio": float(rweak),
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            "F1_len": f1_val
        }
        if lat_st is not None:
            row.update({
                "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
                "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
            })
        rows.append(row)
        p95_str = "nan" if lat_st is None else f"{lat_st['p95']:.1f}"
        print(f"[IDEAL(len)][{sp}] acc={acc:.4f}, len_mean={len_st['mean']:.1f}, p95_ms={p95_str}, weak%={100*rweak:.1f}%, F1_len={f1_val:.4f}")

    # 阈值法：在 valid 上取 F1_len 最优的 threshold
    df_thr_val = df_thr[val_name]
    f1_series = f1_len(df_thr_val["acc_router"].to_numpy(), df_thr_val["len_mean"].to_numpy())
    best_i = int(np.argmax(f1_series))
    best_tau = float(df_thr_val["threshold"].iloc[best_i])
    print(f"[THRESH(new)][{val_name}] F1_len-best threshold={best_tau:.6f}")

    close_i = int(np.argmin(np.abs(f1_series - best_f1_len_utl))) if best_f1_len_utl is not None else best_i
    close_tau = float(df_thr_val["threshold"].iloc[close_i])

    for sp in [val_name, test_name]:
        st = split_state[sp]
        choice = route_by_threshold(st["Pmat"], best_tau)
        acc, rweak, len_st, lat_st = _compute_stats_from_choice(choice, st["Y"], st["L_len"],
                                                                args.router_overhead_len, st["L_ms"], args.router_overhead_ms)
        f1v = float(f1_len(np.array([acc]), np.array([len_st["mean"]]))[0])
        rows.append({
            "method": "threshold_new", "chosen_on": val_name, "threshold": best_tau, "split": sp,
            "acc_router": float(acc), "routed_to_weak_ratio": float(rweak),
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
            "F1_len": f1v,
        })

    # 与效用法最优F1_len接近的阈值点
    st = split_state[val_name]
    choice_c = route_by_threshold(st["Pmat"], close_tau)
    acc_c, rweak_c, len_st_c, lat_st_c = _compute_stats_from_choice(choice_c, st["Y"], st["L_len"],
                                                                     args.router_overhead_len, st["L_ms"], args.router_overhead_ms)
    f1_c = float(f1_len(np.array([acc_c]), np.array([len_st_c["mean"]]))[0])
    rows.append({
        "method": "threshold_new_close_to_utlF1", "chosen_on": val_name, "threshold": close_tau, "split": val_name,
        "acc_router": float(acc_c), "routed_to_weak_ratio": float(rweak_c),
        "len_mean": float(len_st_c["mean"]), "len_p50": float(len_st_c["p50"]),
        "len_p90": float(len_st_c["p90"]), "len_p95": float(len_st_c["p95"]), "len_p99": float(len_st_c["p99"]),
        "lat_mean": float(lat_st_c["mean"]), "lat_p50": float(lat_st_c["p50"]),
        "lat_p90": float(lat_st_c["p90"]), "lat_p95": float(lat_st_c["p95"]), "lat_p99": float(lat_st_c["p99"]),
        "F1_len": f1_c, "note": "threshold point closest to utility(len) best F1_len on valid"
    })

    # [IDEAL] 也写到汇总 CSV 里
    for sp in [val_name, test_name]:
        ip = ideal_map[sp]
        rows.append({
            "method": "ideal_weak_if_correct", "chosen_on": "oracle",
            "split": sp,
            "acc_router": ip["acc_router"],
            "routed_to_weak_ratio": ip["routed_to_weak_ratio"],
            "len_mean": ip["len_mean"], "len_p95": ip["len_p95"], "len_p99": ip["len_p99"],
            "lat_mean": ip["lat_mean"], "lat_p95": ip["lat_p95"], "lat_p99": ip["lat_p99"],
        })

    pd.DataFrame(rows).to_csv(out_dir / "tradeoff_summary_LENplusTHR.csv", index=False)

if __name__ == "__main__":
    main()
