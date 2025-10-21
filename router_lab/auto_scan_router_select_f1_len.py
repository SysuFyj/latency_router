#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
方法 3（Fβ, β=1）——“长度驱动选择，延迟展示” + 阈值扫描（新规则）：
- 扫描 utility（cost 用“长度”域）→ 在验证集上用 F1_len(Acc_n, Len^up_n) 选 cost_per_unit
- 在 valid/test 上评估并输出：Accuracy、Length 统计、Latency 统计
- 现在“最终选择”的结果除了 mean 之外，也输出 length/latency 的 p95 与 p99（并保留 p50/p90）
- 同步：阈值扫描（新规则：若 p_strong - p_weak < τ ⇒ 走小模型），在 valid 上取 F1_len 最优阈值
  并输出其在 valid/test 上的长度/延迟；再找一个“与 utility(len) 最优 F1_len 接近”的阈值点并报告其 valid 指标
"""

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any, Sequence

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

# ---------------- plotting ----------------
def dual_x_cost_len_latency(x, acc, mean_len, mean_lat, xlabel, title_len, title_lat, out_dir: Path, tag: str):
    x = np.asarray(x); acc = np.asarray(acc); mean_len = np.asarray(mean_len); mean_lat = np.asarray(mean_lat)
    order = np.argsort(x)
    x, acc, mean_len, mean_lat = x[order], acc[order], mean_len[order], mean_lat[order]

    # 图1：Acc & Mean Length vs cost
    fig, ax1 = plt.subplots()
    l1, = ax1.plot(x, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel(xlabel); ax1.set_ylabel("Accuracy"); ax1.grid(True, linestyle="--", alpha=0.4)
    ax2 = ax1.twinx()
    l2, = ax2.plot(x, mean_len, linestyle="--", marker="s", linewidth=1.8, label="Mean Length")
    ax2.set_ylabel("Mean Length"); ax2.invert_yaxis()
    ax1.legend([l1,l2], ["Accuracy","Mean Length"], loc="best")
    plt.title(title_len); fig.tight_layout(); plt.savefig(out_dir / f"f1len_acc_length_vs_cost_{tag}.png", dpi=200); plt.close(fig)

    # 图2：Acc & Mean Latency vs cost（仅展示）
    fig, ax1 = plt.subplots()
    l1, = ax1.plot(x, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel(xlabel); ax1.set_ylabel("Accuracy"); ax1.grid(True, linestyle="--", alpha=0.4)
    ax2 = ax1.twinx()
    l2, = ax2.plot(x, mean_lat, linestyle="--", marker="s", linewidth=1.8, label="Mean Latency (ms)")
    ax2.set_ylabel("Mean Latency (ms)"); ax2.invert_yaxis()
    ax1.legend([l1,l2], ["Accuracy","Mean Latency (ms)"], loc="best")
    plt.title(title_lat); fig.tight_layout(); plt.savefig(out_dir / f"f1len_acc_latency_vs_cost_{tag}.png", dpi=200); plt.close(fig)

# ---------------- normalize & F1(len) ----------------
def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float); rng = x.max() - x.min()
    return (x - x.min()) / (rng + 1e-12)

def f1_len(acc: np.ndarray, len_mean: np.ndarray, beta: float = 1.0) -> np.ndarray:
    acc_n = _normalize_01(acc)
    len_up = _normalize_01(len_mean.max() - len_mean)
    num = (1 + beta**2) * acc_n * len_up
    den = beta**2 * len_up + acc_n + 1e-12
    return num / den

# --------------- helpers: utility(len) ------------------
def routed_ratio_utility(Pmat: np.ndarray, L_len: np.ndarray, R: float, overhead_len: float, c_per_unit: float) -> float:
    choice, _ = route_by_rule(Pmat, L_len, rule="utility",
                              reward_correct=R, cost_per_ms=c_per_unit, overhead_ms=overhead_len)
    return float((choice == 0).mean())

def find_cost_edges_utility(Pmat: np.ndarray, L_len: np.ndarray, R: float, overhead_len: float,
                            target_lo=0.0, target_hi=1.0, tol=1e-3) -> Tuple[float, float, float, float]:
    def ratio(c): return routed_ratio_utility(Pmat, L_len, R, overhead_len, c)
    cs = [0.0] + [10.0 ** e for e in range(-12, 7)]
    cs = sorted(set(cs))
    rs = [ratio(c) for c in cs]
    rmin_idx = int(np.argmin(rs)); rmax_idx = int(np.argmax(rs))
    c_lo, r_lo = cs[rmin_idx], rs[rmin_idx]
    c_hi, r_hi = cs[rmax_idx], rs[rmax_idx]
    if r_hi >= target_hi - tol:
        ch, cr = None, None
        for i in range(1, len(cs)):
            if (rs[i-1] <= target_hi - tol and rs[i] >= target_hi - tol) or \
               (rs[i-1] >= target_hi - tol and rs[i] <= target_hi - tol):
                ch, cr = cs[i-1], cs[i]; break
        if ch is not None:
            for _ in range(40):
                mid = 0.5*(ch+cr); rm = ratio(mid)
                if rm >= target_hi - tol: ch = mid
                else: cr = mid
            c_hi = ch; r_hi = ratio(c_hi)
    return c_lo, r_lo, c_hi, r_hi

def scan_utility_len(split_name: str, Pmat: np.ndarray, Y: np.ndarray, L_len: np.ndarray,
                     overhead_len: float, R: float, edge_tol: float, max_points: int,
                     out_dir: Path, L_ms: np.ndarray = None, overhead_ms: float = 0.0) -> pd.DataFrame:
    c_lo, r_lo, c_hi, r_hi = find_cost_edges_utility(Pmat, L_len, R, overhead_len, 0.0, 1.0, tol=edge_tol)
    if c_hi <= c_lo: c_hi = c_lo * 10 if c_lo > 0 else 1.0
    grid = np.geomspace(max(1e-12,c_lo), max(1e-12,c_hi), num=max_points).tolist() if c_lo>0 and c_hi>0 \
           else np.linspace(c_lo, c_hi, num=max_points).tolist()
    rows = []
    for c in grid:
        choice, _ = route_by_rule(Pmat, L_len, rule="utility",
                                  reward_correct=R, cost_per_ms=c, overhead_ms=overhead_len)
        acc = accuracy_from_choice(choice, Y)
        routed_len = L_len[np.arange(len(L_len)), choice] + overhead_len
        len_st = latency_stats(routed_len)
        lat_st = {"mean": np.nan, "p50": np.nan, "p90": np.nan, "p95": np.nan, "p99": np.nan}
        if L_ms is not None:
            routed_ms = L_ms[np.arange(len(L_ms)), choice] + overhead_ms
            lat_st = latency_stats(routed_ms)
        rows.append({
            "split": split_name, "rule": "utility_len",
            "cost_per_unit": float(c),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            "acc_router": float(acc),
            "len_mean": float(len_st["mean"]),
            "lat_mean": float(lat_st["mean"]),
        })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["routed_to_weak_ratio"], keep="first")
    df.to_csv(out_dir / f"utility_len_scan_{split_name}.csv", index=False)

    # 出图（两张：Acc&Len vs cost；Acc&Latency vs cost）
    dual_x_cost_len_latency(df["cost_per_unit"], df["acc_router"], df["len_mean"], df["lat_mean"],
                            "cost_per_unit",
                            f"[{split_name}] F1(len) scan: Acc & Mean Length vs cost",
                            f"[{split_name}] F1(len) scan: Acc & Mean Latency vs cost",
                            out_dir, f"{split_name}")
    return df

def pick_cost_f1_len(df: pd.DataFrame) -> Tuple[float, int]:
    acc = df["acc_router"].to_numpy()
    ln  = df["len_mean"].to_numpy()
    scores = f1_len(acc, ln, beta=1.0)
    idx = int(np.argmax(scores))
    return float(df["cost_per_unit"].iloc[idx]), idx

def eval_at_cost_len(Pmat: np.ndarray, Y: np.ndarray, L_len: np.ndarray, overhead_len: float,
                     c_per_unit: float, L_ms: np.ndarray, overhead_ms: float) -> Tuple[float, Dict[str,float], Dict[str,float], float]:
    choice, _ = route_by_rule(Pmat, L_len, rule="utility",
                              reward_correct=1.0, cost_per_ms=c_per_unit, overhead_ms=overhead_len)
    acc = accuracy_from_choice(choice, Y)
    routed_len = L_len[np.arange(len(L_len)), choice] + overhead_len
    len_st = latency_stats(routed_len)
    routed_ms = L_ms[np.arange(len(L_ms)), choice] + overhead_ms
    lat_st = latency_stats(routed_ms)
    r_weak = float((choice == 0).mean())
    return acc, len_st, lat_st, r_weak

# ---------------- 阈值法（新规则） ----------------
def route_by_threshold(Pmat: np.ndarray, tau: float) -> np.ndarray:
    """若 (p_strong - p_weak) < tau → 选弱(0)；否则选强(1)。"""
    pw = Pmat[:, 0]; ps = Pmat[:, 1]
    delta = ps - pw
    return (delta >= float(tau)).astype(int)

def scan_threshold(split_name: str, Pmat: np.ndarray, Y: np.ndarray,
                   L_len: np.ndarray, overhead_len: float,
                   L_ms: np.ndarray, overhead_ms: float,
                   taus: np.ndarray, out_dir: Path) -> pd.DataFrame:
    rows = []
    for t in taus:
        choice = route_by_threshold(Pmat, t)
        acc = accuracy_from_choice(choice, Y)
        routed_len = L_len[np.arange(len(L_len)), choice] + overhead_len
        len_st = latency_stats(routed_len)
        routed_ms = L_ms[np.arange(len(L_ms)), choice] + overhead_ms
        lat_st = latency_stats(routed_ms)
        rows.append({
            "split": split_name, "rule": "threshold_new",
            "threshold": float(t),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            "acc_router": float(acc),
            "len_mean": float(len_st["mean"]),
            "lat_mean": float(lat_st["mean"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"threshold_scan_{split_name}.csv", index=False)
    return df

# ---------------- words regressor ----------------
class STRegressor(nn.Module):
    """输出 [weak_len, strong_len]"""
    def __init__(self, model_name="all-MiniLM-L6-v2", hidden_dim=128, device="cuda:0"):
        super().__init__()
        self.device = device
        self.encoder = SentenceTransformer(model_name, device=device)
        for p in self.encoder.parameters():
            p.requires_grad = False
        embedding_dim = self.encoder.get_sentence_embedding_dimension()
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        features = self.encoder.tokenize(list(texts))
        features = {k: v.to(self.device) for k, v in features.items()}
        emb = self.encoder.forward(features)['sentence_embedding']
        preds = self.regressor(emb)
        return torch.relu(preds)

def load_words_regressor(pt_path: str, device: str = None) -> STRegressor:
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = STRegressor(device=dev)
    state = torch.load(pt_path, map_location=dev)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(dev); model.eval()
    return model

def extract_texts(X: Any) -> List[str]:
    if isinstance(X, pd.DataFrame):
        if "text" in X.columns: return X["text"].astype(str).tolist()
        return X.iloc[:, 0].astype(str).tolist()
    if isinstance(X, dict) and "text" in X:
        return list(map(str, X["text"]))
    if isinstance(X, (list, tuple, np.ndarray)) and len(X) and isinstance(X[0], str):
        return list(map(str, X))
    try:
        return list(map(str, X))
    except Exception:
        raise ValueError("无法从 X 中提取文本。请确保 get_split 返回的 X 含有 'text'。")

@torch.inference_mode()
def predict_words_in_batches(model: STRegressor, texts: List[str], batch_size: int = 64) -> np.ndarray:
    preds = []
    for i in range(0, len(texts), batch_size):
        out = model(texts[i:i+batch_size]).detach().cpu().numpy()  # (B,2)
        preds.append(out)
    return np.vstack(preds)

# ---------------- argparse ----------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True, help="逗号分隔 npz")
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--splits", type=str, default="valid,test")
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    ap.add_argument("--router_overhead_len", type=float, default=0.0)
    ap.add_argument("--reward_correct", type=float, default=1.0)
    ap.add_argument("--edge_tol", type=float, default=1e-3)
    ap.add_argument("--max_points", type=int, default=25)
    ap.add_argument("--latency_predictor_pkl", type=str, default="")
    ap.add_argument("--words_regressor_pt", type=str, required=True)
    ap.add_argument("--words_batch_size", type=int, default=64)
    ap.add_argument("--st_device", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    return ap.parse_args()

# ---------------- main ----------------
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

    split_state = {}; df_utl_map = {}; df_thr_map = {}
    for sp in splits:
        sub = out_dir / sp; sub.mkdir(parents=True, exist_ok=True)
        X, Y, L_ms = get_split(dat, sp)
        if predictor is not None:
            L_ms = predict_latencies_ms(predictor, X)

        texts = extract_texts(X)
        L_len = predict_words_in_batches(wr_model, texts, batch_size=args.words_batch_size).astype(np.float32)

        Pmat = router.predict_proba(X)

        # utility(len) 扫描
        df_utl = scan_utility_len(sp, Pmat, Y, L_len,
                                  args.router_overhead_len, args.reward_correct,
                                  args.edge_tol, args.max_points, sub,
                                  L_ms=L_ms, overhead_ms=args.router_overhead_ms)
        df_utl_map[sp] = df_utl
        split_state[sp] = {"Pmat": Pmat, "Y": Y, "L_len": L_len, "L_ms": L_ms}
        print(f"[{sp}] utility(len) scanned {len(df_utl)} pts.")

        # threshold（新规则）扫描（只用于结果对比/参考）
        df_thr = scan_threshold(sp, Pmat, Y, L_len, args.router_overhead_len,
                                L_ms, args.router_overhead_ms,
                                taus=np.linspace(-0.5, 0.5, 101), out_dir=sub)
        df_thr_map[sp] = df_thr

    val_name = "valid" if "valid" in df_utl_map else ("val" if "val" in df_utl_map else None)
    test_name = "test" if "test" in df_utl_map else None
    if val_name is None or test_name is None:
        raise ValueError("需要 splits 中同时包含 valid/val 与 test")

    # --- 在验证集上用 F1_len 选 cost_per_unit ---
    best_cost, best_idx = pick_cost_f1_len(df_utl_map[val_name])
    print(f"[F1_len-select] picked on {val_name}: cost_per_unit={best_cost:.8g}")

    # --- 用该 cost 在 valid/test 上评估（并输出 latency 指标 + len/lat 的 p95/p99） ---
    rows = []
    best_f1_len_utl = None
    for sp in [val_name, test_name]:
        st = split_state[sp]
        acc, len_st, lat_st, rweak = eval_at_cost_len(st["Pmat"], st["Y"], st["L_len"], args.router_overhead_len,
                                                      best_cost, st["L_ms"], args.router_overhead_ms)
        f1v = float(f1_len(np.array([acc]), np.array([len_st["mean"]]))[0])
        if sp == val_name:
            best_f1_len_utl = f1v
        rows.append({
            "method": "f1_len_select",
            "chosen_on": val_name,
            "cost_per_unit": best_cost,
            "split": sp,
            "acc_router": float(acc),
            "routed_to_weak_ratio": float(rweak),
            # —— Length 统计：含 mean/p50/p90/p95/p99
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            # —— Latency 统计：含 mean/p50/p90/p95/p99
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
            "F1_len": f1v,
        })
        print(f"[F1_len][{sp}] acc={acc:.4f}, len_mean={len_st['mean']:.1f}, len_p95={len_st['p95']:.1f}, len_p99={len_st['p99']:.1f}, "
              f"lat_mean={lat_st['mean']:.1f}ms, lat_p95={lat_st['p95']:.1f}ms, lat_p99={lat_st['p99']:.1f}ms, "
              f"weak%={100*rweak:.1f}%, F1_len={f1v:.4f}")

    # --- 阈值扫描（新规则）：valid 上取 F1_len 最优阈值；并报告 ---
    df_thr_val = df_thr_map[val_name]
    f1_series = f1_len(df_thr_val["acc_router"].to_numpy(), df_thr_val["len_mean"].to_numpy())
    best_i = int(np.argmax(f1_series))
    best_tau = float(df_thr_val["threshold"].iloc[best_i])
    print(f"[THRESH(new)][{val_name}] F1_len-best threshold={best_tau:.6f}")

    # 与 utility(len) 的 best F1_len 接近的阈值点（valid）
    close_i = int(np.argmin(np.abs(f1_series - best_f1_len_utl))) if best_f1_len_utl is not None else best_i
    close_tau = float(df_thr_val["threshold"].iloc[close_i])

    for sp in [val_name, test_name]:
        st = split_state[sp]
        choice = route_by_threshold(st["Pmat"], best_tau)
        acc = accuracy_from_choice(choice, st["Y"])
        routed_len = st["L_len"][np.arange(len(choice)), choice] + args.router_overhead_len
        len_st = latency_stats(routed_len)
        routed_ms = st["L_ms"][np.arange(len(choice)), choice] + args.router_overhead_ms
        lat_st = latency_stats(routed_ms)
        f1v = float(f1_len(np.array([acc]), np.array([len_st["mean"]]))[0])
        rows.append({
            "method": "threshold_new",
            "chosen_on": val_name,
            "threshold": best_tau,
            "split": sp,
            "acc_router": float(acc),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            # —— Length 统计
            "len_mean": float(len_st["mean"]), "len_p50": float(len_st["p50"]),
            "len_p90": float(len_st["p90"]), "len_p95": float(len_st["p95"]), "len_p99": float(len_st["p99"]),
            # —— Latency 统计
            "lat_mean": float(lat_st["mean"]), "lat_p50": float(lat_st["p50"]),
            "lat_p90": float(lat_st["p90"]), "lat_p95": float(lat_st["p95"]), "lat_p99": float(lat_st["p99"]),
            "F1_len": f1v,
        })

    # 在 valid 上输出“接近 utility(len) 最优 F1_len”的阈值点
    st = split_state[val_name]
    choice_c = route_by_threshold(st["Pmat"], close_tau)
    acc_c = accuracy_from_choice(choice_c, st["Y"])
    len_st_c = latency_stats(st["L_len"][np.arange(len(choice_c)), choice_c] + args.router_overhead_len)
    lat_st_c = latency_stats(st["L_ms"][np.arange(len(choice_c)), choice_c] + args.router_overhead_ms)
    f1_c = float(f1_len(np.array([acc_c]), np.array([len_st_c["mean"]]))[0])
    rows.append({
        "method": "threshold_new_close_to_utlF1",
        "chosen_on": val_name,
        "threshold": close_tau,
        "split": val_name,
        "acc_router": float(acc_c),
        "routed_to_weak_ratio": float((choice_c == 0).mean()),
        # —— Length 统计
        "len_mean": float(len_st_c["mean"]), "len_p50": float(len_st_c["p50"]),
        "len_p90": float(len_st_c["p90"]), "len_p95": float(len_st_c["p95"]), "len_p99": float(len_st_c["p99"]),
        # —— Latency 统计
        "lat_mean": float(lat_st_c["mean"]), "lat_p50": float(lat_st_c["p50"]),
        "lat_p90": float(lat_st_c["p90"]), "lat_p95": float(lat_st_c["p95"]), "lat_p99": float(lat_st_c["p99"]),
        "F1_len": f1_c,
        "note": "threshold point closest to utility(len) best F1_len on valid"
    })

    pd.DataFrame(rows).to_csv(out_dir / "tradeoff_summary_F1LENplusTHR.csv", index=False)

if __name__ == "__main__":
    main()
