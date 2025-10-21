#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
方法 2.1：在验证集上用“理想点最近”（Acc↑、Latency↓ 同时最好）选择 cost_per_ms，
再把该 cost 在测试集上评估；写出 summary CSV。

其余扫描与出图逻辑与原脚本一致。
"""

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_utils import load_and_concat, get_split
from metrics import accuracy_from_choice, latency_stats, route_by_rule
from latency_predictor import load_latency_predictor, predict_latencies_ms

# ---------------- plotting ----------------
def scatter_with_baselines(x, y, xlabel, ylabel, title, out_path, base_points=None, annotate=True):
    plt.figure()
    plt.scatter(x, y)
    if base_points:
        for name, (bx, by) in base_points.items():
            plt.scatter([bx], [by], marker="x")
            if annotate:
                plt.annotate(name, (bx, by))
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.grid(True); plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()

def lineplot(x, y, xlabel, ylabel, title, out_path):
    order = np.argsort(np.array(x))
    xx = np.array(x)[order]; yy = np.array(y)[order]
    plt.figure()
    plt.plot(xx, yy)
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.grid(True); plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()

def dual_x_cost_acc_latency(x, acc, mean_lat, xlabel, title, out_path):
    x = np.asarray(x); acc = np.asarray(acc); mean_lat = np.asarray(mean_lat)
    order = np.argsort(x)
    x, acc, mean_lat = x[order], acc[order], mean_lat[order]
    fig, ax1 = plt.subplots()
    l1, = ax1.plot(x, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel(xlabel); ax1.set_ylabel("Accuracy")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2 = ax1.twinx()
    l2, = ax2.plot(x, mean_lat, linestyle="--", marker="s", linewidth=1.8, label="Mean Latency (ms)")
    ax2.set_ylabel("Mean Latency (ms)"); ax2.invert_yaxis()
    ax1.legend([l1,l2], ["Accuracy","Mean Latency (ms)"], loc="best")
    plt.title(title); fig.tight_layout(); plt.savefig(out_path, dpi=200); plt.close(fig)

# --------------- helpers ------------------
def routed_ratio_utility(Pmat: np.ndarray, L: np.ndarray, R: float, overhead: float, c: float) -> float:
    choice, _ = route_by_rule(Pmat, L, rule="utility",
                              reward_correct=R, cost_per_ms=c, overhead_ms=overhead)
    return float((choice == 0).mean())

def find_cost_edges_utility(Pmat: np.ndarray, L: np.ndarray, R: float, overhead: float,
                            target_lo=0.0, target_hi=1.0, tol=1e-3) -> Tuple[float, float, float, float]:
    def ratio(c): return routed_ratio_utility(Pmat, L, R, overhead, c)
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

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True, help="逗号分隔 npz")
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--splits", type=str, default="valid,test")
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    ap.add_argument("--reward_correct", type=float, default=1.0)
    ap.add_argument("--edge_tol", type=float, default=1e-3)
    ap.add_argument("--max_points", type=int, default=25)
    ap.add_argument("--latency_predictor_pkl", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    return ap.parse_args()

def scan_utility(split_name: str, Pmat: np.ndarray, Y: np.ndarray, L: np.ndarray,
                 R: float, overhead: float, edge_tol: float, max_points: int, out_dir: Path) -> pd.DataFrame:
    c_lo, r_lo, c_hi, r_hi = find_cost_edges_utility(Pmat, L, R, overhead, 0.0, 1.0, tol=edge_tol)
    if c_hi <= c_lo: c_hi = c_lo * 10 if c_lo > 0 else 1.0
    grid = np.geomspace(max(1e-12,c_lo), max(1e-12,c_hi), num=max_points).tolist() if c_lo>0 and c_hi>0 \
           else np.linspace(c_lo, c_hi, num=max_points).tolist()
    rows = []
    for c in grid:
        choice, _ = route_by_rule(Pmat, L, rule="utility",
                                  reward_correct=R, cost_per_ms=c, overhead_ms=overhead)
        acc = accuracy_from_choice(choice, Y)
        routed_L = L[np.arange(len(L)), choice] + overhead
        stats = latency_stats(routed_L)
        rows.append({
            "split": split_name, "rule": "utility",
            "cost_per_ms": float(c),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            "acc_router": acc,
            "lat_mean": stats["mean"], "lat_p50": stats["p50"],
            "lat_p90": stats["p90"], "lat_p95": stats["p95"], "lat_p99": stats["p99"],
            "edge_c_lo": float(c_lo), "edge_r_lo": float(r_lo),
            "edge_c_hi": float(c_hi), "edge_r_hi": float(r_hi),
        })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["routed_to_weak_ratio"], keep="first")
    df.to_csv(out_dir / f"utility_scan_{split_name}.csv", index=False)
    dual_x_cost_acc_latency(df["cost_per_ms"], df["acc_router"], df["lat_mean"],
                            "cost_per_ms", f"[{split_name}] UTL: Accuracy & Mean Latency vs cost_per_ms",
                            out_dir / f"utl_acc_latency_vs_cost_{split_name}.png")
    return df

# ---- trade-off selection: Method 2.1 (Ideal point) ----
def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float); rng = x.max() - x.min()
    return (x - x.min()) / (rng + 1e-12)

def pick_cost_ideal(df: pd.DataFrame) -> Tuple[float, int]:
    acc = df["acc_router"].to_numpy()
    lat = df["lat_mean"].to_numpy()
    acc_n = _normalize_01(acc)                 # ↑好
    lat_up = _normalize_01(lat.max() - lat)    # ↑好（低延迟→高好度）
    d = np.sqrt((1.0 - acc_n)**2 + (1.0 - lat_up)**2)
    idx = int(np.argmin(d))
    return float(df["cost_per_ms"].iloc[idx]), idx

def eval_at_cost(Pmat: np.ndarray, Y: np.ndarray, L: np.ndarray,
                 R: float, overhead: float, c: float) -> Tuple[float, Dict[str, float], float]:
    choice, _ = route_by_rule(Pmat, L, rule="utility",
                              reward_correct=R, cost_per_ms=c, overhead_ms=overhead)
    acc = accuracy_from_choice(choice, Y)
    routed_L = L[np.arange(len(L)), choice] + overhead
    stats = latency_stats(routed_L)
    r_weak = float((choice == 0).mean())
    return acc, stats, r_weak

def main():
    args = parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    router = payload["router"]

    predictor = load_latency_predictor(args.latency_predictor_pkl) if args.latency_predictor_pkl else None

    split_state = {}; df_utl_map = {}
    for sp in splits:
        sub = out_dir / sp; sub.mkdir(parents=True, exist_ok=True)
        X, Y, L = get_split(dat, sp)
        if predictor is not None: L = predict_latencies_ms(predictor, X)
        Pmat = router.predict_proba(X)
        df_utl = scan_utility(sp, Pmat, Y, L,
                              R=args.reward_correct, overhead=args.router_overhead_ms,
                              edge_tol=args.edge_tol, max_points=args.max_points, out_dir=sub)
        split_state[sp] = {"Pmat": Pmat, "Y": Y, "L": L}
        df_utl_map[sp] = df_utl
        print(f"[{sp}] utility scanned {len(df_utl)} pts.")

    val_name = "valid" if "valid" in df_utl_map else ("val" if "val" in df_utl_map else None)
    test_name = "test" if "test" in df_utl_map else None
    if val_name is None or test_name is None:
        raise ValueError("需要 splits 中同时包含 valid/val 与 test")

    # --- 在验证集上选 cost（方法 2.1） ---
    best_cost, best_idx = pick_cost_ideal(df_utl_map[val_name])
    print(f"[IDEAL] picked on {val_name}: cost_per_ms={best_cost:.8g}")

    # --- 用该 cost 在 valid/test 上评估 ---
    rows = []
    for sp in [val_name, test_name]:
        P, Y, L = split_state[sp]["Pmat"], split_state[sp]["Y"], split_state[sp]["L"]
        acc, st, rweak = eval_at_cost(P, Y, L, args.reward_correct, args.router_overhead_ms, best_cost)
        rows.append({
            "method": "ideal_point",
            "chosen_on": val_name,
            "cost_per_ms": best_cost,
            "split": sp,
            "acc_router": float(acc),
            "routed_to_weak_ratio": float(rweak),
            "lat_mean": float(st["mean"]), "lat_p50": float(st["p50"]),
            "lat_p90": float(st["p90"]), "lat_p95": float(st["p95"]), "lat_p99": float(st["p99"]),
        })
        print(f"[IDEAL][{sp}] acc={acc:.4f}, mean={st['mean']:.1f}ms, p95={st['p95']:.1f}ms, weak%={100*rweak:.1f}%")

    pd.DataFrame(rows).to_csv(out_dir / "tradeoff_summary_IDEAL.csv", index=False)

if __name__ == "__main__":
    main()
