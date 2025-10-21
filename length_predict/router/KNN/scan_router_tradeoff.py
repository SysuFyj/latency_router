#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
扫描延迟感知路由（utility rule）的超参数，输出结果 CSV：
- 主要扫描 cost_per_ms（把延迟纳入打分）
- 可选一起扫描 k（近邻个数）与 router_overhead_ms（路由器自身开销）

依赖：
- 之前保存好的 work/emb_1k.npz（embed_texts.py 产物）
- 之前训练好的 work/knn_router.pkl（train_knn_router.py 产物）
"""

import argparse, pickle, json
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict

def latency_stats(latencies: np.ndarray) -> Dict[str, float]:
    def q(p): return float(np.percentile(latencies, p))
    return {"mean": float(latencies.mean()), "p50": q(50), "p90": q(90), "p95": q(95), "p99": q(99)}

def accuracy_from_routing(choose_weak: np.ndarray, weak_correct: np.ndarray, strong_correct: np.ndarray) -> float:
    weak_hit = (choose_weak & (weak_correct == 1))
    strong_hit = (~choose_weak & (strong_correct == 1))
    return float((weak_hit | strong_hit).mean())

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, default="./data/arceasy.npz", help="npz from embed_texts.py")
    ap.add_argument("--router_pkl", type=str, default="./work/knn_router.pkl", help="pkl from train_knn_router.py")
    ap.add_argument("--split", type=str, default="test")

    # 扫描网格
    ap.add_argument("--cost_ms_min", type=float, default=0.0000, help="cost_per_ms 最小值")
    ap.add_argument("--cost_ms_max", type=float, default=0.0004, help="cost_per_ms 最大值")
    ap.add_argument("--cost_ms_step", type=float, default=0.00001, help="cost_per_ms 步长")
    ap.add_argument("--k_list", type=str, default="",
                    help="可选：逗号分隔的 k 值列表。留空则使用 router_pkl 内的 k")
    ap.add_argument("--router_overhead_list", type=str, default="3.0",
                    help="可选：路由器自身开销(ms)列表，逗号分隔")

    ap.add_argument("--reward_correct", type=float, default=10,
                    help="答对的效用奖励 R_correct（通常保持 10）")

    ap.add_argument("--out_csv", type=str, default="work/scan_test.csv", help="扫描结果输出 CSV 路径")

    return ap.parse_args()

def main():
    args = get_args()

    dat = np.load(args.data_npz, allow_pickle=True)
    X = dat["embed"]
    y_w = dat["weak_correct"].astype(np.int8)
    y_s = dat["strong_correct"].astype(np.int8)
    lat_w = dat["latency_weak_ms"].astype(np.float32)
    lat_s = dat["latency_strong_ms"].astype(np.float32)
    split = dat["split"]

    mask = np.isin(split, ["test", "vali"])
    X_te = X[mask]; y_w_te = y_w[mask]; y_s_te = y_s[mask]
    lat_w_te = lat_w[mask]; lat_s_te = lat_s[mask]

    have_latency = ((lat_w_te >= 0).all() and (lat_s_te >= 0).all())
    if not have_latency:
        raise ValueError("latency_weak_ms / latency_strong_ms 含有 -1，无法进行延迟相关扫描。")

    # 基线（全部弱 / 全部强）
    baseline_all_weak_acc = float((y_w_te == 1).mean())
    baseline_all_strong_acc = float((y_s_te == 1).mean())
    baseline_all_weak_lat = latency_stats(lat_w_te)
    baseline_all_strong_lat = latency_stats(lat_s_te)

    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    knn = payload["knn"]; X_tr = payload["X_train"]
    yw_tr = payload["y_train_weak"]; ys_tr = payload["y_train_strong"]
    k_default = int(payload["k"])

    # 解析列表
    cost_list = np.round(np.arange(args.cost_ms_min, args.cost_ms_max + 1e-12, args.cost_ms_step),10).tolist()
    overhead_list = [float(x.strip()) for x in args.router_overhead_list.split(",") if x.strip()]
    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()] if args.k_list.strip() else [k_default]

    rows = []
    for kk in k_list:
        # 近邻索引
        kk = min(kk, len(X_tr))
        dists, idxs = knn.kneighbors(X_te, n_neighbors=kk)
        Pw = np.mean(yw_tr[idxs], axis=1)
        Ps = np.mean(ys_tr[idxs], axis=1)

        for overhead in overhead_list:
            for c in cost_list:
                # 效用打分
                Uw = args.reward_correct * Pw - c * (lat_w_te + overhead)
                Us = args.reward_correct * Ps - c * (lat_s_te + overhead)

                choose_weak = (Uw > Us)

                acc_router = accuracy_from_routing(choose_weak, y_w_te, y_s_te)
                routed_latency = np.where(choose_weak, lat_w_te, lat_s_te) + overhead
                lat_summary = latency_stats(routed_latency)

                rows.append({
                    "split": args.split,
                    "k": kk,
                    "router_overhead_ms": overhead,
                    "cost_per_ms": c,
                    "reward_correct": args.reward_correct,
                    "routed_to_weak_ratio": float(choose_weak.mean()),
                    "acc_router": acc_router,
                    "lat_mean": lat_summary["mean"],
                    "lat_p50": lat_summary["p50"],
                    "lat_p90": lat_summary["p90"],
                    "lat_p95": lat_summary["p95"],
                    "lat_p99": lat_summary["p99"],
                    "baseline_all_weak_acc": baseline_all_weak_acc,
                    "baseline_all_strong_acc": baseline_all_strong_acc,
                    "baseline_all_weak_lat_mean": baseline_all_weak_lat["mean"],
                    "baseline_all_strong_lat_mean": baseline_all_strong_lat["mean"],
                    "baseline_all_weak_lat_p95": baseline_all_weak_lat["p95"],
                    "baseline_all_strong_lat_p95": baseline_all_strong_lat["p95"],
                    "baseline_all_weak_lat_p99": baseline_all_weak_lat["p99"],
                    "baseline_all_strong_lat_p99": baseline_all_strong_lat["p99"],
                })

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] saved scan results to {args.out_csv}")
    with pd.option_context("display.max_columns", 999):
        print(df.head(10))

if __name__ == "__main__":
    main()
