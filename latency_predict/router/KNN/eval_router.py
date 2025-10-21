#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, pickle, json
import numpy as np
from pathlib import Path

def latency_stats(latencies: np.ndarray) -> dict:
    def q(p): return float(np.percentile(latencies, p))
    return {"mean": float(latencies.mean()), "p50": q(50), "p90": q(90), "p95": q(95), "p99": q(99)}

def accuracy_from_routing(choose_weak: np.ndarray, weak_correct: np.ndarray, strong_correct: np.ndarray) -> float:
    weak_hit = (choose_weak & (weak_correct == 1))
    strong_hit = (~choose_weak & (strong_correct == 1))
    return float((weak_hit | strong_hit).mean())

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True)
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--split", type=str, default="test", choices=["valid","test"])

    # 路由规则
    ap.add_argument("--router_rule", type=str, default="utility", choices=["utility","threshold"])
    ap.add_argument("--threshold", type=float, default=0.5, help="threshold rule: route to weak if Pw > threshold")

    # 效用参数
    ap.add_argument("--reward_correct", type=float, default=1.0, help="R_correct in utility")
    ap.add_argument("--cost_per_ms", type=float, default=0.002, help="C_ms in utility (e.g., 0.002 means 0.002 utility per ms)")
    ap.add_argument("--router_overhead_ms", type=float, default=3.0, help="embedding+kNN overhead per query")

    ap.add_argument("--out_report", type=str, required=True)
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

    mask = (split == args.split)
    X_te = X[mask]; y_w_te = y_w[mask]; y_s_te = y_s[mask]
    lat_w_te = lat_w[mask]; lat_s_te = lat_s[mask]

    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    knn = payload["knn"]; X_tr = payload["X_train"]
    yw_tr = payload["y_train_weak"]; ys_tr = payload["y_train_strong"]
    k = payload["k"]

    # 估计 Pw, Ps：各自用邻域均值
    dists, idxs = knn.kneighbors(X_te, n_neighbors=k)
    Pw = np.mean(yw_tr[idxs], axis=1)   # (N,)
    Ps = np.mean(ys_tr[idxs], axis=1)   # (N,)

    # 路由决策
    if args.router_rule == "threshold":
        choose_weak = (Pw > args.threshold)
        router_kind = f"threshold(Pw>{args.threshold})"
    else:
        # 效用路由
        R = args.reward_correct
        C = args.cost_per_ms
        Lr = args.router_overhead_ms

        Uw = R * Pw - C * (lat_w_te + Lr)
        Us = R * Ps - C * (lat_s_te + Lr)
        choose_weak = (Uw > Us)
        router_kind = f"utility(R={R},C_ms={C},overhead={Lr})"

    # 统计准确率
    acc_router = accuracy_from_routing(choose_weak, y_w_te, y_s_te)
    acc_all_weak = float((y_w_te == 1).mean())
    acc_all_strong = float((y_s_te == 1).mean())

    # 延迟（含路由开销）
    have_latency = ((lat_w_te >= 0).all() and (lat_s_te >= 0).all())
    latency_router = {}
    latency_allw = {}
    latency_alls = {}
    frac_weak = float(choose_weak.mean())

    if have_latency:
        routed_latency = np.where(choose_weak, lat_w_te, lat_s_te) + args.router_overhead_ms
        latency_router = latency_stats(routed_latency)
        latency_allw = latency_stats(lat_w_te + args.router_overhead_ms)
        latency_alls = latency_stats(lat_s_te + args.router_overhead_ms)

    report = {
        "split": args.split,
        "k": k,
        "router_rule": router_kind,
        "routed_to_weak_ratio": frac_weak,
        "accuracy": {
            "router": acc_router,
            "all_weak": acc_all_weak,
            "all_strong": acc_all_strong
        },
        "latency_router_ms": latency_router,
        "latency_all_weak_ms": latency_allw,
        "latency_all_strong_ms": latency_alls
    }

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
