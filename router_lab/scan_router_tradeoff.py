#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
扫描延迟感知路由（utility rule）在不同 cost_per_ms 下的准确率/延迟权衡，
并基于已训练好的 best_router.pkl（训练阶段未引入延迟）进行评估。
同时输出图表（matplotlib）。

输入数据为“合并格式” npz（可多个，逗号分隔）：包含字段
['embed', 'weak_correct', 'strong_correct', 'latency_weak_ms', 'latency_strong_ms', 'split']

输出：
- CSV：每个 split 的扫描结果（多行）
- 图：acc vs mean/p95/p99；latency vs cost；acc vs cost
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 从你的框架中导入工具 ---
# 确保本脚本与这些模块在同一目录层级（或自行调整 import 路径）
from data_utils import load_and_concat, get_split
from metrics import accuracy_from_choice, latency_stats, route_by_rule

# ------------------------------
# 解析参数
# ------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True,
                    help="逗号分隔的 npz 路径，例如: data/arc.npz,data/gsm.npz")
    ap.add_argument("--router_pkl", type=str, required=True,
                    help="train.py 产物 best_router.pkl")

    # 扫描区间（只做 utility 路由）
    ap.add_argument("--cost_ms_min", type=float, required=True, help="cost_per_ms 最小值")
    ap.add_argument("--cost_ms_max", type=float, required=True, help="cost_per_ms 最大值")
    ap.add_argument("--cost_ms_step", type=float, required=True, help="cost_per_ms 步长")
    ap.add_argument("--router_overhead_ms", type=float, default=3.0, help="路由器自身开销 (ms)")
    ap.add_argument("--reward_correct", type=float, default=1.0, help="答对的效用奖励 R")
    ap.add_argument("--latency_predictor_pkl", type=str, default="",
                    help="可选：延迟预测器 pkl，若提供则扫描时使用预测延迟")
    ap.add_argument("--splits", type=str, default="valid,test",
                    help="逗号分隔：valid/val/test，默认 valid,test")
    ap.add_argument("--out_csv", type=str, required=True, help="扫描结果 CSV 输出路径")
    ap.add_argument("--out_dir", type=str, required=True, help="图表输出目录")
    return ap.parse_args()


# ------------------------------
# 绘图工具
# ------------------------------
def scatter_with_baselines(x, y, xlabel, ylabel, title, out_path, base_points=None, annotate=True):
    plt.figure()
    plt.scatter(x, y)
    if base_points:
        for name, (bx, by) in base_points.items():
            plt.scatter([bx], [by], marker="x")
            if annotate:
                plt.annotate(name, (bx, by))
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def lineplot(x, y, xlabel, ylabel, title, out_path):
    order = np.argsort(np.array(x))
    x = np.array(x)[order]
    y = np.array(y)[order]
    plt.figure()
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def dual_cost_acc_latency_plot(cost, acc, mean_lat, title, out_path):
    cost = np.array(cost)
    acc = np.array(acc)
    mean_lat = np.array(mean_lat)
    order = np.argsort(cost)
    cost, acc, mean_lat = cost[order], acc[order], mean_lat[order]

    fig, ax1 = plt.subplots()
    # 左轴：Accuracy
    l1, = ax1.plot(cost, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel("cost_per_ms")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    # 右轴：Mean Latency（倒置轴）
    ax2 = ax1.twinx()
    l2, = ax2.plot(cost, mean_lat, linestyle="--", marker="s", linewidth=1.8, label="Mean Latency (ms)")
    ax2.set_ylabel("Mean Latency (ms)")
    ax2.invert_yaxis()  # 关键：把 latency 轴反过来

    # 合并图例
    lines = [l1, l2]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")

    plt.title(title)
    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

# ------------------------------
# 主流程
# ------------------------------
def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    Path(Path(args.out_csv).parent).mkdir(parents=True, exist_ok=True)

    # 读数据（合并多个 npz）
    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # 读训练好的最佳路由器（训练阶段仅用准确率选出来的 best）
    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    router = payload["router"]

    # 构造 cost_per_ms 扫描列表
    cost_list = np.round(
        np.arange(args.cost_ms_min, args.cost_ms_max + 1e-12, args.cost_ms_step),
        10
    ).tolist()

    rows: List[Dict] = []
    predictor = None
    if args.latency_predictor_pkl:
        predictor = load_latency_predictor(args.latency_predictor_pkl)
    for split_name in splits:
        # 取该 split 的 X(emb), Y(weak/strong 0-1), L(weak/strong ms)
        X, Y, L = get_split(dat, split_name)
        if predictor is not None:
            L = predict_latencies_ms(predictor, X)  
        # 先做两条 baseline：all_weak / all_strong
        acc_all_w = float(Y[:, 0].mean())
        acc_all_s = float(Y[:, 1].mean())
        lat_all_w = latency_stats(L[:, 0] + args.router_overhead_ms)
        lat_all_s = latency_stats(L[:, 1] + args.router_overhead_ms)

        # 用训练好的 router 预测成功“概率矩阵” (N,2) —— 不涉及延迟
        Pmat = router.predict_proba(X)

        for c in cost_list:
            # 仅在“最终路由选择”时使用效用路由打分（R*P - C*(L + overhead)）
            choice, _ = route_by_rule(
                Pmat, L, rule="utility",
                reward_correct=args.reward_correct,
                cost_per_ms=c,
                overhead_ms=args.router_overhead_ms
            )

            # 统计准确率与延迟
            acc_router = accuracy_from_choice(choice, Y)
            routed_latency = L[np.arange(len(L)), choice] + args.router_overhead_ms
            lat_summary = latency_stats(routed_latency)

            rows.append({
                "split": split_name,
                "cost_per_ms": c,
                "router_overhead_ms": args.router_overhead_ms,
                "reward_correct": args.reward_correct,
                "routed_to_weak_ratio": float((choice == 0).mean()),

                "acc_router": acc_router,
                "lat_mean": lat_summary["mean"],
                "lat_p50": lat_summary["p50"],
                "lat_p90": lat_summary["p90"],
                "lat_p95": lat_summary["p95"],
                "lat_p99": lat_summary["p99"],

                "baseline_all_weak_acc": acc_all_w,
                "baseline_all_strong_acc": acc_all_s,
                "baseline_all_weak_lat_mean": lat_all_w["mean"],
                "baseline_all_strong_lat_mean": lat_all_s["mean"],
                "baseline_all_weak_lat_p95": lat_all_w["p95"],
                "baseline_all_strong_lat_p95": lat_all_s["p95"],
                "baseline_all_weak_lat_p99": lat_all_w["p99"],
                "baseline_all_strong_lat_p99": lat_all_s["p99"],
            })

    # 保存 CSV
    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] saved scan results to {args.out_csv}")

    # ------- 画图：按 split 分组，各画一套 -------
    for split_name, g in df.groupby("split"):
        subdir = Path(args.out_dir) / split_name
        subdir.mkdir(parents=True, exist_ok=True)

        # 取基线（同组内任意行的基线即相同）
        r0 = g.iloc[0]
        base_points_mean = {
            "all_weak": (r0["baseline_all_weak_lat_mean"], r0["baseline_all_weak_acc"]),
            "all_strong": (r0["baseline_all_strong_lat_mean"], r0["baseline_all_strong_acc"]),
        }
        base_points_p95 = {
            "all_weak": (r0["baseline_all_weak_lat_p95"], r0["baseline_all_weak_acc"]),
            "all_strong": (r0["baseline_all_strong_lat_p95"], r0["baseline_all_strong_acc"]),
        }
        base_points_p99 = {
            "all_weak": (r0["baseline_all_weak_lat_p99"], r0["baseline_all_weak_acc"]),
            "all_strong": (r0["baseline_all_strong_lat_p99"], r0["baseline_all_strong_acc"]),
        }

        # 1) Accuracy vs Mean Latency
        scatter_with_baselines(
            x=g["lat_mean"], y=g["acc_router"],
            xlabel="Mean Latency (ms)", ylabel="Accuracy",
            title=f"[{split_name}] Accuracy vs Mean Latency",
            out_path=subdir / "acc_vs_mean.png",
            base_points=base_points_mean, annotate=True
        )

        # 2) Accuracy vs P95
        scatter_with_baselines(
            x=g["lat_p95"], y=g["acc_router"],
            xlabel="P95 Latency (ms)", ylabel="Accuracy",
            title=f"[{split_name}] Accuracy vs P95 Latency",
            out_path=subdir / "acc_vs_p95.png",
            base_points=base_points_p95, annotate=True
        )

        # 3) Accuracy vs P99
        scatter_with_baselines(
            x=g["lat_p99"], y=g["acc_router"],
            xlabel="P99 Latency (ms)", ylabel="Accuracy",
            title=f"[{split_name}] Accuracy vs P99 Latency",
            out_path=subdir / "acc_vs_p99.png",
            base_points=base_points_p99, annotate=True
        )
        # 4+5) cost vs (acc & mean latency) —— 单张图双轴 + latency 轴倒置
        dual_cost_acc_latency_plot(
            cost=g["cost_per_ms"],
            acc=g["acc_router"],
            mean_lat=g["lat_mean"],
            title=f"[{split_name}] Accuracy & Mean Latency vs cost_per_ms",
            out_path=subdir / "acc_latency_vs_cost.png",
        )

        # 4) Latency vs cost_per_ms
        lineplot(
            x=g["cost_per_ms"], y=g["lat_mean"],
            xlabel="cost_per_ms", ylabel="Mean Latency (ms)",
            title=f"[{split_name}] Mean Latency vs cost_per_ms",
            out_path=subdir / "mean_vs_cost.png"
        )
        lineplot(
            x=g["cost_per_ms"], y=g["lat_p95"],
            xlabel="cost_per_ms", ylabel="P95 Latency (ms)",
            title=f"[{split_name}] P95 Latency vs cost_per_ms",
            out_path=subdir / "p95_vs_cost.png"
        )
        lineplot(
            x=g["cost_per_ms"], y=g["lat_p99"],
            xlabel="cost_per_ms", ylabel="P99 Latency (ms)",
            title=f"[{split_name}] P99 Latency vs cost_per_ms",
            out_path=subdir / "p99_vs_cost.png"
        )

        # 5) Accuracy vs cost_per_ms
        lineplot(
            x=g["cost_per_ms"], y=g["acc_router"],
            xlabel="cost_per_ms", ylabel="Accuracy",
            title=f"[{split_name}] Accuracy vs cost_per_ms",
            out_path=subdir / "acc_vs_cost.png"
        )

    # 打印前几行预览
    with pd.option_context("display.max_columns", 999):
        print(df.head(10))


if __name__ == "__main__":
    main()
