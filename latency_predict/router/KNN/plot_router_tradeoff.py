#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
读取 scan_router_tradeoff.py 生成的 CSV，绘制多张图：
- 准确率 vs 平均延迟
- 准确率 vs p95 / p99 延迟
- 延迟 vs cost_per_ms（扫描代价）
- 准确率 vs cost_per_ms
并标注“全部弱 / 全部强”两个基线点

注意：本脚本用 matplotlib（不要 seaborn）；每个图单独一张。
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan_csv", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    # 可选过滤：固定某个 k 和 router_overhead_ms 画图（如果你扫了多个）
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--router_overhead_ms", type=float, default=None)
    return ap.parse_args()

def scatter_with_baselines(x, y, xlabel, ylabel, title, out_path, base_points=None, annotate=False):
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
    order = np.argsort(x)
    x, y = np.array(x)[order], np.array(y)[order]
    plt.figure()
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    args = get_args()
    df = pd.read_csv(args.scan_csv)

    # 过滤固定的 k 与 overhead（如果提供）
    if args.k is not None:
        df = df[df["k"] == args.k]
    if args.router_overhead_ms is not None:
        df = df[df["router_overhead_ms"] == args.router_overhead_ms]

    if df.empty:
        raise ValueError("过滤条件下数据为空，请检查 --k 与 --router_overhead_ms 是否匹配。")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 取基线（假定同一个 CSV 里各行相同，取首行即可）
    row0 = df.iloc[0]
    base_w_acc = row0["baseline_all_weak_acc"]
    base_s_acc = row0["baseline_all_strong_acc"]
    base_w_mean = row0["baseline_all_weak_lat_mean"]
    base_s_mean = row0["baseline_all_strong_lat_mean"]
    base_w_p95 = row0["baseline_all_weak_lat_p95"]
    base_s_p95 = row0["baseline_all_strong_lat_p95"]
    base_w_p99 = row0["baseline_all_weak_lat_p99"]
    base_s_p99 = row0["baseline_all_strong_lat_p99"]

    # 1) 准确率 vs 平均延迟
    scatter_with_baselines(
        x=df["lat_mean"], y=df["acc_router"],
        xlabel="Mean Latency (ms)", ylabel="Accuracy",
        title="Accuracy vs Mean Latency",
        out_path=out_dir / "acc_vs_mean.png",
        base_points={
            "all_weak": (base_w_mean, base_w_acc),
            "all_strong": (base_s_mean, base_s_acc),
        },
        annotate=True
    )

    # 2) 准确率 vs p95
    scatter_with_baselines(
        x=df["lat_p95"], y=df["acc_router"],
        xlabel="P95 Latency (ms)", ylabel="Accuracy",
        title="Accuracy vs P95 Latency",
        out_path=out_dir / "acc_vs_p95.png",
        base_points={
            "all_weak": (base_w_p95, base_w_acc),
            "all_strong": (base_s_p95, base_s_acc),
        },
        annotate=True
    )

    # 3) 准确率 vs p99
    scatter_with_baselines(
        x=df["lat_p99"], y=df["acc_router"],
        xlabel="P99 Latency (ms)", ylabel="Accuracy",
        title="Accuracy vs P99 Latency",
        out_path=out_dir / "acc_vs_p99.png",
        base_points={
            "all_weak": (base_w_p99, base_w_acc),
            "all_strong": (base_s_p99, base_s_acc),
        },
        annotate=True
    )

    # 4) 延迟 vs cost_per_ms（可看“代价权重”如何压延迟）
    lineplot(
        x=df["cost_per_ms"], y=df["lat_mean"],
        xlabel="cost_per_ms", ylabel="Mean Latency (ms)",
        title="Mean Latency vs cost_per_ms",
        out_path=out_dir / "mean_vs_cost.png"
    )
    lineplot(
        x=df["cost_per_ms"], y=df["lat_p95"],
        xlabel="cost_per_ms", ylabel="P95 Latency (ms)",
        title="P95 Latency vs cost_per_ms",
        out_path=out_dir / "p95_vs_cost.png"
    )
    lineplot(
        x=df["cost_per_ms"], y=df["lat_p99"],
        xlabel="cost_per_ms", ylabel="P99 Latency (ms)",
        title="P99 Latency vs cost_per_ms",
        out_path=out_dir / "p99_vs_cost.png"
    )

    # 5) 准确率 vs cost_per_ms（观察 trade-off）
    lineplot(
        x=df["cost_per_ms"], y=df["acc_router"],
        xlabel="cost_per_ms", ylabel="Accuracy",
        title="Accuracy vs cost_per_ms",
        out_path=out_dir / "acc_vs_cost.png"
    )

    print(f"[OK] plots saved to: {out_dir}")

if __name__ == "__main__":
    main()
