#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare latency between weak and strong models (per-sample).

Expected npz fields:
    latency_weak_ms   : array-like, latency (ms) for weak model
    latency_strong_ms : array-like, latency (ms) for strong model
    (optionally) q_id : array of sample IDs

Usage:
    python compare_latency_npz.py --npz gsm.npz --out_dir ./plots
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to .npz file containing latency data.")
    ap.add_argument("--out_dir", default="plots", help="Directory to save figures.")
    ap.add_argument("--dpi", type=int, default=140, help="Figure DPI.")
    ap.add_argument("--show", action="store_true", help="Show plot interactively.")
    return ap.parse_args()
def binned_scatter(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
    dpi: int,
    bins: int = 20,
    min_per_bin: int = 5,
    quantile_bins: bool = True,
):
    """
    将 (x, y) 分箱后绘制散点：每箱的 x-均值 vs y-均值（y 为 {0,1} 时即箱内准确率）。
    点半径 ~ 样本数，另画一条连线表示趋势。
    """
    mask = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[mask], dtype=float)
    y = np.asarray(y[mask], dtype=float)
    if x.size == 0:
        print(f"[skip] No valid data for {title}")
        return

    # 计算分箱边界
    if quantile_bins:
        edges = np.quantile(x, np.linspace(0, 1, bins + 1))
        edges = np.unique(edges)  # 防止大量重复值导致空箱
        if len(edges) <= 2:
            # 回退：范围等距
            qmin, qmax = float(np.min(x)), float(np.max(x))
            edges = np.linspace(qmin, qmax, bins + 1)
    else:
        xmin, xmax = float(np.min(x)), float(np.max(x))
        edges = np.linspace(xmin, xmax, bins + 1)

    # 分箱
    idx = np.digitize(x, edges, right=False)  # bin ∈ [1, len(edges)-1]
    xs, ys, ns = [], [], []
    for b in range(1, len(edges)):
        sel = (idx == b)
        if not np.any(sel):
            continue
        if sel.sum() < min_per_bin:
            continue
        xs.append(float(np.mean(x[sel])))
        ys.append(float(np.mean(y[sel])))
        ns.append(int(sel.sum()))

    if len(xs) == 0:
        print(f"[skip] All bins under min_per_bin for {title}")
        return

    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    ns = np.array(ns, dtype=int)

    # 画图
    plt.figure()
    # 点大小按箱内样本数线性放大（可按需调整系数）
    sizes = 20 + 2.0 * (ns - ns.min()) if ns.size > 0 else 30
    plt.scatter(xs, ys, s=sizes, alpha=0.8)
    # 趋势线
    order = np.argsort(xs)
    plt.plot(xs[order], ys[order], linewidth=1.5, alpha=0.8)
    # 计算整体皮尔逊相关（基于原始点，而非箱均值）
    if x.size >= 2:
        r = np.corrcoef(x, y)[0, 1]
        plt.title(f"{title}\nPearson r (raw) = {r:.3f}")
    else:
        plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    ensure_out_dir(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[saved] {save_path} (bins_kept={len(xs)}, total={len(x)})")

def scatter_with_fit(x, y, xlabel, ylabel, title, save_path, dpi):
    mask = np.isfinite(x) & np.isfinite(y)
    x_ = x[mask]
    y_ = y[mask]
    if len(x_) == 0:
        print("[skip] no valid data points.")
        return
    plt.figure()
    plt.scatter(x_, y_, alpha=0.6)
    if len(x_) >= 2:
        k, b = np.polyfit(x_, y_, 1)
        xs = np.linspace(min(x_), max(x_), 100)
        ys = k * xs + b
        plt.plot(xs, ys, color="red", label=f"y ≈ {k:.3g}x + {b:.3g}")
        plt.legend()
        print(f"Fit line: y ≈ {k:.3f}x + {b:.3f}")
    corr = np.corrcoef(x_, y_)[0, 1]
    plt.title(f"{title}\nPearson r = {corr:.3f}")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[saved] {save_path}")
    return corr

def main():
    args = parse_args()
    if not os.path.exists(args.npz):
        raise FileNotFoundError(f"NPZ not found: {args.npz}")

    data = np.load(args.npz)
    if "latency_weak_ms" not in data or "latency_strong_ms" not in data:
        raise KeyError("npz must contain 'latency_weak_ms' and 'latency_strong_ms' fields.")

    weak = np.array(data["latency_weak_ms"], dtype=float)
    strong = np.array(data["latency_strong_ms"], dtype=float)
    n = min(len(weak), len(strong))

    # ==== 去掉 weak 最高 1% 离群值 ====
    threshold = np.nanpercentile(weak, 99)
    mask = weak <= threshold
    weak = weak[mask]
    strong = strong[mask]
    print(f"Filtered out top 5% weak latencies (threshold = {threshold:.2f} ms).")
    print(f"Remaining samples: {len(weak)}")

    # ==== 统计分析 ====
    corr = np.corrcoef(weak, strong)[0, 1]
    print(f"Pearson correlation = {corr:.4f}")

    avg_weak = np.nanmean(weak)
    avg_strong = np.nanmean(strong)
    print(f"Mean weak latency  = {avg_weak:.2f} ms")
    print(f"Mean strong latency= {avg_strong:.2f} ms")
    print(f"Strong/Weak ratio  = {avg_strong / avg_weak:.3f}x")

    # ==== 可视化 ====
    save_path = os.path.join(args.out_dir, "latency_strong_vs_weak.png")
    scatter_with_fit(
        weak, strong,
        xlabel="Weak model latency (ms)",
        ylabel="Strong model latency (ms)",
        title="Strong vs Weak model latency (filtered top 5%)",
        save_path=save_path,
        dpi=args.dpi
    )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
