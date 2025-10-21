#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_latency_vs_accuracy.py

从包含以下字段的 .npz 中绘图（至少需要以下 5 列；若含 weak_output/strong_output 也会使用）：
  text
  weak_correct           (0/1 或 bool)
  strong_correct         (0/1 或 bool)
  latency_weak_ms        (float, 毫秒)
  latency_strong_ms      (float, 毫秒)
  weak_output            (str，可选)
  strong_output          (str，可选)

输出：
  - scatter_weak.png
  - scatter_strong.png
  - scatter_combo.png
  - binned_accuracy_weak.png
  - binned_accuracy_strong.png
  - scatter_weak_trimmed.png
  - scatter_strong_trimmed.png
  - binned_accuracy_weak_trimmed.png
  - binned_accuracy_strong_trimmed.png
  - binned_scatter_len_weak_vs_weakacc.png
  - binned_scatter_len_strong_vs_weakacc.png
  - binned_scatter_len_strong_vs_strongacc.png
  （如需 trimmed 版本，可启用下方可选函数）

用法：
  python plot_latency_vs_accuracy.py --npz data.npz --out-dir ./plots --bins 15
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr  # pip install scipy


# -------------------- 参数 --------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="./plots")
    ap.add_argument("--bins", type=int, default=200, help="分箱数量（用于分箱准确率曲线）")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, help="x 轴延迟范围，如: --xlim 0 500")
    ap.add_argument("--seed", type=int, default=42, help="抖动随机种子")
    return ap.parse_args()


# -------------------- 数据加载 --------------------
def load_df(npz_path: str) -> pd.DataFrame:
    Z = np.load(npz_path, allow_pickle=True)

    # 如果没有对应字段，就用空字符串占位（长度视为 0）
    n = len(Z["text"])
    weak_output = Z["weak_output"] if "weak_output" in Z else np.array([""] * n, dtype=object)
    strong_output = Z["strong_output"] if "strong_output" in Z else np.array([""] * n, dtype=object)

    df = pd.DataFrame({
        "text": Z["text"],
        "weak_correct": Z["weak_correct"].astype(float),
        "strong_correct": Z["strong_correct"].astype(float),
        "latency_weak_ms": Z["latency_weak_ms"].astype(float),
        "latency_strong_ms": Z["latency_strong_ms"].astype(float),
        "weak_output": weak_output.astype(object),
        "strong_output": strong_output.astype(object),
    })
    # 清洗异常
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[
        "weak_correct", "strong_correct", "latency_weak_ms", "latency_strong_ms"
    ])
    return df


# -------------------- 工具函数 --------------------
def jitter(y, scale=0.04, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    return y + rng.normal(loc=0.0, scale=scale, size=len(y))


def trim_mask(values: np.ndarray, trim_pct: float = 0.1) -> np.ndarray:
    """
    对一维数组做“双侧截尾”：总计去除 trim_pct 异常值（默认 5%），
    左右各一半（2.5% / 2.5%）。返回保留样本的布尔掩码。
    """
    v = np.asarray(values, dtype=float)
    lo = 100 * (trim_pct / 2.0)
    hi = 100 * (1.0 - trim_pct / 2.0)
    q_lo, q_hi = np.nanpercentile(v, [lo, hi])
    return np.isfinite(v) & (v >= q_lo) & (v <= q_hi)


def corr_numbers(x: np.ndarray, y: np.ndarray):
    """
    返回 (pearson_r, pearson_p, spearman_ρ, spearman_p)；样本不足时返回 NaN。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan, np.nan, np.nan
    r_p, p_p = pearsonr(x[m], y[m])
    r_s, p_s = spearmanr(x[m], y[m])
    return float(r_p), float(p_p), float(r_s), float(p_s)


def str_length_array(series_or_array) -> np.ndarray:
    """把字符串转成长度（字符数）。空/NaN 记为 0。"""
    arr = np.asarray(series_or_array, dtype=object)
    out = np.fromiter((len(str(x)) if x is not None else 0 for x in arr),
                      dtype=np.int32, count=len(arr))
    return out.astype(float)  # 后续相关/分箱使用 float


# -------------------- 基础绘图 --------------------
def scatter_one(x, y, title, xlabel, ylabel, out_path, xlim=None, color=None):
    plt.figure()
    plt.scatter(x, y, s=12, alpha=0.35, edgecolors="none", c=color)
    plt.yticks([0, 1], ["wrong(0)", "correct(1)"])
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.15, 1.15)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def scatter_combo(df, out_path, xlim=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    y_w = jitter(df["weak_correct"].to_numpy(), 0.04, rng)
    y_s = jitter(df["strong_correct"].to_numpy(), 0.04, rng)

    plt.figure()
    plt.scatter(df["latency_weak_ms"], y_w, s=12, alpha=0.35, label="Weak", edgecolors="none")
    plt.scatter(df["latency_strong_ms"], y_s, s=12, alpha=0.35, label="Strong", edgecolors="none")
    plt.yticks([0, 1], ["wrong(0)", "correct(1)"])
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.15, 1.15)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel("Latency (ms)")
    plt.ylabel("accuracy(1/0)")
    plt.title("latency vs accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def scatter_trimmed(latency, correct, title_prefix, out_path, xlim=None, trim_pct=0.05, rng=None):
    """
    去除 latency 的双侧 trim_pct 后画散点，并把相关系数写进标题。
    """
    if rng is None:
        rng = np.random.default_rng(42)
    m = trim_mask(latency, trim_pct=trim_pct) & np.isfinite(correct)
    x = np.asarray(latency, float)[m]
    y = np.asarray(correct, float)[m]
    # 相关
    r_p, p_p, r_s, p_s = corr_numbers(x, y)
    # 抖动
    yj = y + rng.normal(0.0, 0.04, size=y.size)

    plt.figure()
    plt.scatter(x, yj, s=12, alpha=0.35, edgecolors="none")
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.15, 1.15)
    plt.yticks([0, 1], ["wrong(0)", "correct(1)"])
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel("Latency (ms)")
    plt.ylabel("accuracy(1/0)")
    plt.title(f"{title_prefix} (trim {int(trim_pct*100)}%) "
              f"Pearson r={r_p:.3f}, Spearman ρ={r_s:.3f}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()
    # 控制台也打印
    print(f"[{title_prefix}] trimmed n={len(x)} | Pearson r={r_p:.4f} (p={p_p:.2e}), "
          f"Spearman ρ={r_s:.4f} (p={p_s:.2e})")


# -------------------- 分箱曲线与分箱散点 --------------------
def binned_accuracy_curve(latencies, correct, bins=15):
    """
    对 (x, correct∈{0,1}) 做分箱，返回：
      bin_centers, acc (每箱均值), count
    使用分位数边界（抗长尾）。
    """
    x = np.asarray(latencies, dtype=float)
    y = np.asarray(correct, dtype=float)
    # 分位数边界
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    # 去除可能重复的边界
    edges = np.unique(edges)
    if len(edges) < 3:  # 太少不画
        return None, None, None

    idx = np.digitize(x, edges, right=True) - 1
    idx = np.clip(idx, 0, len(edges) - 2)

    acc, cnt, centers = [], [], []
    for b in range(len(edges) - 1):
        m = (idx == b)
        if m.any():
            acc.append(y[m].mean())
            cnt.append(m.sum())
            centers.append(0.5 * (edges[b] + edges[b + 1]))
    return np.array(centers), np.array(acc), np.array(cnt)


def plot_binned_single(latencies, correct, out_path, bins=15, xlim=None, title_prefix=""):
    """
    单模型分箱准确率曲线
    """
    x, y, n = binned_accuracy_curve(latencies, correct, bins=bins)
    if x is None:
        print(f"[WARN] Not enough distinct bins to plot for {title_prefix}.")
        return
    plt.figure()
    plt.plot(x, y, marker="o", linewidth=1.8)
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel("Latency (ms)")
    plt.ylabel("binned accuracy")
    plt.title(f"{title_prefix} binned accuracy vs latency (bins={len(x)})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_binned(latencies_w, correct_w, latencies_s, correct_s, out_path, bins=15, xlim=None):
    xw, yw, nw = binned_accuracy_curve(latencies_w, correct_w, bins=bins)
    xs, ys, ns = binned_accuracy_curve(latencies_s, correct_s, bins=bins)

    plt.figure()
    if xw is not None:
        plt.plot(xw, yw, marker="o", label=f"Weak (bins={len(xw)})", linewidth=1.8)
    if xs is not None:
        plt.plot(xs, ys, marker="s", label=f"Strong (bins={len(xs)})", linewidth=1.8)
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel("Latency (ms)")
    plt.ylabel("binned accuracy")
    plt.title("binned accuracy vs Latency (ms)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_binned_scatter(xvals, correct, out_path, bins=15, xlim=None, title_prefix=""):
    """
    分箱后，用散点图画 (bin_center, bin_accuracy)。
    """
    bx, by, bn = binned_accuracy_curve(xvals, correct, bins=bins)
    if bx is None:
        print(f"[WARN] Not enough distinct bins to plot for {title_prefix}.")
        return

    # 相关系数（整体 x 与 y 的相关，便于快速评估）
    r_p, p_p, r_s, p_s = corr_numbers(xvals, correct)

    plt.figure()
    plt.scatter(bx, by, s=28, alpha=0.9, edgecolors="none")
    if xlim is not None:
        plt.xlim(xlim)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlabel("Output length (chars)")
    plt.ylabel("binned accuracy")
    plt.title(f"{title_prefix} (bins={len(bx)})  "
              f"Pearson r={r_p:.3f}, Spearman ρ={r_s:.3f}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

    print(f"[{title_prefix}] bins={len(bx)} | Pearson r={r_p:.4f} (p={p_p:.2e}), "
          f"Spearman ρ={r_s:.4f} (p={p_s:.2e})")


# 可选：做“长度 trimmed”版本（极端超长输出截尾）
def plot_binned_scatter_trimmed(xvals, correct, out_path, bins=15, xlim=None,
                                title_prefix="", trim_pct=0.05):
    m = trim_mask(xvals, trim_pct=trim_pct) & np.isfinite(correct)
    return plot_binned_scatter(
        xvals[m], correct[m], out_path, bins=bins, xlim=xlim,
        title_prefix=f"{title_prefix} (trim {int(trim_pct*100)}%)"
    )


# -------------------- 主流程 --------------------
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = load_df(args.npz)

    # 抖动散点：弱
    y_w = jitter(df["weak_correct"].to_numpy(), 0.04, rng)
    scatter_one(
        x=df["latency_weak_ms"], y=y_w,
        title="弱模型：延迟 vs 正确性（抖动散点）",
        xlabel="Latency (ms)", ylabel="是否答对 (0/1)",
        out_path=out_dir / "scatter_weak.png", xlim=args.xlim
    )
    # 抖动散点：强
    y_s = jitter(df["strong_correct"].to_numpy(), 0.04, rng)
    scatter_one(
        x=df["latency_strong_ms"], y=y_s,
        title="强模型：延迟 vs 正确性（抖动散点）",
        xlabel="Latency (ms)", ylabel="是否答对 (0/1)",
        out_path=out_dir / "scatter_strong.png", xlim=args.xlim
    )
    # 叠加散点
    scatter_combo(df, out_dir / "scatter_combo.png", xlim=args.xlim, rng=rng)

    # 分箱准确率曲线：分别输出弱/强两张图
    plot_binned_single(
        latencies=df["latency_weak_ms"].to_numpy(),
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "binned_accuracy_weak.png",
        bins=args.bins, xlim=args.xlim, title_prefix="Weak"
    )
    plot_binned_single(
        latencies=df["latency_strong_ms"].to_numpy(),
        correct=df["strong_correct"].to_numpy(),
        out_path=out_dir / "binned_accuracy_strong.png",
        bins=args.bins, xlim=args.xlim, title_prefix="Strong"
    )

    # ==== 去除 5% 异常值后再画图 + 相关系数 ====
    TRIM = 0.05  # 总计 5%，两端各 2.5%

    # 散点：弱/强（trimmed）
    scatter_trimmed(
        latency=df["latency_weak_ms"].to_numpy(),
        correct=df["weak_correct"].to_numpy(),
        title_prefix="Weak: latency vs accuracy (trimmed)",
        out_path=out_dir / "scatter_weak_trimmed.png",
        xlim=args.xlim, trim_pct=TRIM, rng=rng
    )
    scatter_trimmed(
        latency=df["latency_strong_ms"].to_numpy(),
        correct=df["strong_correct"].to_numpy(),
        title_prefix="Strong: latency vs accuracy (trimmed)",
        out_path=out_dir / "scatter_strong_trimmed.png",
        xlim=args.xlim, trim_pct=TRIM, rng=rng
    )

    # 分箱曲线：弱/强（trimmed）
    plot_binned_single(
        latencies=df["latency_weak_ms"].to_numpy(),
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "binned_accuracy_weak_trimmed.png",
        bins=args.bins, xlim=args.xlim, title_prefix="Weak (trimmed)"
    )
    plot_binned_single(
        latencies=df["latency_strong_ms"].to_numpy(),
        correct=df["strong_correct"].to_numpy(),
        out_path=out_dir / "binned_accuracy_strong_trimmed.png",
        bins=args.bins, xlim=args.xlim, title_prefix="Strong (trimmed)"
    )

    # ==== 输出长度 vs 正确率（分箱后散点图） ====
    weak_len = str_length_array(df["weak_output"])
    strong_len = str_length_array(df["strong_output"])

    # 1) 弱输出长度 vs 弱正确率
    plot_binned_scatter(
        xvals=weak_len,
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "binned_scatter_len_weak_vs_weakacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Weak output length vs Weak accuracy"
    )

    # 2) 强输出长度 vs 弱正确率（交叉）
    plot_binned_scatter(
        xvals=strong_len,
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "binned_scatter_len_strong_vs_weakacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Strong output length vs Weak accuracy"
    )

    # 3) 强输出长度 vs 强正确率
    plot_binned_scatter(
        xvals=strong_len,
        correct=df["strong_correct"].to_numpy(),
        out_path=out_dir / "binned_scatter_len_strong_vs_strongacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Strong output length vs Strong accuracy"
    )
    plot_binned_scatter_trimmed(
        xvals=strong_len,
        correct=df["strong_correct"].to_numpy(),
        out_path=out_dir / "trimmed_binned_scatter_len_strong_vs_strongacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Strong output length vs Strong accuracy",trim_pct=TRIM
    )
    plot_binned_scatter_trimmed(
        xvals=weak_len,
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "trimmed_binned_scatter_len_weak_vs_weakacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Weak output length vs weak accuracy",trim_pct=TRIM
    )
    plot_binned_scatter_trimmed(
        xvals=strong_len,
        correct=df["weak_correct"].to_numpy(),
        out_path=out_dir / "trimmed_binned_scatter_len_strong_vs_weakacc.png",
        bins=args.bins, xlim=None,
        title_prefix="Strong output length vs weak accuracy",trim_pct=TRIM
    )
    # 控制台统计
    w_acc = float(df["weak_correct"].mean())
    s_acc = float(df["strong_correct"].mean())
    w_lat_mean = float(df["latency_weak_ms"].mean()); w_lat_med = float(np.median(df["latency_weak_ms"]))
    s_lat_mean = float(df["latency_strong_ms"].mean()); s_lat_med = float(np.median(df["latency_strong_ms"]))
    print(f"Weak  : acc={w_acc:.4f}, mean_lat={w_lat_mean:.2f} ms, median_lat={w_lat_med:.2f} ms, N={len(df)}")
    print(f"Strong: acc={s_acc:.4f}, mean_lat={s_lat_mean:.2f} ms, median_lat={s_lat_med:.2f} ms, N={len(df)}")
    print(f"[OK] Saved plots to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
