#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze routing baselines from an NPZ (no trimming; accuracy required).

Expected NPZ fields:
  - text                 : array-like of strings
  - weak_correct         : 0/1 or bool
  - strong_correct       : 0/1 or bool
  - latency_weak_ms      : float (ms)
  - latency_strong_ms    : float (ms)
Optional NPZ fields:
  - w_output             : str array (weak outputs)
  - s_output             : str array (strong outputs)

Outputs:
  - routing_baseline_summary.csv  (mean/p95/p99 ms + accuracy for all-weak/all-strong)
  - strong_vs_weak.png
  - textlen_vs_weak.png
  - textlen_vs_strong.png
  - woutlen_vs_weakacc.png
  - soutlen_vs_weakacc.png
  - soutlen_vs_strongacc.png
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to NPZ file.")
    ap.add_argument("--out_dir", default="plots", help="Directory to save figures and summary.")
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--show", action="store_true", help="Show plots interactively.")
    # 下面两个仅影响“分箱散点图”的绘制；需要的话可改成命令行参数
    ap.add_argument("--bins", type=int, default=100, help="Number of bins for binned scatter.")
    ap.add_argument("--min-per-bin", type=int, default=5, help="Minimum samples per bin to keep.")
    return ap.parse_args()


def ensure_out_dir(p: str):
    os.makedirs(p, exist_ok=True)


def to_float(a) -> np.ndarray:
    x = np.array(a)
    return x.astype(float)


def to_bool_or_float01(a) -> np.ndarray:
    x = np.array(a)
    if x.dtype == bool:
        return x.astype(float)
    return to_float(x)


def nanstats_ms(x: np.ndarray):
    x = x.astype(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean_ms": np.nan, "p95_ms": np.nan, "p99_ms": np.nan}
    return {
        "mean_ms": float(np.nanmean(x)),
        "p95_ms": float(np.nanpercentile(x, 95)),
        "p99_ms": float(np.nanpercentile(x, 99)),
    }


def save_summary_csv(path: str, rows: dict):
    keys = sorted({k for r in rows.values() for k in r.keys()})
    with open(path, "w", encoding="utf-8") as f:
        f.write("policy," + ",".join(keys) + "\n")
        for name, d in rows.items():
            f.write(name + "," + ",".join(str(d.get(k, "")) for k in keys) + "\n")
    print(f"[saved] {path}")


def scatter_with_fit(x, y, xlabel, ylabel, title, save_path, dpi):
    mask = np.isfinite(x) & np.isfinite(y)
    x_ = x[mask]
    y_ = y[mask]
    if x_.size == 0:
        print(f("[skip] No valid data for {title}"))
        return
    plt.figure()
    plt.scatter(x_, y_, alpha=0.6)
    if x_.size >= 2:
        k, b = np.polyfit(x_, y_, 1)
        xs = np.linspace(x_.min(), x_.max(), 200)
        ys = k * xs + b
        plt.plot(xs, ys, label=f"y ≈ {k:.3g}x + {b:.3g}")
        r = np.corrcoef(x_, y_)[0, 1]
        plt.title(f"{title}\nPearson r = {r:.3f}")
        plt.legend()
    else:
        plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    ensure_out_dir(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[saved] {save_path}")


def binned_scatter(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
    dpi: int,
    bins: int = 200,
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

    # 分箱边界
    if quantile_bins:
        edges = np.quantile(x, np.linspace(0, 1, bins + 1))
        edges = np.unique(edges)  # 防止重复边界导致空箱
        if len(edges) <= 2:
            xmin, xmax = float(np.min(x)), float(np.max(x))
            edges = np.linspace(xmin, xmax, bins + 1)
    else:
        xmin, xmax = float(np.min(x)), float(np.max(x))
        edges = np.linspace(xmin, xmax, bins + 1)

    # 统计每箱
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

    # 绘图
    plt.figure()
    sizes = 20 + 2.0 * (ns - ns.min()) if ns.size > 0 else 30  # 点大小随样本数变化
    plt.scatter(xs, ys, s=sizes, alpha=0.8)
    order = np.argsort(xs)
    plt.plot(xs[order], ys[order], linewidth=1.5, alpha=0.8)

    # 基于原始点的皮尔逊相关（非箱均值）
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
    plt.close()
    print(f"[saved] {save_path} (bins_kept={len(xs)}, total={len(x)})")


def main():
    args = parse_args()
    if not os.path.exists(args.npz):
        print(f"[error] NPZ not found: {args.npz}", file=sys.stderr)
        sys.exit(2)
    ensure_out_dir(args.out_dir)

    with np.load(args.npz, allow_pickle=True) as Z:
        Z = {k: Z[k] for k in Z.files}

    # ----- required fields -----
    for k in ["text", "weak_correct", "strong_correct", "latency_weak_ms", "latency_strong_ms"]:
        if k not in Z:
            raise KeyError(f"Missing field `{k}` in NPZ")

    text = np.array(Z["text"], dtype=object)
    wc = to_bool_or_float01(Z["weak_correct"])
    sc = to_bool_or_float01(Z["strong_correct"])
    lw = to_float(Z["latency_weak_ms"])
    ls = to_float(Z["latency_strong_ms"])

    # optional fields
    wout = np.array(Z["weak_output"], dtype=object) if "weak_output" in Z else None
    sout = np.array(Z["strong_output"], dtype=object) if "strong_output" in Z else None

    # 对齐到共同最小长度
    n = min(len(text), len(wc), len(sc), len(lw), len(ls))
    if wout is not None:
        n = min(n, len(wout))
    if sout is not None:
        n = min(n, len(sout))
    text, wc, sc, lw, ls = text[:n], wc[:n], sc[:n], lw[:n], ls[:n]
    if wout is not None:
        wout = wout[:n]
    if sout is not None:
        sout = sout[:n]

    # ----- stats for policies -----
    stats = {}

    # 全路由到弱
    stats["all_weak"] = nanstats_ms(lw)
    stats["all_weak"]["acc_mean"] = float(np.nanmean(wc))
    stats["all_weak"]["acc_count"] = int(np.isfinite(wc).sum())
    stats["all_weak"]["n"] = int(len(lw))

    # 全路由到强
    stats["all_strong"] = nanstats_ms(ls)
    stats["all_strong"]["acc_mean"] = float(np.nanmean(sc))
    stats["all_strong"]["acc_count"] = int(np.isfinite(sc).sum())
    stats["all_strong"]["n"] = int(len(ls))

    # 相对加速/精度差
    if np.isfinite(stats["all_weak"]["mean_ms"]) and np.isfinite(stats["all_strong"]["mean_ms"]):
        stats["summary"] = {
            "mean_speedup_strong_over_weak": stats["all_weak"]["mean_ms"] / max(stats["all_strong"]["mean_ms"], 1e-9),
            "acc_gain_strong_minus_weak": stats["all_strong"]["acc_mean"] - stats["all_weak"]["acc_mean"],
        }

    # 打印并保存
    print("=== Routing Baseline Summary ===")
    for pol, d in stats.items():
        print(f"[{pol}]")
        for k, v in d.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6g}")
            else:
                print(f"  {k}: {v}")

    save_summary_csv(os.path.join(args.out_dir, "routing_baseline_summary.csv"), stats)

    # ----- plots -----
    # 1) 强 vs 弱 延迟散点（全部样本，无裁剪）
    scatter_with_fit(
        lw, ls,
        xlabel="Weak latency (ms)",
        ylabel="Strong latency (ms)",
        title="Strong vs Weak latency (all samples)",
        save_path=os.path.join(args.out_dir, "strong_vs_weak.png"),
        dpi=args.dpi
    )

    # 2) 文本长度 vs 弱/强延迟
    text_len = np.array([len(str(t)) for t in text], dtype=float)
    scatter_with_fit(
        text_len, lw,
        xlabel="Text length (chars)",
        ylabel="Weak latency (ms)",
        title="Weak latency vs Text length",
        save_path=os.path.join(args.out_dir, "textlen_vs_weak.png"),
        dpi=args.dpi
    )
    scatter_with_fit(
        text_len, ls,
        xlabel="Text length (chars)",
        ylabel="Strong latency (ms)",
        title="Strong latency vs Text length",
        save_path=os.path.join(args.out_dir, "textlen_vs_strong.png"),
        dpi=args.dpi
    )

    # ----- 新增：输出长度与准确率（分箱散点图） -----
    if wout is not None:
        w_len = np.array([len(str(t)) for t in wout], dtype=float)
        binned_scatter(
            w_len, wc,
            xlabel="len(w_output) (chars)",
            ylabel="Weak accuracy (per-bin mean)",
            title="Weak accuracy vs len(w_output) (binned)",
            save_path=os.path.join(args.out_dir, "woutlen_vs_weakacc.png"),
            dpi=args.dpi,
            bins=args.bins,
            min_per_bin=args.min_per_bin,
            quantile_bins=True
        )
    else:
        print("[info] NPZ missing 'w_output'; skip woutlen_vs_weakacc.png")

    if sout is not None:
        s_len = np.array([len(str(t)) for t in sout], dtype=float)
        binned_scatter(
            s_len, wc,
            xlabel="len(s_output) (chars)",
            ylabel="Weak accuracy (per-bin mean)",
            title="Weak accuracy vs len(s_output) (binned)",
            save_path=os.path.join(args.out_dir, "soutlen_vs_weakacc.png"),
            dpi=args.dpi,
            bins=args.bins,
            min_per_bin=args.min_per_bin,
            quantile_bins=True
        )
        binned_scatter(
            s_len, sc,
            xlabel="len(s_output) (chars)",
            ylabel="Strong accuracy (per-bin mean)",
            title="Strong accuracy vs len(s_output) (binned)",
            save_path=os.path.join(args.out_dir, "soutlen_vs_strongacc.png"),
            dpi=args.dpi,
            bins=args.bins,
            min_per_bin=args.min_per_bin,
            quantile_bins=True
        )
    else:
        print("[info] NPZ missing 's_output'; skip soutlen_vs_weakacc.png & soutlen_vs_strongacc.png")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
