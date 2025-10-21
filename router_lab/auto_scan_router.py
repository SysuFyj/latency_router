#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
auto_scan_router.py

基于已训练好的 best_router.pkl（训练阶段未引入延迟），
自动为两种路由机制（threshold / utility）寻找“几乎 100% 路由到弱/强”的边缘参数，
在该区间内自适应步长进行扫描，并分别输出 CSV 与图表。

依赖：
- data_utils.load_and_concat, data_utils.get_split
- metrics.accuracy_from_choice, metrics.latency_stats, metrics.route_by_rule
- 以及你已保存的 best_router.pkl

输出（每个 split 一套）：
- threshold_*.csv + 图：acc vs mean/p95/p99；latency vs threshold；acc vs threshold
- utility_*.csv   + 图：acc vs mean/p95/p99；latency vs cost_per_ms；acc vs cost_per_ms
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
from latency_predictor import load_latency_predictor,predict_latencies_ms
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
    """
    在一张图上画：
      - 左轴：Accuracy vs x
      - 右轴：Mean Latency vs x，并将右轴倒置（invert）
    x: 序列（如 cost_per_ms 或 threshold）
    """
    x = np.asarray(x); acc = np.asarray(acc); mean_lat = np.asarray(mean_lat)
    order = np.argsort(x)
    x, acc, mean_lat = x[order], acc[order], mean_lat[order]

    fig, ax1 = plt.subplots()
    l1, = ax1.plot(x, acc, marker="o", linewidth=1.8, label="Accuracy")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    l2, = ax2.plot(x, mean_lat, linestyle="--", marker="s", linewidth=1.8, label="Mean Latency (ms)")
    ax2.set_ylabel("Mean Latency (ms)")
    ax2.invert_yaxis()  # 关键：倒置 latency 轴

    # 合并图例
    lines = [l1, l2]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")

    plt.title(title)
    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

# --------------- helpers ------------------

# def _dedupe_scan_df(df: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
#     """
#     对扫描结果去重：若关键输出指标在误差 tol 内一致，则只保留第一条。
#     关键指标： routed_to_weak_ratio
#     """
#     cols = ["routed_to_weak_ratio"]
#     dfq = df.copy()
#     for c in cols:
#         if c in dfq.columns:
#             dfq[f"__q_{c}"] = (dfq[c] / tol).round().astype(np.int64)
#     # 分组键：split + 量化后的关键列
#     key = ["split"] + [f"__q_{c}" for c in cols if f"__q_{c}" in dfq.columns]
#     # 为了“保留第一条”，先按参数列排序（threshold 或 cost），再 drop_duplicates
#     order_cols = []
#     if "threshold" in dfq.columns: order_cols.append("threshold")
#     if "cost_per_ms" in dfq.columns: order_cols.append("cost_per_ms")
#     if order_cols:
#         dfq = dfq.sort_values(order_cols)
#     # 去重
#     dfq = dfq.drop_duplicates(subset=key, keep="first")
#     # 清理临时列
#     dfq = dfq[[c for c in dfq.columns if not c.startswith("__q_")]]
#     return dfq
def weak_confusion_ratios(Y: np.ndarray, choice: np.ndarray) -> Dict[str, float]:
    """
    基于 weak 的正确性 (Y[:,0]) 与路由选择 (choice==0 是否路由到 weak) 计算四个互斥比例。
    返回的四项之和为 1：
      - w_ok_not_routed    (①)
      - w_bad_routed       (②)
      - w_bad_not_routed   (③)
      - w_ok_routed        (④)
    """
    # weak 是否答对（Y[:,0] 可为 0/1 或概率，这里用 >=0.5 判定）
    weak_ok = (Y[:, 0] >= 0.5)
    routed_weak = (choice == 0)

    N = len(choice)
    if N == 0:
        return dict(w_ok_not_routed=float("nan"),
                    w_bad_routed=float("nan"),
                    w_bad_not_routed=float("nan"),
                    w_ok_routed=float("nan"))

    w_ok_not_routed   = np.mean( weak_ok  & (~routed_weak) )
    w_bad_routed      = np.mean((~weak_ok) &   routed_weak )
    w_bad_not_routed  = np.mean((~weak_ok) & (~routed_weak))
    w_ok_routed       = np.mean( weak_ok  &   routed_weak )

    return dict(
        w_ok_not_routed=float(w_ok_not_routed),
        w_bad_routed=float(w_bad_routed),
        w_bad_not_routed=float(w_bad_not_routed),
        w_ok_routed=float(w_ok_routed),
    )

def routed_ratio_threshold(weak_prob: np.ndarray, t: float) -> float:
    # 选择弱的比例：weak_prob > t
    return float((weak_prob > t).mean())

def routed_ratio_utility(Pmat: np.ndarray, L: np.ndarray, R: float, overhead: float, c: float) -> float:
    choice, _ = route_by_rule(Pmat, L, rule="utility",
                              reward_correct=R, cost_per_ms=c, overhead_ms=overhead)
    return float((choice == 0).mean())

def find_threshold_edges(weak_prob: np.ndarray, eps: float = 1e-9) -> Tuple[float, float]:
    """
    对于 threshold 机制，边界是“全弱 / 全强”的阈值：
      全弱：t < min(weak_prob)
      全强：t >= max(weak_prob)
    我们返回 [t_min_edge, t_max_edge]，并保证落在 [0,1] 内。
    """
    pmin, pmax = float(weak_prob.min()), float(weak_prob.max())
    t_all_weak = max(0.0, min(1.0, pmin - eps))
    t_all_strong = max(0.0, min(1.0, pmax + eps))
    if t_all_strong <= t_all_weak:
        # 退化情况（所有概率相等），强制留出一个极小扫描区间
        t_all_strong = min(1.0, t_all_weak + 1e-6)
    return t_all_weak, t_all_strong

def find_cost_edges_utility(Pmat: np.ndarray, L: np.ndarray, R: float, overhead: float,
                            target_lo=0.0, target_hi=1.0, tol=1e-3) -> Tuple[float, float, float, float]:
    """
    尝试寻找 utility 机制下，使 routed_to_weak_ratio 接近 target_lo(≈0) 和 target_hi(≈1) 的 cost 边界。
    - 若严格 0%/100% 不可达，则返回“最接近”的边界，并在返回的实际比例里说明。
    - 返回：(c_lo, r_lo, c_hi, r_hi), 分别是接近 0% 和接近 100% 的 cost 与对应比例。
    策略：
      1) 在 c ∈ [0, Cmax] 上逐步指数扩张（c=0,1e-4,1e-3,1e-2,...,1e6）寻找覆盖范围
      2) 若 bracket 到目标两端（比如某点 ≤ target_lo+tol，某点 ≥ target_hi−tol），做二分缩小
      3) 否则，取可达到的最小/最大比例对应的 c 作为边界
    """
    def ratio(c): return routed_ratio_utility(Pmat, L, R, overhead, c)

    # 先采样一系列点，覆盖多数量级
    cs = [0.0]
    for e in range(-12, 7):  # 1e-6 ~ 1e6
        cs.append(10.0 ** e)
    cs = sorted(set(cs))
    rs = [ratio(c) for c in cs]
    
    rmin_idx = int(np.argmin(rs)); rmax_idx = int(np.argmax(rs))

    # 目标下边界（≈0% 弱）：选择比例尽量接近 target_lo
    # 目标上边界（≈100% 弱）：选择比例尽量接近 target_hi
    # 先给默认值（可达不到 0 或 1）
    c_lo, r_lo = cs[rmin_idx], rs[rmin_idx]
    c_hi, r_hi = cs[rmax_idx], rs[rmax_idx]

    # 用二分把“接近 0%”再细化（如果当前最小比例 > tol，则二分朝更小方向（无界）也没意义）
    # 对 0%：我们希望找到 r <= target_lo+tol
    if r_lo > target_lo + tol:
        # 达不到 0%（说明不同样本的延迟/概率关系让统一路由不可能）
        pass
    else:
        # 在能够 <= target_lo+tol 的区间里找更“紧”的 c
        # 找到一个区间 [cl, cr]，其比例跨过 target_lo+tol
        cl, cr = None, None
        for i in range(1, len(cs)):
            if rs[i-1] >= target_lo + tol and rs[i] <= target_lo + tol:
                cl, cr = cs[i-1], cs[i]
                break
            if rs[i-1] <= target_lo + tol and rs[i] >= target_lo + tol:
                cl, cr = cs[i-1], cs[i]
                break
        c_lo=cl
    # 对 100%：我们希望 r >= target_hi - tol
    if r_hi < target_hi - tol:
        # 达不到 100%
        pass
    else:
        ch, cr = None, None
        for i in range(1, len(cs)):
            if rs[i-1] <= target_hi - tol and rs[i] >= target_hi - tol:
                ch, cr = cs[i-1], cs[i]
                break
            if rs[i-1] >= target_hi - tol and rs[i] <= target_hi - tol:
                ch, cr = cs[i-1], cs[i]
                break
        if ch is not None:
            for _ in range(40):
                mid = 0.5 * (ch + cr)
                rm = ratio(mid)
                if rm >= target_hi - tol:
                    ch = mid
                else:
                    cr = mid
            c_hi = ch; r_hi = ratio(c_hi)

    return c_lo, r_lo, c_hi, r_hi

def auto_linspace(a: float, b: float, max_points: int = 25) -> List[float]:
    """给定区间 [a,b] 生成不超过 max_points 的等距网格；保证包含端点。"""
    if b <= a:
        return [a, b]
    n = max(2, min(max_points, int(np.ceil(1 + (b - a) / (b - a) * max_points))))
    return np.linspace(a, b, n).tolist()

# ------------- main: scan & plot -------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True, help="逗号分隔 npz")
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--splits", type=str, default="valid,test")
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    ap.add_argument("--reward_correct", type=float, default=1.0)

    # 边缘参数的目标比例与容差
    ap.add_argument("--edge_tol", type=float, default=1e-3, help="接近 0%/100% 的容差")
    ap.add_argument("--max_points", type=int, default=25, help="每条曲线最多采样点数")
    ap.add_argument("--latency_predictor_pkl", type=str, default="",
                    help="可选：延迟预测器 pkl，若提供则扫描时使用预测延迟")
    ap.add_argument("--out_dir", type=str, required=True)
    return ap.parse_args()

def scan_threshold(split_name: str, Pmat: np.ndarray, Y: np.ndarray, L: np.ndarray,
                   overhead: float, out_dir: Path) -> pd.DataFrame:
    weak_prob = Pmat[:, 0]
    # 边缘阈值
    t_lo, t_hi = find_threshold_edges(weak_prob, eps=1e-9)
    grid = np.linspace(t_lo, t_hi, num=2500).tolist()  # 自适应步长：固定 25 个点足够平滑

    rows = []
    for t in grid:
        choice, _ = route_by_rule(Pmat, L, rule="threshold", threshold=t, overhead_ms=overhead)
        acc = accuracy_from_choice(choice, Y)
        routed_L = L[np.arange(len(L)), choice] + overhead
        stats = latency_stats(routed_L)

        ratios = weak_confusion_ratios(Y, choice)  # <-- 新增：四个比例

        rows.append({
            "split": split_name, "rule": "threshold",
            "threshold": float(t),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            "acc_router": acc,
            "lat_mean": stats["mean"], "lat_p50": stats["p50"],
            "lat_p90": stats["p90"], "lat_p95": stats["p95"], "lat_p99": stats["p99"],
            # ---- 新增四列 ----
            "w_ok_not_routed":  ratios["w_ok_not_routed"],   # (1)
            "w_bad_routed":     ratios["w_bad_routed"],      # (2)
            "w_bad_not_routed": ratios["w_bad_not_routed"],  # (3)
            "w_ok_routed":      ratios["w_ok_routed"],       # (4)
        })

    
    df = pd.DataFrame(rows)
    df =  df.drop_duplicates(subset=["routed_to_weak_ratio"], keep="first")
    df.to_csv(out_dir / f"threshold_scan_{split_name}.csv", index=False)

    # 基线点
    base_points_mean = {
        "all_weak": (float((L[:,0] + overhead).mean()), float(Y[:,0].mean())),
        "all_strong": (float((L[:,1] + overhead).mean()), float(Y[:,1].mean())),
    }
    base_points_p95 = {
        "all_weak": (float(np.percentile(L[:,0] + overhead,95)), float(Y[:,0].mean())),
        "all_strong": (float(np.percentile(L[:,1] + overhead,95)), float(Y[:,1].mean())),
    }
    base_points_p99 = {
        "all_weak": (float(np.percentile(L[:,0] + overhead,99)), float(Y[:,0].mean())),
        "all_strong": (float(np.percentile(L[:,1] + overhead,99)), float(Y[:,1].mean())),
    }

    # 画图
    scatter_with_baselines(df["lat_mean"], df["acc_router"],
                           "Mean Latency (ms)", "Accuracy",
                           f"[{split_name}] THR: Accuracy vs Mean Latency",
                           out_dir / f"thr_acc_vs_mean_{split_name}.png", base_points_mean, annotate=True)
    scatter_with_baselines(df["lat_p95"], df["acc_router"],
                           "P95 Latency (ms)", "Accuracy",
                           f"[{split_name}] THR: Accuracy vs P95 Latency",
                           out_dir / f"thr_acc_vs_p95_{split_name}.png", base_points_p95, annotate=True)
    scatter_with_baselines(df["lat_p99"], df["acc_router"],
                           "P99 Latency (ms)", "Accuracy",
                           f"[{split_name}] THR: Accuracy vs P99 Latency",
                           out_dir / f"thr_acc_vs_p99_{split_name}.png", base_points_p99, annotate=True)
    lineplot(df["threshold"], df["lat_mean"],
             "threshold", "Mean Latency (ms)",
             f"[{split_name}] THR: Mean Latency vs threshold",
             out_dir / f"thr_mean_vs_thr_{split_name}.png")
    lineplot(df["threshold"], df["lat_p95"],
             "threshold", "P95 Latency (ms)",
             f"[{split_name}] THR: P95 vs threshold",
             out_dir / f"thr_p95_vs_thr_{split_name}.png")
    lineplot(df["threshold"], df["lat_p99"],
             "threshold", "P99 Latency (ms)",
             f"[{split_name}] THR: P99 vs threshold",
             out_dir / f"thr_p99_vs_thr_{split_name}.png")
    lineplot(df["threshold"], df["acc_router"],
             "threshold", "Accuracy",
             f"[{split_name}] THR: Accuracy vs threshold",
             out_dir / f"thr_acc_vs_thr_{split_name}.png")

    return df

def scan_utility(split_name: str, Pmat: np.ndarray, Y: np.ndarray, L: np.ndarray,
                 R: float, overhead: float, edge_tol: float, max_points: int, out_dir: Path) -> pd.DataFrame:
    # 找 cost 的边缘（尽量接近 0% 和 100% 弱）
    c_lo, r_lo, c_hi, r_hi = find_cost_edges_utility(Pmat, L, R, overhead,
                                                     target_lo=0.0, target_hi=1.0, tol=edge_tol)
    
    # 自适应网格：在 [c_lo, c_hi] 上取 <= max_points 个点
    if c_hi <= c_lo:
        c_hi = c_lo * 10 if c_lo > 0 else 1.0
    grid = np.geomspace(max(1e-12, c_lo), max(1e-12, c_hi), num=max_points).tolist() if c_lo>0 and c_hi>0 \
           else np.linspace(c_lo, c_hi, num=max_points).tolist()
    rows = []
    for c in grid:
        choice, _ = route_by_rule(Pmat, L, rule="utility",
                                  reward_correct=R, cost_per_ms=c, overhead_ms=overhead)
        acc = accuracy_from_choice(choice, Y)
        routed_L = L[np.arange(len(L)), choice] + overhead
        stats = latency_stats(routed_L)

        ratios = weak_confusion_ratios(Y, choice)  # <-- 新增：四个比例

        rows.append({
            "split": split_name, "rule": "utility",
            "cost_per_ms": float(c),
            "routed_to_weak_ratio": float((choice == 0).mean()),
            "acc_router": acc,
            "lat_mean": stats["mean"], "lat_p50": stats["p50"],
            "lat_p90": stats["p90"], "lat_p95": stats["p95"], "lat_p99": stats["p99"],
            "edge_c_lo": float(c_lo), "edge_r_lo": float(r_lo),
            "edge_c_hi": float(c_hi), "edge_r_hi": float(r_hi),
            # ---- 新增四列 ----
            "w_ok_not_routed":  ratios["w_ok_not_routed"],   # (1)
            "w_bad_routed":     ratios["w_bad_routed"],      # (2)
            "w_bad_not_routed": ratios["w_bad_not_routed"],  # (3)
            "w_ok_routed":      ratios["w_ok_routed"],       # (4)
        })


    df = pd.DataFrame(rows)
    df =  df.drop_duplicates(subset=["routed_to_weak_ratio"], keep="first")
    df.to_csv(out_dir / f"utility_scan_{split_name}.csv", index=False)

    # 基线点
    base_points_mean = {
        "all_weak": (float((L[:,0] + overhead).mean()), float(Y[:,0].mean())),
        "all_strong": (float((L[:,1] + overhead).mean()), float(Y[:,1].mean())),
    }
    base_points_p95 = {
        "all_weak": (float(np.percentile(L[:,0] + overhead,95)), float(Y[:,0].mean())),
        "all_strong": (float(np.percentile(L[:,1] + overhead,95)), float(Y[:,1].mean())),
    }
    base_points_p99 = {
        "all_weak": (float(np.percentile(L[:,0] + overhead,99)), float(Y[:,0].mean())),
        "all_strong": (float(np.percentile(L[:,1] + overhead,99)), float(Y[:,1].mean())),
    }

    # 画图
    dual_x_cost_acc_latency(
    x=df["cost_per_ms"],
    acc=df["acc_router"],
    mean_lat=df["lat_mean"],
    xlabel="cost_per_ms",
    title=f"[{split_name}] UTL: Accuracy & Mean Latency vs cost_per_ms",
    out_path=out_dir / f"utl_acc_latency_vs_cost_{split_name}.png")
    scatter_with_baselines(df["lat_mean"], df["acc_router"],
                           "Mean Latency (ms)", "Accuracy",
                           f"[{split_name}] UTL: Accuracy vs Mean Latency",
                           out_dir / f"utl_acc_vs_mean_{split_name}.png", base_points_mean, annotate=True)
    scatter_with_baselines(df["lat_p95"], df["acc_router"],
                           "P95 Latency (ms)", "Accuracy",
                           f"[{split_name}] UTL: Accuracy vs P95 Latency",
                           out_dir / f"utl_acc_vs_p95_{split_name}.png", base_points_p95, annotate=True)
    scatter_with_baselines(df["lat_p99"], df["acc_router"],
                           "P99 Latency (ms)", "Accuracy",
                           f"[{split_name}] UTL: Accuracy vs P99 Latency",
                           out_dir / f"utl_acc_vs_p99_{split_name}.png", base_points_p99, annotate=True)

    lineplot(df["cost_per_ms"], df["lat_mean"],
             "cost_per_ms", "Mean Latency (ms)",
             f"[{split_name}] UTL: Mean Latency vs cost_per_ms",
             out_dir / f"utl_mean_vs_cost_{split_name}.png")
    lineplot(df["cost_per_ms"], df["lat_p95"],
             "cost_per_ms", "P95 Latency (ms)",
             f"[{split_name}] UTL: P95 Latency vs cost_per_ms",
             out_dir / f"utl_p95_vs_cost_{split_name}.png")
    lineplot(df["cost_per_ms"], df["lat_p99"],
             "cost_per_ms", "P99 Latency (ms)",
             f"[{split_name}] UTL: P99 Latency vs cost_per_ms",
             out_dir / f"utl_p99_vs_cost_{split_name}.png")
    lineplot(df["cost_per_ms"], df["acc_router"],
             "cost_per_ms", "Accuracy",
             f"[{split_name}] UTL: Accuracy vs cost_per_ms",
             out_dir / f"utl_acc_vs_cost_{split_name}.png")

    return df

def main():
    args = parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 载入数据（可多个 npz 合并）
    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # 载入路由器
    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    router = payload["router"]
    predictor = None
    if args.latency_predictor_pkl:
        predictor = load_latency_predictor(args.latency_predictor_pkl)

    for sp in splits:
        sub = out_dir / sp
        sub.mkdir(parents=True, exist_ok=True)

        X, Y, L = get_split(dat, sp)
        if predictor is not None:
            L = predict_latencies_ms(predictor, X)  
        Pmat = router.predict_proba(X)

        # threshold 扫描
        df_thr = scan_threshold(sp, Pmat, Y, L, args.router_overhead_ms, sub)

        # utility 扫描
        df_utl = scan_utility(sp, Pmat, Y, L,
                              R=args.reward_correct, overhead=args.router_overhead_ms,
                              edge_tol=args.edge_tol, max_points=args.max_points, out_dir=sub)

        print(f"[{sp}] threshold scanned {len(df_thr)} pts; utility scanned {len(df_utl)} pts.")

if __name__ == "__main__":
    main()
