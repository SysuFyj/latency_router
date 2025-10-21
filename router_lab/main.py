# routerlab/main.py
import argparse, json
from pathlib import Path
import numpy as np

from dataio import load_triplets
from scoring import choose_by_threshold, choose_by_utility, selection_entropy_bits
from metrics import accuracy, latency_stats
from routers import build_router

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--router", type=str, default="cluster", choices=["cluster","knn"])
    # cluster params
    ap.add_argument("--n_clusters", type=int, default=3)
    ap.add_argument("--cluster_method", type=str, default="kmeans", choices=["kmeans","gmm"])
    # knn params
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--metric", type=str, default="cosine")
    # selection rule
    ap.add_argument("--rule", type=str, default="utility", choices=["utility","threshold"])
    ap.add_argument("--weak_idx", type=int, default=0)
    ap.add_argument("--strong_idx", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--reward_correct", type=float, default=1.0)
    ap.add_argument("--cost_per_ms", type=float, default=0.002)
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    # latency
    ap.add_argument("--lat_const_ms", type=str, default="", help="如 '50,300,500'; 若npz无*_lat_ms则必填")
    # model selection on val
    ap.add_argument("--select_by", type=str, default="utility", choices=["utility","accuracy"])
    ap.add_argument("--out_json", type=str, default="work/report.json")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()

def parse_lat_const(s):
    if not s: return None
    return np.array([float(x.strip()) for x in s.split(",") if x.strip()], dtype=np.float32)

def fit_and_eval(args):
    lat_const = parse_lat_const(args.lat_const_ms)
    train, val, test = load_triplets(args.npz, lat_const_ms=lat_const)

    # ==== 构建 router ====
    if args.router == "cluster":
        router = build_router("cluster",
            n_clusters=args.n_clusters, method=args.cluster_method, seed=args.seed)
    else:
        router = build_router("knn", k=args.k, metric=args.metric)

    # ==== 训练 ====
    router.fit(train.X, train.Y)

    # ==== 在 val 上选超参（如有需要可循环扫描）====
    P_val = router.predict_proba(val.X)
    if args.rule == "threshold":
        chosen = choose_by_threshold(P_val, args.weak_idx, args.strong_idx, args.threshold)
    else:
        chosen, U = choose_by_utility(P_val, val.L, args.reward_correct, args.cost_per_ms, args.router_overhead_ms)
    acc_val = accuracy(chosen, val.Y)
    lat_val = latency_stats(chosen, val.L, args.router_overhead_ms)
    ep_val = selection_entropy_bits(P_val)

    # ==== 在 test 上评估 ====
    P_test = router.predict_proba(test.X)
    if args.rule == "threshold":
        chosen_te = choose_by_threshold(P_test, args.weak_idx, args.strong_idx, args.threshold)
    else:
        chosen_te, U_te = choose_by_utility(P_test, test.L, args.reward_correct, args.cost_per_ms, args.router_overhead_ms)

    acc_test = accuracy(chosen_te, test.Y)
    lat_test = latency_stats(chosen_te, test.L, args.router_overhead_ms)
    ep_test = selection_entropy_bits(P_test)

    # 基线（全弱/全强）
    def baseline(split):
        N, P = split.Y.shape
        allw = np.full(N, args.weak_idx, dtype=int)
        alls = np.full(N, args.strong_idx, dtype=int)
        return {
            "acc_all_weak": accuracy(allw, split.Y),
            "acc_all_strong": accuracy(alls, split.Y),
            "lat_all_weak": latency_stats(allw, split.L, args.router_overhead_ms),
            "lat_all_strong": latency_stats(alls, split.L, args.router_overhead_ms),
        }

    report = {
        "cfg": vars(args),
        "val": {
            "acc": acc_val, "lat": lat_val, "Ep_bits": ep_val, **baseline(val)
        },
        "test": {
            "acc": acc_test, "lat": lat_test, "Ep_bits": ep_test, **baseline(test)
        }
    }
    return report

def main():
    args = get_args()
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    rep = fit_and_eval(args)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
