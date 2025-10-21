# evaluate.py
import argparse, json, pickle
from pathlib import Path
import numpy as np

from data_utils import load_and_concat, get_split
from metrics import accuracy_from_choice, latency_stats, route_by_rule

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True,
                    help="逗号分隔 npz 路径，可多个")
    ap.add_argument("--router_pkl", type=str, required=True)
    ap.add_argument("--splits", type=str, default="valid,test", help="逗号分隔：valid/val,test")
    ap.add_argument("--rule", type=str, default="utility", choices=["utility","argmax_prob","threshold"])

    ap.add_argument("--reward_correct", type=float, default=1.0)
    ap.add_argument("--cost_per_ms", type=float, default=0.002)
    ap.add_argument("--router_overhead_ms", type=float, default=3.0)
    ap.add_argument("--threshold",  type=float, default=0.836)
    ap.add_argument("--out_report", type=str, required=True)
    return ap.parse_args()

def main():
    args = parse_args()
    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])

    with open(args.router_pkl, "rb") as f:
        payload = pickle.load(f)
    router = payload["router"]

    report = {}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        X, Y, L = get_split(dat, sp)
        Pmat = router.predict_proba(X)  # (N,2)
        
        choice, _ = route_by_rule(Pmat, L, rule=args.rule,
                                  reward_correct=args.reward_correct,
                                  cost_per_ms=args.cost_per_ms,
                                  overhead_ms=args.router_overhead_ms,threshold=args.threshold)

        acc = accuracy_from_choice(choice, Y)
        routed_L = L[np.arange(len(L)), choice] + args.router_overhead_ms
        lat = latency_stats(routed_L)

        # 基线（全弱 / 全强）
        acc_all_weak = float(Y[:, 0].mean()); lat_all_weak = latency_stats(L[:, 0] + args.router_overhead_ms)
        acc_all_str  = float(Y[:, 1].mean()); lat_all_str  = latency_stats(L[:, 1] + args.router_overhead_ms)

        report[sp] = {
            "accuracy_router": acc,
            "latency_router_ms": lat,
            "accuracy_all_weak": acc_all_weak,
            "latency_all_weak_ms": lat_all_weak,
            "accuracy_all_strong": acc_all_str,
            "latency_all_strong_ms": lat_all_str
        }

    Path(Path(args.out_report).parent).mkdir(parents=True, exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
