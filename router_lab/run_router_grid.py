#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import subprocess
from pathlib import Path

# =======================
# Default grids
# =======================
ALL_DATASETS = ["arceasy", "gsm"]
ALL_ROUTERS  = ["kmeans", "knn", "ffn", "gmm", "linear"]

TRAIN_ARGS = {
    "ffn": [
        "--router", "ffn",
        "--hidden_list", "256,512",
        "--depth_list", "2,3",
        "--dropout_list", "0.1",
        "--lr_list", "1e-3,3e-4",
        "--wd_list", "0.0,1e-4",
        "--epochs", "25",
        "--batch_size", "512",
        "--patience", "5",
        "--out_dir", "work/ffn",
    ],
    "kmeans": [
        "--router", "kmeans",
        "--n_clusters_list", "4,8,12",
        "--out_dir", "work/kmeans",
    ],
    "knn": [
        "--router", "knn",
        "--knn_k_list", "5,10,20",
        "--out_dir", "work/knn",
    ],
    "linear": [
        "--router", "linear",
        "--lr_list", "1e-3,3e-4,1e-4",
        "--wd_list", "0.0,1e-4",
        "--epochs", "20",
        "--batch_size", "512",
        "--patience", "5",
        "--out_dir", "work/linear",
    ],
    "gmm": [
        "--router", "gmm",
        "--n_clusters_list", "4,8,12",
        "--out_dir", "work/gmm",
    ],
}

# For auto_scan_router.py, we assume the following file patterns:
#   router_pkl: work/{router}/best_router_{dataset}.pkl
#   latency_predictor_pkl: work/latency_pair_{dataset}.pkl
#   out_dir: work/{router}/auto_scan/{dataset}_lp
SCAN_COMMON = [
    "--splits", "valid,test",
    "--router_overhead_ms", "3.0",
    "--reward_correct", "100.0",
    "--edge_tol", "1e-5",
    "--max_points", "3000",
]


def ensure_dirs(path_str: str):
    Path(path_str).mkdir(parents=True, exist_ok=True)


def run_or_print(cmd_list, dry_run: bool):
    if dry_run:
        print("$", " ".join(cmd_list))
    else:
        print(">>", " ".join(cmd_list), flush=True)
        subprocess.run(cmd_list, check=True)


def build_train_cmd(python: str, dataset: str, router: str):
    cmd = [python, "train.py", "--data_npz", f"data/{dataset}.npz"]
    cmd += TRAIN_ARGS[router]
    # ensure out_dir exists
    if "--out_dir" in cmd:
        out_idx = cmd.index("--out_dir") + 1
        ensure_dirs(cmd[out_idx])
    return cmd


def build_scan_cmd(python: str, dataset: str, router: str):
    router_pkl = f"work/{router}/best_router_{dataset}.pkl"
    latency_pkl = f"work/latency_pair_{dataset}.pkl"
    out_dir     = f"work/{router}/auto_scan/{dataset}_lp"
    ensure_dirs(out_dir)

    cmd = [
        python, "auto_scan_router.py",
        "--data_npz", f"data/{dataset}.npz",
        "--router_pkl", router_pkl,
        "--latency_predictor_pkl", latency_pkl,
        "--out_dir", out_dir,
    ] + SCAN_COMMON
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Run router training and auto-scan over datasets/routers.")
    parser.add_argument("--datasets", type=str, default=",".join(ALL_DATASETS),
                        help="Comma-separated datasets. Default: arceasy,gsm")
    parser.add_argument("--routers", type=str, default=",".join(ALL_ROUTERS),
                        help="Comma-separated routers. Default: kmeans,knn,ffn,gmm,linear")
    parser.add_argument("--python", type=str, default="python",
                        help="Python executable to use. Default: python")
    parser.add_argument("--stage", type=str, choices=["train", "scan", "both"], default="both",
                        help="Which stage(s) to run. Default: both")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print commands without executing.")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    routers  = [r.strip() for r in args.routers.split(",") if r.strip()]

    # Run training
    if args.stage in ("train", "both"):
        for ds in datasets:
            for r in routers:
                if r not in TRAIN_ARGS:
                    print(f"[Skip] Router '{r}' has no TRAIN_ARGS config.")
                    continue
                cmd = build_train_cmd(args.python, ds, r)
                run_or_print(cmd, args.dry_run)

    # Run auto-scan
    if args.stage in ("scan", "both"):
        for ds in datasets:
            for r in routers:
                if r not in TRAIN_ARGS:
                    continue
                cmd = build_scan_cmd(args.python, ds, r)
                run_or_print(cmd, args.dry_run)


if __name__ == "__main__":
    main()
