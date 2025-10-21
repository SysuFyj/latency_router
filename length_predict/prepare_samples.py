#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", type=str, required=True, help="input CSV path")
    ap.add_argument("--out_csv", type=str, required=True, help="output CSV")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample_size", type=int, default=0)
    return ap.parse_args()

def main():
    args = get_args()
    rng = np.random.default_rng(args.seed)

    # 期望每条都有 'text' 列；若你有 label/latency 也可以在这里就合入
    df = pd.read_csv(args.input_csv)
    if len(df) < args.sample_size:
        raise ValueError(f"Total samples {len(df)} < requested sample_size {args.sample_size}")
    if args.sample_size==0:
        sample_size=len(df)
    else:
        sample_size=args.sample_size
    sampled_idx = rng.choice(len(df), size=sample_size, replace=False)
    df = df.iloc[sampled_idx].reset_index(drop=True)

    # 打乱
    
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    # df.dropna(subset=['tgen'], inplace=True)
    # 8:1:1 切分
    n = len(df)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    split = np.array(["test"] * n)
    split[:n_train] = "train"
    split[n_train:n_train+n_valid] = "valid"
    df["split"] = split

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved merged & split CSV to {args.out_csv}")

if __name__ == "__main__":
    main()
