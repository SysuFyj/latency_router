#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out_pkl", type=str, required=True)
    return ap.parse_args()

def main():
    args = get_args()
    dat = np.load(args.data_npz, allow_pickle=True)
    X = dat["embed"]
    yw = dat["weak_correct"].astype(np.int8)
    ys = dat["strong_correct"].astype(np.int8)
    split = dat["split"]

    train_mask = (split == "trai")
    X_tr = X[train_mask]
    yw_tr = yw[train_mask]
    ys_tr = ys[train_mask]

    if (yw_tr < 0).any() or (ys_tr < 0).any():
        raise ValueError("Training data missing weak/strong_correct labels (found -1).")

    k = min(args.k, len(X_tr))
    knn = NearestNeighbors(n_neighbors=k, metric="cosine")
    knn.fit(X_tr)

    payload = dict(knn=knn, X_train=X_tr, y_train_weak=yw_tr, y_train_strong=ys_tr, k=k)
    Path(args.out_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved kNN router to {args.out_pkl} | k={k} | train_size={len(X_tr)}")

if __name__ == "__main__":
    main()
