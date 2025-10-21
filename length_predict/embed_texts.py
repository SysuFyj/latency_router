#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, required=True)
    ap.add_argument("--out_npz", type=str, required=True)
    ap.add_argument("--model", type=str, default="/home/users/liuxiao/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--normalize", action="store_true", help="L2 normalize embeddings")
    return ap.parse_args()

def main():
    args = get_args()
    df = pd.read_csv(args.in_csv)
    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column")

    model = SentenceTransformer(args.model)

    texts = df["text"].astype(str).tolist()
    embs = model.encode(
        texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=args.normalize
    )

    # 对齐保存标签与延迟（如不存在，则用占位 None）
    weak = df["weak_correct"].values if "weak_correct" in df.columns else None
    strong = df["strong_correct"].values if "strong_correct" in df.columns else None
    lat_w = df["latency_weak_ms"].values if "latency_weak_ms" in df.columns else None
    lat_s = df["latency_strong_ms"].values if "latency_strong_ms" in df.columns else None
    output_s = df["strong_output"].values if "strong_output" in df.columns else None
    output_w = df["weak_output"].values if "weak_output" in df.columns else None
    split = df["split"].values if "split" in df.columns else np.array(["train"]*len(df))

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        text=texts,
        embed=embs.astype(np.float32),
        weak_correct=weak if weak is not None else np.full(len(df), -1, dtype=np.int8),
        strong_correct=strong if strong is not None else np.full(len(df), -1, dtype=np.int8),
        latency_weak_ms=lat_w if lat_w is not None else np.full(len(df), -1.0, dtype=np.float32),
        latency_strong_ms=lat_s if lat_s is not None else np.full(len(df), -1.0, dtype=np.float32),
        strong_output=output_s.astype(str),
        weak_output=output_w.astype(str),
        split=split.astype(str)
    )
    print(f"Saved embeddings & labels to {args.out_npz} | shape={embs.shape}")

if __name__ == "__main__":
    main()
