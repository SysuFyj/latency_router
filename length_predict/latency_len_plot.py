#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot length–latency relationships from LLM run logs (CSV).

Expected columns (case-sensitive):
    t0,t_first,t_end,ttft,tgen,te2e,output,idx,model_kind,model_name,
    q_id,q_len_chars,gold,prompt,concurrency

Definitions:
- Prefill latency  = ttft (time to first token)
- Decode latency   = tgen (generation time)
- End-to-end time  = te2e
- Answer length    = number of characters in output after removing <think>...</think>
- Prompt length    = len(prompt) in characters

Usage:
    python latency_len_plot.py --csv path/to/file.csv --out_dir ./plots

Notes:
- No tokenizer dependency; we work with character length. You can extend with tokens later.
- Figures are saved to --out_dir. If a latency column is missing, that figure is skipped.
"""
import argparse
import os
import re
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input CSV file.")
    ap.add_argument("--out_dir", default="plots", help="Directory to save figures.")
    ap.add_argument("--dpi", type=int, default=140, help="Figure DPI.")
    ap.add_argument("--show", action="store_true", help="Also show the plots interactively.")
    return ap.parse_args()


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (DOTALL)."""
    if text is None:
        return ""
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()


def ensure_numeric(df: pd.DataFrame, cols: Tuple[str, ...]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    if a.notna().sum() >= 2 and b.notna().sum() >= 2:
        return float(a.corr(b))
    return float("nan")


def scatter_with_fit(x: pd.Series, y: pd.Series, xlabel: str, ylabel: str, title: str, save_path: str, dpi: int) -> None:
    """Make a scatter plot and a simple linear fit. One figure per call."""
    mask = x.notna() & y.notna()
    x_ = x[mask].astype(float).values
    y_ = y[mask].astype(float).values
    if len(x_) == 0:
        print(f"[skip] No valid points for: {title}")
        return

    plt.figure()
    plt.scatter(x_, y_)
    # If 2+ points, add a linear fit
    if len(x_) >= 2:
        k, b = np.polyfit(x_, y_, 1)
        xs = np.linspace(min(x_), max(x_), 100)
        ys = k * xs + b
        plt.plot(xs, ys, label=f"y ≈ {k:.3g}x + {b:.3g}")
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[saved] {save_path}")


def main():
    args = parse_args()
    if not os.path.exists(args.csv):
        print(f"[error] CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)

    # Ensure numeric types
    ensure_numeric(df, ("ttft", "tgen", "te2e"))

    # Compute prompt/answer lengths
    if "prompt" not in df.columns:
        df["prompt"] = ""
    if "output" not in df.columns:
        df["output"] = ""

    df["prompt_len_chars"] = df["prompt"].astype(str).str.len()

    # Use strip_think for answer text before length/word count
    df["answer_text"] = df["output"]
    df["answer_len_chars"] = df["answer_text"].astype(str).str.len()
    df["answer_word_count"] = df["answer_text"].apply(lambda s: len(str(s).split()))
    df["total_len_chars"] = df["prompt_len_chars"] + df["answer_len_chars"]

    # Print quick stats
    print(f"Samples: {len(df)}")
    if "ttft" in df.columns:
        print("corr(prompt_len_chars, ttft) =", safe_corr(df["prompt_len_chars"], df["ttft"]))
        # NEW: prefill vs answer length
        print("corr(answer_len_chars, ttft) =", safe_corr(df["answer_len_chars"], df["ttft"]))
    if "tgen" in df.columns:
        print("corr(answer_len_chars, tgen) =", safe_corr(df["answer_len_chars"], df["tgen"]))
        # NEW: decode vs prompt length
        print("corr(prompt_len_chars, tgen) =", safe_corr(df["prompt_len_chars"], df["tgen"]))
    if "te2e" in df.columns:
        print("corr(total_len_chars, te2e)   =", safe_corr(df["total_len_chars"], df["te2e"]))
        # NEW: e2e vs prompt length
        print("corr(prompt_len_chars, te2e)  =", safe_corr(df["prompt_len_chars"], df["te2e"]))

    # Plots (existing)
    if "ttft" in df.columns:
        scatter_with_fit(
            df["prompt_len_chars"], df["ttft"],
            xlabel="Prompt length (chars)",
            ylabel="TTFT (s)",
            title="Prefill latency vs Prompt length",
            save_path=os.path.join(args.out_dir, "prefill_vs_prompt.png"),
            dpi=args.dpi
        )

    if "tgen" in df.columns:
        scatter_with_fit(
            df["answer_len_chars"], df["tgen"],
            xlabel="Answer length (chars, <think> removed)",
            ylabel="Decode time (s)",
            title="Decode latency vs Answer length",
            save_path=os.path.join(args.out_dir, "decode_vs_answer.png"),
            dpi=args.dpi
        )

    if "te2e" in df.columns:
        scatter_with_fit(
            df["total_len_chars"], df["te2e"],
            xlabel="Total length (prompt + answer chars)",
            ylabel="End-to-end time (s)",
            title="E2E latency vs Total length",
            save_path=os.path.join(args.out_dir, "e2e_vs_total.png"),
            dpi=args.dpi
        )

    # NEW: Prompt length vs decode (tgen)
    if "tgen" in df.columns:
        scatter_with_fit(
            df["prompt_len_chars"], df["tgen"],
            xlabel="Prompt length (chars)",
            ylabel="Decode time (s)",
            title="Decode latency vs Prompt length",
            save_path=os.path.join(args.out_dir, "decode_vs_prompt.png"),
            dpi=args.dpi
        )

    # NEW: Prompt length vs end-to-end (te2e)
    if "te2e" in df.columns:
        scatter_with_fit(
            df["prompt_len_chars"], df["te2e"],
            xlabel="Prompt length (chars)",
            ylabel="End-to-end time (s)",
            title="E2E latency vs Prompt length",
            save_path=os.path.join(args.out_dir, "e2e_vs_prompt.png"),
            dpi=args.dpi
        )

    # NEW: Answer length vs prefill (ttft)
    if "ttft" in df.columns:
        scatter_with_fit(
            df["answer_len_chars"], df["ttft"],
            xlabel="Answer length (chars, <think> removed)",
            ylabel="TTFT (s)",
            title="Prefill latency vs Answer length",
            save_path=os.path.join(args.out_dir, "prefill_vs_answer.png"),
            dpi=args.dpi
        )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
