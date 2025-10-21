#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os, re
from pathlib import Path
import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict

def to_jsonable(x):
    # 把 list / dict 等转成 JSON 字符串，其他保持原样或转 str
    if isinstance(x, (list, dict)):
        return json.dumps(x, ensure_ascii=False)
    return x

def norm_text(s: str) -> str:
    # 轻度归一化，供后续按文本对齐：去首尾空白、归一空格、转小写（如你不想转小写可去掉最后一行）
    s = (s or "").replace("\u00A0", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s.strip())
    return s.lower()

def export_one_split(ds: Dataset, out_csv: Path, add_norm_cols: bool):
    # 将 ds（一个 split）转成 DataFrame，并规范列名
    # MBPP 常见字段：task_id, text, prompt, code, test_list
    # 我们统一生成：task_id, prompt_text, prompt_text_norm, test_list, test_list_len, split
    df = ds.to_pandas()

    has_text   = "text"   in df.columns
    has_prompt = "prompt" in df.columns

    # 选择 prompt_text
    if has_text and df["text"].notna().any():
        df["prompt_text"] = df["text"].fillna("")
    elif has_prompt:
        df["prompt_text"] = df["prompt"].fillna("")
    else:
        # 兜底：合成一个空列
        df["prompt_text"] = ""

    # 规范 test_list
    if "test_list" in df.columns:
        df["test_list_len"] = df["test_list"].apply(lambda x: len(x) if isinstance(x, list) else 0)
        df["test_list"] = df["test_list"].apply(to_jsonable)
    else:
        df["test_list"] = ""
        df["test_list_len"] = 0

    # 仅保留关心的列，同时保留原始 prompt/text 便于排查
    keep = []
    for c in ["task_id", "prompt_text", "test_list", "test_list_len", "text", "prompt", "code"]:
        if c in df.columns:
            keep.append(c)
    df = df[keep]

    # 可选：加入标准化文本列，后续做文本 join 时更稳
    if add_norm_cols:
        df["prompt_text_norm"] = df["prompt_text"].astype(str).map(norm_text)

    # 保存
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved {out_csv}  rows={len(df)}  cols={len(df.columns)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="sanitized", choices=["sanitized", "full"],
                    help="MBPP 配置名（HF 上常用 sanitized 或 full）")
    ap.add_argument("--split", default="all", choices=["train","validation","test","all"],
                    help="导出哪个 split")
    ap.add_argument("--out_dir", default="./data/mbpp_hf_csv",
                    help="CSV 输出目录")
    ap.add_argument("--add-norm", action="store_true",
                    help="导出额外的 prompt_text_norm 列（做文本对齐更稳）")
    args = ap.parse_args()

    name = "mbpp"
    print(f"[INFO] Loading dataset: {name}  config={args.config}  split={args.split}")
    ds = load_dataset(name, name=args.config)

    out_dir = Path(args.out_dir)
    if args.split == "all":
        for sp in ["train", "validation", "test"]:
            if sp not in ds:
                print(f"[WARN] Split '{sp}' not present in this config, skip.")
                continue
            out_csv = out_dir / f"mbpp_{args.config}_{sp}.csv"
            export_one_split(ds[sp], out_csv, add_norm_cols=args.add_norm)

        # 额外输出一个 all 合并版，方便你一次性 merge
        parts = []
        for sp in ["train", "validation", "test"]:
            p = out_dir / f"mbpp_{args.config}_{sp}.csv"
            if p.exists():
                pdf = pd.read_csv(p)
                pdf["split"] = sp
                parts.append(pdf)
        if parts:
            all_df = pd.concat(parts, ignore_index=True)
            all_path = out_dir / f"mbpp_{args.config}_all.csv"
            all_df.to_csv(all_path, index=False)
            print(f"[OK] Saved {all_path}  rows={len(all_df)}  cols={len(all_df.columns)}")
    else:
        if args.split not in ds:
            raise SystemExit(f"[ERR] Split '{args.split}' not found in HF dataset.")
        out_csv = out_dir / f"mbpp_{args.config}_{args.split}.csv"
        export_one_split(ds[args.split], out_csv, add_norm_cols=args.add_norm)

if __name__ == "__main__":
    main()
