#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
import numpy as np


# ========= 清洗与抽取 =========
def clean_output(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    return s.strip()

def extract_choice_letter(s: str, choices: str = "ABCDE") -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    # 去掉题面里的“选项列举”
    lines = []
    for ln in s.splitlines():
        if re.match(rf"^\s*[{choices}]\s*[\.\):\-]\s+", ln.strip(), flags=re.I):
            continue
        lines.append(ln)
    s = "\n".join(lines).strip().upper()

    patterns = [
        rf"(?:FINAL ANSWER|ANSWER|ANS)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
        rf"(?:答案|选择|选项)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
        rf"(?:CHOOSE|PICK)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
    ]
    for pat in patterns:
        m = re.search(pat, s, flags=re.I)
        if m:
            return m.group(1)

    cands = re.findall(rf"(?:^|[^A-Z])([{choices}])(?:[^A-Z]|$)", s)
    return cands[-1] if cands else ""
def extract_letters_after_hashes(s: str, n_hashes: int) -> str:
    if pd.isna(s):
        return ""
    txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
    pat = rf"(?:^|\s){'#' * n_hashes}\s*([A-Z]+)"
    letters = re.findall(pat, txt)
    return letters[-1] if letters else ""
def extract_number_after_hashes(s: str, n_hashes: int) -> str:
    if pd.isna(s):
        return ""
    txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
    pat = rf"(?:^|\s)#{n_hashes}\s*([-+]?\d+(?:\.\d+)?)"
    nums = re.findall(pat, txt)
    return nums[-1] if nums else ""

def extract_number_answer(s: str) -> str:
    if pd.isna(s):
        return ""
    txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
    num_pat = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

    # 优先 #### / ###（GSM8K 风格）
    for n_hashes in (4, 3):
        m_all = re.findall(rf"(?:^|[\s\(])#{n_hashes}\s*({num_pat})", txt, flags=re.I)
        if m_all:
            return m_all[-1]

    # 关键词
    pats = [
        rf"\bFINAL\s+ANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bANS\b\.?\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bTHE\s+ANSWER\s+IS\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bRESULT\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"答案\s*[:：\-]?\s*({num_pat})",
    ]
    for pat in pats:
        m = re.search(pat, txt, flags=re.I)
        if m:
            return m.group(1)

    nums = re.findall(num_pat, txt)
    return nums[-1] if nums else ""

def to_decimal_or_none(s: str):
    if s is None:
        return None
    t = str(s).strip().replace(",", "")
    if t == "":
        return None
    try:
        return Decimal(t)
    except InvalidOperation:
        return None


# ========= 判对逻辑 =========
def judge_choice(df: pd.DataFrame, col_output="output", col_gold="gold", choices="ABCDE") -> pd.Series:
    pred = df[col_output].astype(str).apply(clean_output).apply(lambda x: extract_letters_after_hashes(x, 3))
    gold = df[col_gold].astype(str).apply(lambda x: extract_choice_letter(x, choices))
    return (pred.str.upper() == gold.str.upper())

def judge_gsm8k(df: pd.DataFrame, col_output="output", col_gold="gold") -> pd.Series:
    # gold: #### num；output: ### num；都没有时兜底通用抽取
    gold = df[col_gold].astype(str).apply(lambda x: extract_number_after_hashes(x, 4))
    out_raw = df[col_output].astype(str).apply(clean_output)
    pred = out_raw.apply(lambda x: extract_number_after_hashes(x, 3))

    gold = gold.where(gold != "", df[col_gold].astype(str).apply(extract_number_answer))
    pred = pred.where(pred != "", out_raw.apply(extract_number_answer))

    gold_num = gold.apply(to_decimal_or_none)
    pred_num = pred.apply(to_decimal_or_none)
    return (gold_num == pred_num)


# ========= 延迟/TTFT 抽取 =========
def pick_latency_ms(df: pd.DataFrame) -> np.ndarray:
    """
    优先使用 te2e(秒) -> *1000；其次 latency_ms；都没有则返回 -1。
    """
    if "te2e" in df.columns:
        return (pd.to_numeric(df["te2e"], errors="coerce") * 1000.0).to_numpy()
    for c in ["latency_ms", "e2e_ms", "end2end_ms"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce").to_numpy()
    return np.full(len(df), -1.0, dtype=np.float32)

def get_ttft_series(df: pd.DataFrame) -> pd.Series:
    """
    返回秒级 TTFT（float），无法获取时返回全 NaN。
    判空逻辑：NaN 即视为“空”。
    优先列：ttft / ttft_s / ttft_sec；
    其次：t_first - t0；
    再次：ttft_ms / 1000。
    """
    for c in ["ttft", "ttft_s", "ttft_sec"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    if "t_first" in df.columns and "t0" in df.columns:
        t_first = pd.to_numeric(df["t_first"], errors="coerce")
        t0 = pd.to_numeric(df["t0"], errors="coerce")
        return t_first - t0
    if "ttft_ms" in df.columns:
        return pd.to_numeric(df["ttft_ms"], errors="coerce") / 1000.0
    # 无法推断则给 NaN
    return pd.Series([np.nan] * len(df), index=df.index, dtype="float64")


# ========= 主流程 =========
def get_args():
    ap = argparse.ArgumentParser(description="合并强/弱模型评测，生成路由输入 CSV")
    ap.add_argument("--task", choices=["arceasy", "gsm8k", "mmlu","musr","mbpp"], required=True,
                    help="arceasy=choice 判题；gsm8k=数字判题;musr=多步推理；mmlu=通用大数据集；mbpp=python代码任务")
    ap.add_argument("--weak", required=True, help="弱模型评测 CSV（含 text/output/gold/延迟）")
    ap.add_argument("--strong", required=True, help="强模型评测 CSV（含 text/output/gold/延迟）")
    ap.add_argument("--out", required=True, help="输出 CSV 路径")
    ap.add_argument("--sep", default=",", help="输入 CSV 分隔符（默认 ,）")
    ap.add_argument("--text-col", default="prompt")
    ap.add_argument("--output-col", default="output")
    ap.add_argument("--gold-col", default="gold")
    ap.add_argument("--choices", default="ABCDE", help="ARC/choice 题可选字母（默认 ABCDE）")
    ap.add_argument("--remote", choices=["weak", "strong"], default="strong",
                    help="指定哪一侧是 remote（默认 strong）")
    return ap.parse_args()

def main():
    args = get_args()

    df_w = pd.read_csv(args.weak, sep=args.sep)
    df_s = pd.read_csv(args.strong, sep=args.sep)

    # ========== 先按 remote 侧 TTFT 过滤 ==========
    is_remote_strong = (args.remote == "strong")
    df_remote = df_s if is_remote_strong else df_w
    df_local  = df_w if is_remote_strong else df_s

    has_text_cols = (args.text_col in df_w.columns) and (args.text_col in df_s.columns)

    if has_text_cols:
        # 文本对齐：仅过滤 remote 侧，随后 inner join 会自然去除对应 local 行
        ttft_remote = get_ttft_series(df_remote)
        before_n = len(df_remote)
        df_remote = df_remote[ttft_remote.notna()]
        after_n = len(df_remote)
        if before_n != after_n:
            print(f"[INFO] remote 侧因 TTFT 为空删除 {before_n - after_n} 行（文本对齐模式）", file=sys.stderr)

        # 放回
        if is_remote_strong:
            df_s = df_remote
        else:
            df_w = df_remote

    else:
        # 行号对齐：对齐用相同掩码同步删除两边对应行
        n0 = min(len(df_w), len(df_s))
        if is_remote_strong:
            ttft_remote = get_ttft_series(df_s).iloc[:n0]
            mask = ttft_remote.notna().to_numpy()
            before_n = n0
            df_w = df_w.iloc[:n0][mask]
            df_s = df_s.iloc[:n0][mask]
            after_n = len(df_w)
        else:
            ttft_remote = get_ttft_series(df_w).iloc[:n0]
            mask = ttft_remote.notna().to_numpy()
            before_n = n0
            df_w = df_w.iloc[:n0][mask]
            df_s = df_s.iloc[:n0][mask]
            after_n = len(df_w)
        if before_n != after_n:
            print(f"[INFO] remote 侧因 TTFT 为空删除 {before_n - after_n} 行（行号对齐模式）", file=sys.stderr)

    # ========== 判对 ==========
    if args.task == "arceasy" or args.task == 'mmlu' or args.task=='musr':
        weak_correct = judge_choice(df_w, args.output_col, args.gold_col, args.choices)
        strong_correct = judge_choice(df_s, args.output_col, args.gold_col, args.choices)
    else:  # gsm8k
        weak_correct = judge_gsm8k(df_w, args.output_col, args.gold_col)
        strong_correct = judge_gsm8k(df_s, args.output_col, args.gold_col)

    # ========== 延迟 ==========
    weak_lat_ms = pick_latency_ms(df_w)
    strong_lat_ms = pick_latency_ms(df_s)

    # ========== 对齐 ==========
    if (args.text_col in df_w.columns) and (args.text_col in df_s.columns):
        use_index_align = False
        left = pd.DataFrame({
            "text": df_w[args.text_col].astype(str),
            "weak_correct": weak_correct.astype(int),
            "latency_weak_ms": weak_lat_ms,
            "weak_output": df_w[args.output_col].astype(str),   # ← 新增
        })
        right = pd.DataFrame({
            "text": df_s[args.text_col].astype(str),
            "strong_correct": strong_correct.astype(int),
            "latency_strong_ms": strong_lat_ms,
            "strong_output": df_s[args.output_col].astype(str), # ← 新增
        })
        out = pd.merge(left, right, on="text", how="inner")
        if len(out) < min(len(df_w), len(df_s)) * 0.8:
            print("[WARN] text 对齐样本过少，退化为行号对齐。", file=sys.stderr)
            use_index_align = True
    else:
        use_index_align = True

    if use_index_align:
        n = min(len(df_w), len(df_s))
        out = pd.DataFrame({
            "text": (df_w[args.text_col].astype(str).iloc[:n]
                     if args.text_col in df_w.columns else pd.Series([f"sample_{i}" for i in range(n)])),
            "weak_correct": weak_correct.astype(int).iloc[:n].to_numpy(),
            "strong_correct": strong_correct.astype(int).iloc[:n].to_numpy(),
            "latency_weak_ms": weak_lat_ms[:n],
            "latency_strong_ms": strong_lat_ms[:n],
            "weak_output": df_w[args.output_col].astype(str).iloc[:n].to_numpy(),    # ← 新增
            "strong_output": df_s[args.output_col].astype(str).iloc[:n].to_numpy(),  # ← 新增
        })

    # 列顺序与名称固定
        out = out[[
        "text",
        "weak_correct", "strong_correct",
        "latency_weak_ms", "latency_strong_ms",
        "weak_output", "strong_output"   
    ]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[OK] Saved: {args.out}  rows={len(out)}")

if __name__ == "__main__":
    main()

# # -*- coding: utf-8 -*-

# import argparse
# import sys
# import re
# from decimal import Decimal, InvalidOperation
# from pathlib import Path

# import pandas as pd
# import numpy as np


# # ========= 清洗与抽取 =========
# def clean_output(text: str) -> str:
#     if pd.isna(text):
#         return ""
#     s = str(text).strip()
#     s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
#     return s.strip()

# def extract_choice_letter(s: str, choices: str = "ABCDE") -> str:
#     if pd.isna(s):
#         return ""
#     s = str(s)
#     s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
#     # 去掉题面里的“选项列举”
#     lines = []
#     for ln in s.splitlines():
#         if re.match(rf"^\s*[{choices}]\s*[\.\):\-]\s+", ln.strip(), flags=re.I):
#             continue
#         lines.append(ln)
#     s = "\n".join(lines).strip().upper()

#     patterns = [
#         rf"(?:FINAL ANSWER|ANSWER|ANS)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
#         rf"(?:答案|选择|选项)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
#         rf"(?:CHOOSE|PICK)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
#     ]
#     for pat in patterns:
#         m = re.search(pat, s, flags=re.I)
#         if m:
#             return m.group(1)

#     cands = re.findall(rf"(?:^|[^A-Z])([{choices}])(?:[^A-Z]|$)", s)
#     return cands[-1] if cands else ""

# def extract_number_after_hashes(s: str, n_hashes: int) -> str:
#     if pd.isna(s):
#         return ""
#     txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
#     pat = rf"(?:^|\s)#{n_hashes}\s*([-+]?\d+(?:\.\d+)?)"
#     nums = re.findall(pat, txt)
#     return nums[-1] if nums else ""

# def extract_number_answer(s: str) -> str:
#     if pd.isna(s):
#         return ""
#     txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
#     num_pat = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

#     # 优先 #### / ###（GSM8K 风格）
#     for n_hashes in (4, 3):
#         m_all = re.findall(rf"(?:^|[\s\(])#{n_hashes}\s*({num_pat})", txt, flags=re.I)
#         if m_all:
#             return m_all[-1]

#     # 关键词
#     pats = [
#         rf"\bFINAL\s+ANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
#         rf"\bANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
#         rf"\bANS\b\.?\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
#         rf"\bTHE\s+ANSWER\s+IS\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
#         rf"\bRESULT\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
#         rf"答案\s*[:：\-]?\s*({num_pat})",
#     ]
#     for pat in pats:
#         m = re.search(pat, txt, flags=re.I)
#         if m:
#             return m.group(1)

#     nums = re.findall(num_pat, txt)
#     return nums[-1] if nums else ""

# def to_decimal_or_none(s: str):
#     if s is None:
#         return None
#     t = str(s).strip().replace(",", "")
#     if t == "":
#         return None
#     try:
#         return Decimal(t)
#     except InvalidOperation:
#         return None


# # ========= 判对逻辑 =========
# def judge_choice(df: pd.DataFrame, col_output="output", col_gold="gold", choices="ABCDE") -> pd.Series:
#     pred = df[col_output].astype(str).apply(clean_output).apply(lambda x: extract_choice_letter(x, choices))
#     gold = df[col_gold].astype(str).apply(lambda x: extract_choice_letter(x, choices))
#     return (pred.str.upper() == gold.str.upper())

# def judge_gsm8k(df: pd.DataFrame, col_output="output", col_gold="gold") -> pd.Series:
#     # gold: #### num；output: ### num；都没有时兜底通用抽取
#     gold = df[col_gold].astype(str).apply(lambda x: extract_number_after_hashes(x, 4))
#     out_raw = df[col_output].astype(str).apply(clean_output)
#     pred = out_raw.apply(lambda x: extract_number_after_hashes(x, 3))

#     gold = gold.where(gold != "", df[col_gold].astype(str).apply(extract_number_answer))
#     pred = pred.where(pred != "", out_raw.apply(extract_number_answer))

#     gold_num = gold.apply(to_decimal_or_none)
#     pred_num = pred.apply(to_decimal_or_none)
#     return (gold_num == pred_num)


# # ========= 延迟抽取 =========
# def pick_latency_ms(df: pd.DataFrame) -> np.ndarray:
#     """
#     优先使用 te2e(秒) -> *1000；其次 latency_ms；都没有则返回 -1。
#     """
#     if "te2e" in df.columns:
#         return (df["te2e"].astype(float) * 1000.0).to_numpy()
#     for c in ["latency_ms", "e2e_ms", "end2end_ms"]:
#         if c in df.columns:
#             return df[c].astype(float).to_numpy()
#     return np.full(len(df), -1.0, dtype=np.float32)


# # ========= 主流程 =========
# def get_args():
#     ap = argparse.ArgumentParser(description="合并强/弱模型评测，生成路由输入 CSV")
#     ap.add_argument("--task", choices=["arc", "gsm8k"], required=True,
#                     help="arc=choice 判题；gsm8k=数字判题")
#     ap.add_argument("--weak", required=True, help="弱模型评测 CSV（含 text/output/gold/延迟）")
#     ap.add_argument("--strong", required=True, help="强模型评测 CSV（含 text/output/gold/延迟）")
#     ap.add_argument("--out", required=True, help="输出 CSV 路径")
#     ap.add_argument("--sep", default=",", help="输入 CSV 分隔符（默认 ,）")
#     ap.add_argument("--text-col", default="prompt")
#     ap.add_argument("--output-col", default="output")
#     ap.add_argument("--gold-col", default="gold")
#     ap.add_argument("--choices", default="ABCDE", help="ARC/choice 题可选字母（默认 ABCDE）")
#     return ap.parse_args()

# def main():
#     args = get_args()

#     df_w = pd.read_csv(args.weak, sep=args.sep)
#     df_s = pd.read_csv(args.strong, sep=args.sep)

#     # 判对
#     if args.task == "arc":
#         weak_correct = judge_choice(df_w, args.output_col, args.gold_col, args.choices)
#         strong_correct = judge_choice(df_s, args.output_col, args.gold_col, args.choices)
#     else:  # gsm8k
#         weak_correct = judge_gsm8k(df_w, args.output_col, args.gold_col)
#         strong_correct = judge_gsm8k(df_s, args.output_col, args.gold_col)

#     # 延迟
#     weak_lat_ms = pick_latency_ms(df_w)
#     strong_lat_ms = pick_latency_ms(df_s)

#     # 对齐：优先用 text 内连接；若无 text 列或连接太小，就按行号对齐
#     if args.text_col in df_w.columns and args.text_col in df_s.columns:
#         use_index_align = False
#         left = pd.DataFrame({
#             "text": df_w[args.text_col].astype(str),
#             "weak_correct": weak_correct.astype(int),
#             "latency_weak_ms": weak_lat_ms
#         })
#         right = pd.DataFrame({
#             "text": df_s[args.text_col].astype(str),
#             "strong_correct": strong_correct.astype(int),
#             "latency_strong_ms": strong_lat_ms
#         })
#         out = pd.merge(left, right, on="text", how="inner")
#         if len(out) < min(len(df_w), len(df_s)) * 0.8:
#             print("[WARN] text 对齐样本过少，退化为行号对齐。", file=sys.stderr)
#             use_index_align = True
#     else:
#         use_index_align = True

#     if use_index_align:
#         n = min(len(df_w), len(df_s))
#         out = pd.DataFrame({
#             "text": (df_w[args.text_col].astype(str).iloc[:n]
#                      if args.text_col in df_w.columns else pd.Series([f"sample_{i}" for i in range(n)])),
#             "weak_correct": weak_correct.astype(int).iloc[:n].to_numpy(),
#             "strong_correct": strong_correct.astype(int).iloc[:n].to_numpy(),
#             "latency_weak_ms": weak_lat_ms[:n],
#             "latency_strong_ms": strong_lat_ms[:n],
#         })

#     # 列顺序与名称按需求固定
#     out = out[["text", "weak_correct", "strong_correct", "latency_weak_ms", "latency_strong_ms"]]

#     Path(args.out).parent.mkdir(parents=True, exist_ok=True)
#     out.to_csv(args.out, index=False)
#     print(f"[OK] Saved: {args.out}  rows={len(out)}")

# if __name__ == "__main__":
#     main()
