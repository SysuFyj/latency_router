#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
import numpy as np

# —— 额外依赖 ——
import subprocess, tempfile, os, ast, json, textwrap
from datasets import load_dataset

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
        rf"(?:FINAL ANSWER|ANSWER|ANS)\s*[:：\-]?\s*\(*\s*\b([{choices}])\b\s*\)*",
        rf"(?:答案|选择|选项)\s*[:：\-]?\s*\(*\s*\b([{choices}])\b\s*\)*",
        rf"(?:CHOOSE|PICK)\s*[:：\-]?\s*\(*\s*\b([{choices}])\b\s*\)*",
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


# ========= 判对逻辑（ARC/MMLU/GSM8K） =========
def judge_choice(df: pd.DataFrame, col_output="output", col_gold="gold", choices="ABCDE") -> pd.Series:
    pred = df[col_output].astype(str).apply(clean_output).apply(lambda x: extract_letters_after_hashes(x, 3))
    gold = df[col_gold].astype(str).apply(lambda x: extract_choice_letter(x, choices))
    return (pred.str.upper() == gold.str.upper())

def judge_gsm8k(df: pd.DataFrame, col_output="output", col_gold="gold") -> pd.Series:
    gold = df[col_gold].astype(str).apply(lambda x: extract_number_after_hashes(x, 4))
    out_raw = df[col_output].astype(str).apply(clean_output)
    pred = out_raw.apply(lambda x: extract_number_after_hashes(x, 3))

    gold = gold.where(gold != "", df[col_gold].astype(str).apply(extract_number_answer))
    pred = pred.where(pred != "", out_raw.apply(extract_number_answer))

    gold_num = gold.apply(to_decimal_or_none)
    pred_num = pred.apply(to_decimal_or_none)
    return (gold_num == pred_num)


# ========= MBPP：抽 code / 函数名 / 执行测试 =========
CODE_FENCE_RE = re.compile(r"```(?:\s*python)?\s*([\s\S]*?)```", flags=re.IGNORECASE)

def extract_code_block(answer: str) -> str:
    if pd.isna(answer):
        return ""
    s = clean_output(answer)
    m = CODE_FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    # 退而求其次：把连续的 def/class 段取出
    lines, in_block = [], False
    for ln in s.splitlines():
        if re.match(r"^\s*(def|class)\s+\w+\s*\(", ln):
            in_block = True
        if in_block:
            lines.append(ln)
    code = "\n".join(lines).strip()
    return code if code else s.strip()

def extract_func_name_from_code(py_code: str) -> str | None:
    m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", py_code)
    return m.group(1) if m else None

def extract_func_name_from_tests(test_list: list[str]) -> str | None:
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    for t in test_list:
        m = pat.search(t)
        if m:
            name = m.group(1)
            if name not in {"assert", "print", "len", "range"}:
                return name
    return None

def rename_function(py_code: str, expected: str) -> str:
    m = re.search(r"(^\s*def\s+)([A-Za-z_]\w*)(\s*\()", py_code, flags=re.MULTILINE)
    if not m:
        return py_code
    return py_code[:m.start(2)] + expected + py_code[m.end(2):]

def parse_list_field(x) -> list[str]:
    if isinstance(x, list):
        return [str(t) for t in x]
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    # 1) JSON
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    # 2) Python 字面量
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    # 3) 逐行
    return [ln for ln in s.splitlines() if ln.strip()]

def run_mbpp_case(candidate_code: str, setup_code: str, test_list: list[str], timeout_s: int = 5) -> tuple[bool, str]:
    tests = "\n".join(test_list)
    program = "\n\n".join([
        candidate_code.strip(),
        (setup_code or "").strip(),
        tests
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout_s, text=True)
        ok = (proc.returncode == 0)
        log = (proc.stdout or "") + ("\n" + (proc.stderr or ""))
        return ok, ("" if ok else log.strip())
    except subprocess.TimeoutExpired:
        return False, f"[Timeout] >{timeout_s}s"
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass

# —— 从 Hugging Face 抽取 MBPP 测试用例并构建可合并的 DataFrame ——
def load_mbpp_hf_table(hf_config: str, split: str) -> pd.DataFrame:
    """
    返回包含以下列的 DataFrame：
    task_id, prompt_text, gold_code, setup, test_list, challenge_test_list
    """
    if hf_config == "full":
        ds = load_dataset("mbpp", split=split)
        # full: fields 有 task_id, text, code, test_setup_code, test_list, challenge_test_list
        def row_map(r):
            return {
                "task_id": int(r["task_id"]),
                "prompt_text": r.get("text", ""),
                "gold_code": r.get("code", ""),
                "setup": r.get("test_setup_code", "") or "",
                "test_list": r.get("test_list", []) or [],
                "challenge_test_list": r.get("challenge_test_list", []) or [],
            }
    elif hf_config == "sanitized":
        ds = load_dataset("mbpp", "sanitized", split=split)
        # sanitized: task_id, prompt, code, test_imports, test_list
        def row_map(r):
            return {
                "task_id": int(r["task_id"]),
                "prompt_text": r.get("prompt", ""),
                "gold_code": r.get("code", ""),
                "setup": r.get("test_imports", "") or "",
                "test_list": r.get("test_list", []) or [],
                "challenge_test_list": [],  # 没有该列
            }
    elif hf_config == "mbppplus":
        ds = load_dataset("mbppplus", split=split)
        # mbppplus：通常继承 sanitized 字段并扩展测试
        def row_map(r):
            return {
                "task_id": int(r.get("task_id", r.get("task_id_int", -1))),
                "prompt_text": r.get("prompt", r.get("text", "")),
                "gold_code": r.get("code", ""),
                "setup": r.get("test_imports", r.get("test_setup_code", "")) or "",
                "test_list": r.get("test_list", []) or [],
                "challenge_test_list": r.get("challenge_test_list", []) or [],
            }
    else:
        raise ValueError(f"Unknown hf_config={hf_config}")

    rows = [row_map(r) for r in ds]
    return pd.DataFrame(rows)
def to_int_id(series):
    # 兼容 "386"、386、"mbpp-386" 等：提取数字并转为可空整型 Int64
    s = series.astype(str).str.extract(r'(\d+)', expand=False)
    return pd.to_numeric(s, errors="coerce").astype("Int64")
def maybe_merge_mbpp_from_hf(df: pd.DataFrame,
                             mbpp_hf_config: str,
                             mbpp_hf_split: str,
                             join_on: str,
                             id_col: str,
                             text_col: str) -> pd.DataFrame:
    """
    把 HF 的 setup/tests/gold 并入到 df：
    - join_on='id'  : 用 df[id_col] == hf.task_id
    - join_on='text': 用 df[text_col] == hf.prompt_text
    """
    # 允许一次性组合 split（all）
    if mbpp_hf_split == "all":
        hf_df = pd.concat([
            load_mbpp_hf_table(mbpp_hf_config, s)
            for s in ["train", "validation", "test"]
        ], ignore_index=True)
    else:
        hf_df = load_mbpp_hf_table(mbpp_hf_config, mbpp_hf_split)
    df[id_col] = to_int_id(df[id_col])
    hf_df["task_id"] = to_int_id(hf_df["task_id"])
    if join_on == "id":
        if id_col not in df.columns:
            raise ValueError(f"[MBPP] join_on=id 需要 CSV 含列 {id_col}")
        merged = df.merge(hf_df, left_on=id_col, right_on="task_id", how="left")
    elif join_on == "text":
        if text_col not in df.columns:
            raise ValueError(f"[MBPP] join_on=text 需要 CSV 含列 {text_col}")
        merged = df.merge(hf_df, left_on=text_col, right_on="prompt_text", how="left")
    else:
        raise ValueError(f"join_on must be 'id' or 'text'")

    missing = merged["test_list"].isna().sum()
    if missing:
        print(f"[WARN] 有 {missing} 条样本未在 HF 数据集中匹配到测试用例（join_on={join_on}).", file=sys.stderr)
#test
    if "id_raw" not in df.columns:
        df["id_raw"] = df[id_col].astype(str)

    # 右表的可用 task_id 集合
    hf_ids = set(hf_df["task_id"].dropna().astype("Int64").tolist())

    # 左表里：被成功规范化成整数的、但不在 HF 里的 id
    df_ids = df[[id_col, "id_raw", text_col]].copy()
    df_ids["id_ok"] = df_ids[id_col].notna()
    df_ids["in_hf"] = df_ids[id_col].isin(hf_ids)

    unmatched_by_id = df_ids[(df_ids["id_ok"]) & (~df_ids["in_hf"])].copy()

    # 另外一类：规范化失败（比如 q_id 里没有数字）
    failed_parse = df_ids[~df_ids["id_ok"]].copy()

    print(f"[DEBUG] 规范化成功但不在 HF 的样本数: {len(unmatched_by_id)}")
    print(f"[DEBUG] q_id 规范化失败的样本数: {len(failed_parse)}")

    # 看几条具体的
    print(unmatched_by_id.head(10).to_string(index=False))

    # 合并后的未匹配行（以 test_list 是否为 NaN 判断）
    unmatched_after_merge = merged[merged["test_list"].isna()].copy()
    cols_show = [id_col, "id_raw", text_col, "prompt_text", "task_id"]
    cols_show = [c for c in cols_show if c in unmatched_after_merge.columns]
    print("\n[DEBUG] 合并后未匹配样本（前 10 行）：")
    print(unmatched_after_merge[cols_show].head(10).to_string(index=False))

    # 落地成 CSV，方便仔细看
    unmatched_after_merge.to_csv("./data/debug_mbpp_unmatched_by_id.csv", index=False)
    print("[DEBUG] 导出未匹配明细到 ./data/debug_mbpp_unmatched_by_id.csv")
        # 把缺省列补空，便于后续访问
    for col in ["setup", "test_list", "challenge_test_list", "gold_code"]:
        if col not in merged.columns:
            merged[col] = [] if col.endswith("_list") else ""

    # 统一类型
    merged["test_list"] = merged["test_list"].apply(lambda x: x if isinstance(x, list) else parse_list_field(x))
    merged["challenge_test_list"] = merged["challenge_test_list"].apply(lambda x: x if isinstance(x, list) else parse_list_field(x))
    merged["setup"] = merged["setup"].fillna("")
    merged["gold_code"] = merged["gold_code"].fillna("")
    return merged

def judge_mbpp_from_merged(merged_df: pd.DataFrame,
                           output_col: str,
                           use_challenge: bool,
                           timeout_s: int,
                           log_fail: bool) -> pd.Series:
    passes, logs = [], []
    for _, row in merged_df.iterrows():
        gold_code = str(row.get("gold_code", "")) if not pd.isna(row.get("gold_code", "")) else ""
        expected_name = extract_func_name_from_code(gold_code)

        base_tests = row.get("test_list", [])
        if use_challenge:
            base_tests = list(base_tests) + list(row.get("challenge_test_list", []))

        if not expected_name:
            guessed = extract_func_name_from_tests(base_tests)
            if guessed:
                expected_name = guessed

        cand_code = extract_code_block(row[output_col])
        if expected_name:
            cand_code = rename_function(cand_code, expected_name)

        setup = str(row.get("setup", "")) if not pd.isna(row.get("setup", "")) else ""
        ok, log = run_mbpp_case(cand_code, setup, base_tests, timeout_s=timeout_s)
        passes.append(ok)
        logs.append("" if ok else log)

    if log_fail:
        bad = merged_df.loc[[not x for x in passes], [output_col, "gold_code"]].copy()
        bad["fail_log"] = [m for m in logs if m]
        print("\n[MBPP 失败样本（部分）]")
        print(bad.head(5))

    return pd.Series(passes, index=merged_df.index, dtype=bool)

# ========= 延迟/TTFT 抽取 =========
def pick_latency_ms(df: pd.DataFrame) -> np.ndarray:
    if "te2e" in df.columns:
        return (pd.to_numeric(df["te2e"], errors="coerce") * 1000.0).to_numpy()
    for c in ["latency_ms", "e2e_ms", "end2end_ms"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce").to_numpy()
    return np.full(len(df), -1.0, dtype=np.float32)

def get_ttft_series(df: pd.DataFrame) -> pd.Series:
    for c in ["ttft", "ttft_s", "ttft_sec"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    if "t_first" in df.columns and "t0" in df.columns:
        t_first = pd.to_numeric(df["t_first"], errors="coerce")
        t0 = pd.to_numeric(df["t0"], errors="coerce")
        return t_first - t0
    if "ttft_ms" in df.columns:
        return pd.to_numeric(df["ttft_ms"], errors="coerce") / 1000.0
    return pd.Series([np.nan] * len(df), index=df.index, dtype="float64")


# ========= 主流程 =========
def get_args():
    ap = argparse.ArgumentParser(description="合并强/弱模型评测，生成路由输入 CSV")
    ap.add_argument("--task", choices=["arc", "gsm8k", "mmlu","musr","mbpp"], required=True,
                    help="arc/mmlu/musr=choice；gsm8k=数字；mbpp=Python 代码执行式评测")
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

    # —— MBPP 相关（从 Hugging Face 抽取） ——
    ap.add_argument("--mbpp-hf-config", choices=["full","sanitized","mbppplus"], default="full",
                    help="从 HF 读取哪种 MBPP 变体：full(默认)/sanitized/mbppplus")
    ap.add_argument("--mbpp-hf-split", choices=["train","validation","test","all"], default="all",
                    help="读取哪个 split，默认 test；all 表示三者合并")
    ap.add_argument("--mbpp-id-col", default="q_id",
                    help="你 CSV 中与 MBPP 题目对齐的列名（默认 task_id）")
    ap.add_argument("--mbpp-join-on", choices=["id","text"], default="id",
                    help="与 HF 数据合并方式：id=按 task_id；text=按题面文本（兜底）")
    ap.add_argument("--mbpp-use-challenge", action="store_true",
                    help="是否把 challenge_test_list 也合入评测")
    ap.add_argument("--mbpp-timeout", type=int, default=5,
                    help="每题执行超时时间（秒），默认 5s")
    ap.add_argument("--mbpp-log-fail", action="store_true",
                    help="打印部分失败样本与日志")
    return ap.parse_args()

def main():
    args = get_args()

    df_w = pd.read_csv(args.weak, sep=args.sep)
    df_s = pd.read_csv(args.strong, sep=args.sep)

    # ========== MBPP：把 HF 测试用例合并到弱/强两个表 ==========
    if args.task == "mbpp":
        df_w = maybe_merge_mbpp_from_hf(
            df_w,
            mbpp_hf_config=args.mbpp_hf_config,
            mbpp_hf_split=args.mbpp_hf_split,
            join_on=args.mbpp-join_on if hasattr(args, "mbpp-join_on") else args.mbpp_join_on,  # 兼容某些 argparse 处理
            id_col=args.mbpp_id_col,
            text_col=args.text_col,
        )
        df_s = maybe_merge_mbpp_from_hf(
            df_s,
            mbpp_hf_config=args.mbpp_hf_config,
            mbpp_hf_split=args.mbpp_hf_split,
            join_on=args.mbpp-join_on if hasattr(args, "mbpp-join_on") else args.mbpp_join_on,
            id_col=args.mbpp_id_col,
            text_col=args.text_col,
        )

    # ========== 先按 remote 侧 TTFT 过滤 ==========
    is_remote_strong = (args.remote == "strong")
    df_remote = df_s if is_remote_strong else df_w
    df_local  = df_w if is_remote_strong else df_s

    has_text_cols = (args.text_col in df_w.columns) and (args.text_col in df_s.columns)

    if has_text_cols:
        ttft_remote = get_ttft_series(df_remote)
        before_n = len(df_remote)
        df_remote = df_remote[ttft_remote.notna()]
        after_n = len(df_remote)
        if before_n != after_n:
            print(f"[INFO] remote 侧因 TTFT 为空删除 {before_n - after_n} 行（文本对齐模式）", file=sys.stderr)
        if is_remote_strong:
            df_s = df_remote
        else:
            df_w = df_remote
    else:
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
    if args.task in {"arc", "mmlu", "musr"}:
        weak_correct = judge_choice(df_w, args.output_col, args.gold_col, args.choices)
        strong_correct = judge_choice(df_s, args.output_col, args.gold_col, args.choices)

    elif args.task == "gsm8k":
        weak_correct = judge_gsm8k(df_w, args.output_col, args.gold_col)
        strong_correct = judge_gsm8k(df_s, args.output_col, args.gold_col)

    else:  # mbpp：执行式 Pass@1（使用已合并的 HF 列）
        weak_correct = judge_mbpp_from_merged(
            df_w,
            output_col=args.output_col,
            use_challenge=args.mbpp_use_challenge,
            timeout_s=args.mbpp_timeout,
            log_fail=args.mbpp_log_fail,
        )
        strong_correct = judge_mbpp_from_merged(
            df_s,
            output_col=args.output_col,
            use_challenge=args.mbpp_use_challenge,
            timeout_s=args.mbpp_timeout,
            log_fail=False,
        )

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
            "weak_output": df_w[args.output_col].astype(str),
        })
        right = pd.DataFrame({
            "text": df_s[args.text_col].astype(str),
            "strong_correct": strong_correct.astype(int),
            "latency_strong_ms": strong_lat_ms,
            "strong_output": df_s[args.output_col].astype(str),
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
            "weak_output": df_w[args.output_col].astype(str).iloc[:n].to_numpy(),
            "strong_output": df_s[args.output_col].astype(str).iloc[:n].to_numpy(),
        })

    # —— 列顺序与名称固定 ——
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
