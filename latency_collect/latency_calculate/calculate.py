#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
import sys
from pathlib import Path
from decimal import Decimal, InvalidOperation
import subprocess, tempfile, os, ast, json, textwrap

import matplotlib.pyplot as plt
import pandas as pd
import subprocess, tempfile, os, ast, json, textwrap


# ========== 清洗与通用解析 ==========
def clean_output(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).strip()
    # 去掉 <think>...</think>（若仍存在）
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    return s.strip()


def extract_choice_letter(s: str, choices: str = "ABCDE") -> str:
    """从文本中抽取单个大写字母答案（如 ARC/MMLU）。"""
    if pd.isna(s):
        return ""
    s = str(s)

    # 再保险：去掉 <think> 块
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)

    # 去掉题面里的“选项列举行”，避免误判
    lines = []
    for ln in s.splitlines():
        if re.match(rf"^\s*[{choices}]\s*[\.\):\-]\s+", ln.strip(), flags=re.I):
            continue
        lines.append(ln)
    s = "\n".join(lines).strip().upper()

    # 优先匹配带“答案”语义的提示
    pattern_list = [
        rf"(?:FINAL ANSWER|ANSWER|ANS)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
        rf"(?:答案|选择|选项)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
        rf"(?:CHOOSE|PICK)\s*[:：\-]?\s*\(*\s*([{choices}])\s*\)*",
    ]
    for pat in pattern_list:
        m = re.search(pat, s, flags=re.I)
        if m:
            return m.group(1)

    # 兜底：抓独立出现的候选字母，取最后一个（通常更接近结论）
    cands = re.findall(rf"(?:^|[^A-Z])([{choices}])(?:[^A-Z]|$)", s)
    if cands:
        return cands[-1]
    return ""


def extract_number_answer(s: str) -> str:
    """通用数值抽取（兜底）：优先 ####/###，再匹配“FINAL ANSWER/ANSWER/ANS”等，最后取文本中最后一个数字。"""
    if pd.isna(s):
        return ""
    txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)

    # 支持 1,234.56 / -42 / 42.0
    num_pat = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

    # 1) 先抓 #### 和 ###（GSM8K 常见；取最后一个最稳）
    for n_hashes in (4, 3):
        m_all = re.findall(rf"(?:^|[\s\(])#{n_hashes}\s*({num_pat})", txt, flags=re.IGNORECASE)
        if m_all:
            return m_all[-1]

    # 2) 再抓带“答案”语义的关键词，注意词边界，避免 MEANS、HUMANS 等误匹配
    pats = [
        rf"\bFINAL\s+ANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bANSWER\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bANS\b\.?\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bTHE\s+ANSWER\s+IS\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"\bRESULT\b\s*[:：\-=]?\s*\(*\s*({num_pat})\s*\)*",
        rf"答案\s*[:：\-]?\s*({num_pat})",
    ]
    for pat in pats:
        m = re.search(pat, txt, flags=re.IGNORECASE)
        if m:
            return m.group(1)

    # 3) 兜底：抓所有数字，取“最后一个”
    nums = re.findall(num_pat, txt)
    if nums:
        return nums[-1]
    return ""



# ========== GSM8K 专用规则 ==========
def extract_number_after_hashes(s: str, n_hashes: int) -> str:
    """
    提取 '###...#<number>' 样式中的 number。
    - 对于 output：n_hashes=3（### 后的数字）
    - 对于 gold：n_hashes=4（#### 后的数字）
    若匹配到多个，取最后一个（更可能是最终结论）。
    """
    if pd.isna(s):
        return ""
    txt = re.sub(r"<think>.*?</think>", "", str(s), flags=re.DOTALL)
    pat = rf"(?:^|\s)#{n_hashes}\s*([-+]?\d+(?:\.\d+)?)"
    nums = re.findall(pat, txt)
    if nums:
        return nums[-1]
    return ""


def to_decimal_or_none(s: str):
    """将数字字符串安全转为 Decimal；失败返回 None。"""
    if s is None:
        return None
    t = str(s).strip().replace(",", "")
    if t == "":
        return None
    try:
        return Decimal(t)
    except InvalidOperation:
        return None


def normalize_for_compare(x: str, task: str, choices: str):
    if task in {"arc", "mmlu", "choice"}:
        return str(x).strip().upper()
    elif task in {"number"}:
        # number 通用任务时仍走字符串对齐（保留旧逻辑）
        return str(x).strip()
    else:
        return str(x).strip()


def ensure_cols(df: pd.DataFrame, cols: list):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"[WARN] 缺少列：{missing}", file=sys.stderr)
    return all(c in df.columns for c in cols)

# ========== 代码规则 ========
CODE_FENCE_RE = re.compile(
    r"```(?:\s*python)?\s*([\s\S]*?)```",  # 优先三引号 code block（含 ```python）
    flags=re.IGNORECASE
)
def extract_code_block(answer: str) -> str:
    """
    从包含说明+代码的回答中抽取代码主体：
    - 优先三引号 code block
    - 其次抓连续的 def/ class 片段
    - 兜底返回原文（再交给调用侧处理）
    """
    if pd.isna(answer):
        return ""
    s = clean_output(answer)  # 复用你已有的，去 <think> ...
    m = CODE_FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    # 连续的 def/class 片段（不带围栏的情况）
    lines = []
    in_block = False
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
    """
    从 assert 行里粗略抓函数名：形如 foo( ... )
    """
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    for t in test_list:
        m = pat.search(t)
        if m:
            name = m.group(1)
            # 排除内置/常见模块名（粗略过滤）
            if name not in {"assert", "print", "range", "len"}:
                return name
    return None

def rename_function(py_code: str, expected: str) -> str:
    """
    若代码中存在 def XXX(，把 XXX 改名为 expected。
    若不存在 def，则原样返回（尽量不做“臆造包裹”，避免签名不匹配）。
    """
    m = re.search(r"(^\s*def\s+)([A-Za-z_]\w*)(\s*\()", py_code, flags=re.MULTILINE)
    if not m:
        return py_code  # 可能是仅给出表达式/一段逻辑，这里不强行包裹
    return py_code[:m.start(2)] + expected + py_code[m.end(2):]

def parse_list_field(x) -> list[str]:
    """
    把 CSV 里存成字符串的列表解析出来：
    - 首选 JSON
    - 失败再尝试 Python 字面量
    - 都失败就当成换行拆分
    """
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    return [ln for ln in s.splitlines() if ln.strip()]

def run_mbpp_case(candidate_code: str, setup_code: str, test_list: list[str], timeout_s: int = 5) -> tuple[bool, str]:
    """
    在独立进程执行候选代码 + 测试，返回 (是否通过, 失败日志)
    """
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
# ========== 主流程 ==========
def main():
    parser = argparse.ArgumentParser(description="可配置的数据评估与延迟统计脚本")
    parser.add_argument("--data", required=True, help="CSV 数据路径，例如 ./data/remote_arc.csv")
    parser.add_argument("--sep", default=",", help="CSV 分隔符，默认 ,")
    parser.add_argument(
        "--task",
        default="arc",
        choices=["arc", "mmlu", "choice", "gsm8k", "number", "generic"],
        help="数据集/答案类型：choice 类(arc/mmlu/choice)或数值类(gsm8k/number)，或 generic 直接字符串比对",
    )
    parser.add_argument("--mbpp-setup-col", default=None,
                        help="MBPP 的 setup 列名（如 test_setup_code 或 test_imports），默认自动探测")
    parser.add_argument("--mbpp-tests-col", default="test_list",
                        help="MBPP 的基础测试列名，默认 test_list")
    parser.add_argument("--mbpp-challenge-col", default="challenge_test_list",
                        help="MBPP 的挑战测试列名，默认 challenge_test_list")
    parser.add_argument("--mbpp-use-challenge", action="store_true",
                        help="是否把 challenge_test_list 也合入一起评测")
    parser.add_argument("--mbpp-timeout", type=int, default=10,
                        help="每题执行超时时间（秒），默认 5s")
    parser.add_argument("--mbpp-log-fail", action="store_true",
                        help="打印失败样本的简要日志")

    parser.add_argument("--choices", default="ABCDE", help="choice 任务的候选字母范围，默认 ABCDE")
    parser.add_argument("--col-output", default="output", help="模型输出列名，默认 output")
    parser.add_argument("--col-gold", default="gold", help="标准答案列名，默认 gold")
    parser.add_argument(
        "--lat-cols",
        default="ttft,tgen,te2e",
        help="延迟列名，用逗号分隔，默认 ttft,tgen,te2e",
    )
    parser.add_argument(
        "--percentiles",
        default="50,90,95,99",
        help="需要统计的分位点（百分比），逗号分隔，默认 50,90,95,99",
    )
    parser.add_argument("--bins", type=int, default=50, help="直方图分箱数，默认 50")
    parser.add_argument("--save-dir", default=".", help="直方图输出目录，默认当前目录")
    parser.add_argument("--print-dist", action="store_true", help="打印预测分布（仅对 choice/number 任务有意义）")

    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] 数据文件不存在：{data_path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(data_path, sep=args.sep)
    print(df.head())

    if not ensure_cols(df, [args.col_output, args.col_gold]):
        print("[ERROR] 关键列缺失，退出。", file=sys.stderr)
        sys.exit(1)

    # 清洗输出
    df["clean_output"] = df[args.col_output].apply(clean_output)

    # 依据任务类型抽取预测/标准答案
    if args.task in {"arc", "mmlu", "choice"}:
        df["pred"] = df["clean_output"].apply(lambda x: extract_choice_letter(x, args.choices))
        df["_gold_norm"] = df[args.col_gold].apply(lambda x: extract_choice_letter(x, args.choices))

        # 统一比较
        df["_pred_cmp"] = df["pred"].apply(lambda x: normalize_for_compare(x, args.task, args.choices))
        df["_gold_cmp"] = df["_gold_norm"].apply(lambda x: normalize_for_compare(x, args.task, args.choices))
        df["correct"] = (df["_pred_cmp"] == df["_gold_cmp"])

    elif args.task == "gsm8k":
        # **GSM8K 专用规则**
        # gold 用 "#### number"
        df["_gold_norm"] = df[args.col_gold].apply(lambda x: extract_number_after_hashes(x, 4))
        # output 用 "### number"
        df["pred"] = df["clean_output"].apply(lambda x: extract_number_after_hashes(x, 3))

        # 兜底：若未抽到数字，则回退到通用数值抽取
        df.loc[df["_gold_norm"] == "", "_gold_norm"] = df.loc[df["_gold_norm"] == "", args.col_gold].apply(extract_number_answer)
        df.loc[df["pred"] == "", "pred"] = df.loc[df["pred"] == "", "clean_output"].apply(extract_number_answer)

        # 转 Decimal 比较（避免 42 vs 42.0）
        df["_pred_num"] = df["pred"].apply(to_decimal_or_none)
        df["_gold_num"] = df["_gold_norm"].apply(to_decimal_or_none)
        df["correct"] = (df["_pred_num"] == df["_gold_num"])

        if args.print_dist:
            print("\n数值答案样本（前若干）：")
            print(df[["pred", args.col_gold]].head(10))

    elif args.task == "number":
        # 通用数值任务：使用通用抽取
        df["pred"] = df["clean_output"].apply(extract_number_answer)
        df["_gold_norm"] = df[args.col_gold].apply(extract_number_answer)

        df["_pred_num"] = df["pred"].apply(to_decimal_or_none)
        df["_gold_num"] = df["_gold_norm"].apply(to_decimal_or_none)
        df["correct"] = (df["_pred_num"] == df["_gold_num"])

        if args.print_dist:
            print("\n数值答案样本（前若干）：")
            print(df[["pred", "_gold_norm"]].head(10))
#==================
    elif args.task == "mbpp":
        # 需要的列：output（候选回答文本）、gold（官方解，用于拿期望函数名）、
        # setup（test_setup_code 或 test_imports）、test_list、challenge_test_list（可选）
        if not ensure_cols(df, [args.col_output, args.col_gold, args.mbpp_tests_col]):
            print("[ERROR] MBPP 评测缺少关键列（output/gold/test_list）。", file=sys.stderr)
            sys.exit(1)

        # 自动探测 setup 列
        setup_col = args.mbpp_setup_col
        if setup_col is None:
            if "test_setup_code" in df.columns:
                setup_col = "test_setup_code"
            elif "test_imports" in df.columns:
                setup_col = "test_imports"
            else:
                setup_col = None  # 没有也可以为 ""

        passed_flags, fail_msgs = [], []
        for i, row in df.iterrows():
            # 1) 期望函数名：优先 gold 里提取；若没有，再从测试里猜
            gold_code = str(row[args.col_gold]) if not pd.isna(row[args.col_gold]) else ""
            expected_name = extract_func_name_from_code(gold_code)

            test_list = parse_list_field(row.get(args.mbpp_tests_col, []))
            if args.mbpp_use_challenge and args.mbpp_challenge_col in df.columns:
                test_list += parse_list_field(row.get(args.mbpp_challenge_col, []))

            if not expected_name:
                guessed = extract_func_name_from_tests(test_list)
                if guessed:
                    expected_name = guessed

            # 2) 从模型回答里抽出代码，并重命名函数
            answer = row[args.col_output]
            cand_code = extract_code_block(answer)

            if expected_name:
                cand_code = rename_function(cand_code, expected_name)

            # 3) setup
            setup = row.get(setup_col, "") if setup_col else ""

            # 4) 执行
            ok, log = run_mbpp_case(cand_code, setup, test_list, timeout_s=args.mbpp_timeout)
            passed_flags.append(ok)
            fail_msgs.append("" if ok else log)

        df["mbpp_pass"] = passed_flags
        accuracy = float(pd.Series(passed_flags).mean()) if passed_flags else 0.0
        print(f"\nMBPP Pass@1: {accuracy:.2%}")

        if args.mbpp_log_fail:
            bad = df.loc[~df["mbpp_pass"], [args.col_output, args.col_gold]].copy()
            bad["fail_log"] = [m for m in fail_msgs if m] + [""] * (len(bad) - len([m for m in fail_msgs if m]))
            print("\n[失败样本（部分）]")
            print(bad.head(5))

        # 顺手把结果也存一下
        out_csv = Path(args.save_dir) / "mbpp_eval_results.csv"
        df.to_csv(out_csv, index=False)
        print(f"[Saved] {out_csv}")


#===============
    else:  # generic
        df["pred"] = df["clean_output"]
        df["_gold_norm"] = df[args.col_gold].astype(str)
        df["_pred_cmp"] = df["pred"].apply(lambda x: normalize_for_compare(x, args.task, args.choices))
        df["_gold_cmp"] = df["_gold_norm"].apply(lambda x: normalize_for_compare(x, args.task, args.choices))
        df["correct"] = (df["_pred_cmp"] == df["_gold_cmp"])

    # 模型准确率
    accuracy = df["correct"].mean()
    df.to_csv("./data/cal_res_gms.csv")
    print(f"\n模型准确率: {accuracy:.2%}")

    # 延迟列
    lat_cols = [c.strip() for c in args.lat_cols.split(",") if c.strip()]
    lat_cols = [c for c in lat_cols if c in df.columns]
    if not lat_cols:
        print("[WARN] 未找到任何延迟列，跳过绘图与分位点统计。", file=sys.stderr)
        sys.exit(0)

    # 输出目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 延迟分布画图
    for lat in lat_cols:
        plt.figure()
        df[lat].hist(bins=args.bins)
        plt.title(f"{lat} 分布")
        plt.xlabel("时间 (s)")
        plt.ylabel("样本数")
        out_path = save_dir / f"{lat}_hist.png"
        plt.savefig(out_path)
        plt.close()
        print(f"[Saved] {out_path}")

    # 分位点统计
    p_list = []
    for p in args.percentiles.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            val = float(p)
            if 0 <= val <= 100:
                p_list.append(val)
        except Exception:
            continue
    if not p_list:
        p_list = [50, 90, 95, 99]

    quant_idx = [x / 100.0 for x in p_list]
    latency_stats = {lat: df[lat].quantile(quant_idx) for lat in lat_cols}
    latency_df = pd.DataFrame(latency_stats)
    latency_df.index = [f"P{int(p)}" for p in p_list]

    print("\n延迟分位点 (秒):")
    print(latency_df)


if __name__ == "__main__":
    main()
