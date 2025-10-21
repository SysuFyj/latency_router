# latency_eval/main.py
import argparse, os, sys
import pandas as pd
from tqdm import tqdm
import csv, os, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from .datasets import (
    load_arc_easy, load_gsm8k, load_musr, load_mmlu, load_mbpp,
    format_arc_prompt, format_gsm8k_prompt, format_musr_prompt,
    format_mmlu_prompt, format_mbpp_prompt
)
from llm_clients.LocalOllamaClient import LocalOllama
from llm_clients.OpenAIClient import RemoteOpenAICompat
from .measure import measure_once


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "remote"], required=True)
    ap.add_argument("--task", choices=["arc_easy", "gsm8k", "mmlu", "mbpp", "musr"], default="arc_easy")
    ap.add_argument("--num-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", type=str, default="latency_results.csv")

    ap.add_argument("--local-model", type=str, default="llama3.2:3b")
    ap.add_argument("--local-base-url", type=str, default="http://127.0.0.1:11434")

    ap.add_argument("--remote-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--remote-base-url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com"))
    ap.add_argument("--remote-api-key", type=str, default=os.getenv("OPENAI_API_KEY", ""))

    # 并发与重试
    ap.add_argument("--concurrency", type=int, default=5, help="并发请求数（I/O 线程）")
    ap.add_argument("--max-retries", type=int, default=3, help="远程请求最大重试次数")

    args = ap.parse_args()

    # === 数据集 ===
    if args.task == "arc_easy":
        items = load_arc_easy(args.num_samples, args.seed)
        format_fn = format_arc_prompt
    elif args.task == "gsm8k":
        items = load_gsm8k(args.num_samples, args.seed)
        format_fn = format_gsm8k_prompt
    elif args.task == "mmlu":
        items = load_mmlu(args.num_samples, args.seed)
        format_fn = format_mmlu_prompt
    elif args.task == "mbpp":
        items = load_mbpp(args.num_samples, args.seed)
        format_fn = format_mbpp_prompt
    elif args.task == "musr":
        items = load_musr(args.num_samples, args.seed)
        format_fn = format_musr_prompt

    # === 客户端 ===
    if args.mode == "local":
        client = LocalOllama(
            model=args.local_model,
            base_url=args.local_base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        stream = client.chat_stream
        model_kind = "local"; model_name = args.local_model
    else:
        if not args.remote_api_key:
            print("ERROR: remote mode requires --remote-api-key", file=sys.stderr)
            sys.exit(2)
        remote = RemoteOpenAICompat(
            model=args.remote_model,
            base_url=args.remote_base_url,
            api_key=args.remote_api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_retries=args.max_retries,
        )
        stream = remote.chat_stream
        model_kind = "remote"; model_name = args.remote_model

    # === 断点续跑：读取已存在 CSV 的 prompt，后续跳过 ===  # NEW
    out_path = Path(args.out)
    existing_prompts = set()
    existing_fieldnames = None
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8", newline="") as fr:
            dr = csv.DictReader(fr)
            existing_fieldnames = dr.fieldnames
            if existing_fieldnames and "prompt" in existing_fieldnames:
                for row in dr:
                    # 保护：有些旧行可能没有 prompt 字段
                    p = row.get("prompt")
                    if p is not None:
                        existing_prompts.add(p)

    # === 预先格式化 prompt，并筛掉已存在的 ===  # NEW
    planned = []
    skipped = 0
    for i, ex in enumerate(items):
        ptxt = format_fn(ex)
        if existing_prompts and ptxt in existing_prompts:
            skipped += 1
            continue
        planned.append((i, ex, ptxt))

    if skipped > 0 and existing_prompts:
        print(f"[resume] detected {len(existing_prompts)} recorded prompt(s); "
              f"skip {skipped} duplicated prompt(s).")

    # 若都被跳过，直接结束  # NEW
    if not planned:
        print(f"Nothing to do. All {len(items)} item(s) already exist in {args.out}.")
        return

    # === 并发测量 ===
    def run_one(i, ex, prompt_text):
        prompt = prompt_text
        rec = measure_once(stream, prompt)
        row = rec.as_row({
            "idx": i,
            "model_kind": model_kind,
            "model_name": model_name,
            "q_id": ex["id"],
            "q_len_chars": len(prompt),
            "gold": ex["answer"],
            "prompt": prompt,
            "concurrency": args.concurrency,
        })
        return i, row

    # 按 planned 列表提交任务（避免重复格式化）
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run_one, i, ex, ptxt) for (i, ex, ptxt) in planned]

        # 输出准备：若文件已存在并且我们要续写，则用 append 模式；否则写新文件并打表头  # NEW
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        f = None
        need_header = True
        open_mode = "w"
        fieldnames_from_file = None

        if out_path.exists():
            # 追加写，不重复写表头
            open_mode = "a"
            need_header = False
            # 如果旧文件有表头，沿用它（避免列顺序不一致）
            fieldnames_from_file = existing_fieldnames

        try:
            with tqdm(total=len(futures),
                      desc=f"Measuring {model_kind}/{model_name} (concurrency={args.concurrency})") as pbar:

                for fut in as_completed(futures):
                    try:
                        i, row = fut.result()
                    except Exception as e:
                        row = {
                            "idx": -1,
                            "model_kind": model_kind,
                            "model_name": model_name,
                            "q_id": "",
                            "q_len_chars": 0,
                            "gold": "",
                            "prompt": "",
                            "concurrency": args.concurrency,
                            "error": repr(e),
                            "t0": None, "t_first": None, "t_end": None,
                            "ttft": None, "tgen": None, "te2e": None,
                            "output": "",
                        }

                    # 初始化 writer（首行才做）
                    if writer is None:
                        if fieldnames_from_file:
                            fieldnames = fieldnames_from_file
                        else:
                            fieldnames = list(row.keys())
                        f = open(out_path, open_mode, encoding="utf-8", newline="")
                        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                        if need_header:
                            writer.writeheader()

                    writer.writerow(row)
                    f.flush()
                    os.fsync(f.fileno())
                    pbar.update(1)
        finally:
            if f is not None:
                f.close()

    print(f"\nSaved (streaming append={out_path.exists()}): {args.out}")


if __name__ == "__main__":
    main()
