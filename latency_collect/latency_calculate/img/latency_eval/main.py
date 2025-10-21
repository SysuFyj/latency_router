# latency_eval/main.py
import argparse
import os
import sys
import pandas as pd
from tqdm import tqdm
from .datasets import load_arc_easy, load_gsm8k, format_arc_prompt, format_gsm8k_prompt
from llm_clients.LocalOllamaClient import LocalOllama
from llm_clients.OpenAIClient import RemoteOpenAICompat
from .measure import measure_once

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "remote"], required=True)
    ap.add_argument("--task", choices=["arc_easy", "gsm8k"], default="arc_easy")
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

    args = ap.parse_args()

    if args.task == "arc_easy":
        items = load_arc_easy(args.num_samples, args.seed)
        format_fn = format_arc_prompt
    else:
        items = load_gsm8k(args.num_samples, args.seed)
        format_fn = format_gsm8k_prompt

    if args.mode == "local":
        client = LocalOllama(
            model=args.local_model,
            base_url=args.local_base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        stream = client.chat_stream
        model_kind = "local"
        model_name = args.local_model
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
        )
        stream = remote.chat_stream
        model_kind = "remote"
        model_name = args.remote_model

    # rows = []
    # for i, ex in enumerate(tqdm(items, desc=f"Measuring {model_kind}/{model_name}")):
    #     prompt = format_fn(ex)
    #     rec = measure_once(stream, prompt)
    #     rows.append(rec.as_row({
    #         "idx": i,
    #         "model_kind": model_kind,
    #         "model_name": model_name,
    #         "q_id": ex["id"],
    #         "q_len_chars": len(prompt),
    #         "gold": ex["answer"],
    #         "prompt": prompt,
    #     }))
    rows_ok, rows_err = [], []

    for i, ex in enumerate(tqdm(items, desc=f"Measuring {model_kind}/{model_name}")):
        prompt = format_fn(ex)
        try:
            rec = measure_once(stream, prompt)
            rows_ok.append(rec.as_row({
                "idx": i,
                "model_kind": model_kind,
                "model_name": model_name,
                "q_id": ex["id"],
                "q_len_chars": len(prompt),
                "gold": ex.get("answer"),
                "prompt": prompt,
                "status": "ok",
            }))
        except Exception as e:
            rows_err.append({
                "idx": i,
                "model_kind": model_kind,
                "model_name": model_name,
                "q_id": ex.get("id"),
                "error_type": type(e).__name__,
                "error_msg": str(e),
                "status": "error",
            })
            continue  # 跳过错误条目
    df_ok = pd.DataFrame(rows_ok)
    df_ok.to_csv(args.out, index=False, encoding="utf-8")
    print(f"✅ Saved OK results: {args.out} ({len(df_ok)})")
    if rows_err:
        err_path = args.out.replace(".csv", "_errors.csv")
        df_err = pd.DataFrame(rows_err)
        df_err.to_csv(err_path, index=False, encoding="utf-8")
        print(f"❌ Saved Error results: {err_path} ({len(df_err)})")
    # df = pd.DataFrame(rows)
    # df.to_csv(args.out, index=False, encoding="utf-8")
    # print(f"\nSaved: {args.out}")

if __name__ == "__main__":
    main()
