#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import requests, json, time
from utils import LatencyRecord
BASE_URL = "https://deepseek.nscc-gz.cn"
API_KEY = "sk-AttGfF9fq7TJ9z-KEXBL3Q"
MODEL = "starlight/DeepSeek-R1-671B"

def chat_stream(prompt: str):
    url = f"{BASE_URL}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 3000,
        "stream": True,
    }

    with requests.post(url, headers=headers, json=payload, stream=True) as r:
        r.raise_for_status()
        buffer = ""
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                chunk = line[len("data: "):].strip()
            else:
                chunk = line.strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                buffer += chunk
                try:
                    obj = json.loads(buffer)
                    buffer = ""
                except Exception:
                    continue
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                yield delta   # 逐块输出
def measure_once(stream_fn, prompt: str, max_retries: int = 3, backoff_base: float = 1.0):
    tries = 0
    rec = LatencyRecord()
    rec.t0 = time.time()
    # try:
    rec.t0 = time.time()
    for piece in stream_fn(prompt):
        if piece and rec.t_first is None:
            rec.t_first = time.time()
        rec.output += piece
    rec.t_end = time.time()
    # except requests.exceptions.HTTPError as e:
    #     if hasattr(e, 'response') and e.response is not None and e.response.status_code == 429:
    #         rec.t_end = time.time()
    #         rec.output = f"\n[ERROR] {type(e).__name__}: {e}"
    #         # 等待指数退避
    #         wait = backoff_base * (2 ** tries)
    #         print(f"429 received. Retrying in {wait:.1f}s (try {tries+1}/{max_retries})")
    #         time.sleep(wait)
    #         tries += 1
    #     else:
    #         rec.t_end = time.time()
    #         rec.output += f"\n[ERROR] {type(e).__name__}: {e}"
    #         return rec
    print("\n\n=== 延迟统计 ===")
    print(rec.output)
    print(f"TTFT (首 token 延迟): {rec.t_first - rec.t0:.3f} 秒")
    print(f"TGEN (生成耗时): {rec.t_end - rec.t_first:.3f} 秒")
    print(f"TE2E (端到端总耗时): {rec.t_end - rec.t0:.3f} 秒")
    return rec



# def measure_once(stream_fn, prompt: str, max_retries: int = 3, backoff_base: float = 1.0):
#     tries = 0
#     rec = LatencyRecord()
#     rec.t0 = time.time()
#     while tries <= max_retries:
#         try:
#             rec.t0 = time.time()
#             for piece in stream_fn(prompt):
#                 if piece and rec.t_first is None:
#                     rec.t_first = time.time()
#                 rec.output += piece
#                 print(piece, end="", flush=True)  # 实时打印
#             rec.t_end = time.time()
#             return rec
#         except requests.exceptions.HTTPError as e:
#             if hasattr(e, 'response') and e.response is not None and e.response.status_code == 429:
#                 rec.t_end = time.time()
#                 rec.output = f"\n[ERROR] {type(e).__name__}: {e}"
#                 # 等待指数退避
#                 wait = backoff_base * (2 ** tries)
#                 print(f"429 received. Retrying in {wait:.1f}s (try {tries+1}/{max_retries})")
#                 time.sleep(wait)
#                 tries += 1
#                 continue
#             else:
#                 rec.t_end = time.time()
#                 rec.output += f"\n[ERROR] {type(e).__name__}: {e}"
#                 return rec
#     return rec
if __name__ == "__main__":
    prompt = """Jared is trying to increase his typing speed. 
He starts with 47 WPM. After lessons it is 52 WPM. 
Then it increases by 5 WPM. What is the average of the three measurements?"""
    rec=measure_once(chat_stream,prompt)
