# latency_eval/measure.py
import time
from .utils import LatencyRecord
import requests



def measure_once(stream_fn, prompt: str, max_retries: int = 3, backoff_base: float = 1.0):
    tries = 0
    rec = LatencyRecord()
    rec.t0 = time.time()
    while tries <= max_retries:
        try:
            rec.t0 = time.time()
            for piece in stream_fn(prompt):
                if piece and rec.t_first is None:
                    rec.t_first = time.time()
                rec.output += piece
            rec.t_end = time.time()
            break
        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None and e.response.status_code == 429:
                rec.t_end = time.time()
                rec.output = f"\n[ERROR] {type(e).__name__}: {e}"
                # 等待指数退避
                wait = backoff_base * (2 ** tries)
                print(f"429 received. Retrying in {wait:.1f}s (try {tries+1}/{max_retries})")
                time.sleep(wait)
                tries += 1
                continue
            else:
                rec.t_end = time.time()
                rec.output += f"\n[ERROR] {type(e).__name__}: {e}"
                return rec
    return rec