# latency_eval/utils.py
import time
from typing import Dict
import pandas as pd
class LatencyRecord:
    def __init__(self):
        self.t0 = None
        self.t_first = None
        self.t_end = None
        self.output = ""

    def as_row(self, extra: Dict):
        ttft = None if self.t_first is None else (self.t_first - self.t0)
        tgen = None if (self.t_first is None or self.t_end is None) else (self.t_end - self.t_first)
        te2e = None if self.t_end is None else (self.t_end - self.t0)
        row = {
            "t0": self.t0,
            "t_first": self.t_first,
            "t_end": self.t_end,
            "ttft": ttft,
            "tgen": tgen,
            "te2e": te2e,
            "output": self.output,
        }
        row.update(extra)
        return row
def summarize_latency(df: pd.DataFrame, keys=("ttft", "tgen", "te2e")):
    """
    打印 latency 的 mean/p50/p95
    """
    def pct(vs, p):
        return float(pd.Series(vs).quantile(p/100.0))

    ok = df["ttft"].notna() & df["tgen"].notna() & df["te2e"].notna()
    sub = df[ok]
    if len(sub) == 0:
        print("No valid rows to summarize.")
        return

    print("Summary (seconds):")
    for k in keys:
        arr = sub[k].tolist()
        print(f"  {k}: mean={sum(arr)/len(arr):.3f}  p50={pct(arr,50):.3f}  p95={pct(arr,95):.3f}")
