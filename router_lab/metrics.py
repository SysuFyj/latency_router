# metrics.py
import numpy as np
from typing import Dict, List

def accuracy_from_choice(choice_idx: np.ndarray, Y: np.ndarray) -> float:
    return float(Y[np.arange(len(Y)), choice_idx].mean())

def latency_stats(lat: np.ndarray) -> Dict[str, float]:
    def q(p): return float(np.percentile(lat, p))
    return {"mean": float(lat.mean()), "p50": q(50), "p90": q(90), "p95": q(95), "p99": q(99)}

def utility_scores(Pmat, Lmat, reward_correct, cost_per_ms, overhead_ms):
    return reward_correct * Pmat - cost_per_ms * (Lmat + overhead_ms)

def route_by_rule(
    Pmat: np.ndarray,
    Lmat: np.ndarray,
    rule: str,
    reward_correct: float = 1.0,
    cost_per_ms: float = 0.0,
    overhead_ms: float = 0.0,
    threshold: float = 0.7,   
):
    """
    路由规则：
      - 'argmax_prob'：按列最大概率
      - 'utility'：按效用 R*P - C*(L + overhead)
      - 'threshold'：若弱模型平均成功概率 > threshold 则选弱(索引0)，否则选强(索引1)
    返回：
      choice_idx: (N,) 选择的列索引（0=weak, 1=strong）
      score: (N,2) 本次用于决策的打分矩阵（便于调试/可视化）
    """
    if rule == "argmax_prob":
        score = Pmat
        choice_idx = np.argmax(score, axis=1)

    elif rule == "utility":
        score = utility_scores(Pmat, Lmat, reward_correct, cost_per_ms, overhead_ms)
        choice_idx = np.argmax(score, axis=1)

    elif rule == "threshold":
        if threshold is None:
            raise ValueError("When rule='threshold', you must provide a `threshold` value.")
        weak_prob = Pmat[:, 0]
        print(weak_prob)
        choice_idx = np.where(weak_prob > threshold, 0, 1)
        score = np.column_stack([weak_prob, 1.0 - weak_prob])

    else:
        raise ValueError("Unknown rule")

    return choice_idx, score
