# utils_metrics.py
import numpy as np

def softmax_rows(a: np.ndarray) -> np.ndarray:
    """对每一行做 softmax，返回与 a 同形状的概率矩阵。"""
    if a.ndim != 2:
        raise ValueError("softmax_rows expects a 2D array")
    z = a - a.max(axis=1, keepdims=True)
    e = np.exp(z)
    s = e.sum(axis=1, keepdims=True)
    return e / (s + 1e-12)

def selection_entropy(prob_2col: np.ndarray, base2: bool = True) -> float:
    """
    计算二分类选择分布的平均熵。
    prob_2col: shape = (N, 2)，每行 [P(weak), P(strong)]，应当行和≈1。
    """
    if prob_2col.ndim != 2 or prob_2col.shape[1] != 2:
        raise ValueError("selection_entropy expects an array of shape (N, 2)")
    p = np.clip(prob_2col, 1e-12, 1.0)  # 防止 log(0)
    log = np.log2 if base2 else np.log
    H = -(p * log(p)).sum(axis=1)
    return float(H.mean())

def accuracy_from_routing(choose_weak: np.ndarray,
                          weak_correct: np.ndarray,
                          strong_correct: np.ndarray) -> float:
    """
    依据路由选择计算整体准确率。
    choose_weak: bool 数组，True 表示该样本路由到弱模型；shape = (N,)
    weak_correct / strong_correct: 0/1 数组；shape = (N,)
    """
    if choose_weak.shape[0] != weak_correct.shape[0] or choose_weak.shape[0] != strong_correct.shape[0]:
        raise ValueError("Input lengths mismatch in accuracy_from_routing")
    weak_hit = (choose_weak) & (weak_correct == 1)
    strong_hit = (~choose_weak) & (strong_correct == 1)
    return float((weak_hit | strong_hit).mean())

def latency_stats(latencies: np.ndarray) -> dict:
    """
    计算延迟统计量：mean / p50 / p90 / p95 / p99
    latencies: 一维数组（单位自定，通常 ms）
    """
    latencies = np.asarray(latencies, dtype=float)
    if latencies.ndim != 1:
        raise ValueError("latency_stats expects a 1D array")
    def q(p): return float(np.percentile(latencies, p))
    return {
        "mean": float(latencies.mean()),
        "p50": q(50),
        "p90": q(90),
        "p95": q(95),
        "p99": q(99),
    }
