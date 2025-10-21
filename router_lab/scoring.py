# routerlab/scoring.py
import numpy as np

def choose_by_threshold(P, weak_idx=0, strong_idx=1, thr=0.5):
    """两模型阈值：Pweak>thr → weak；返回 (N,) 选中模型索引"""
    Pw = P[:, weak_idx]
    return np.where(Pw > thr, weak_idx, strong_idx)

def choose_by_utility(P, L, reward=1.0, cost_per_ms=0.002, router_overhead_ms=0.0):
    """
    通用多模型效用：U = R*P - C*(L + overhead)，选 argmax_c U_c
    P:(N,P) 概率估计；L:(N,P) 延迟(ms)
    """
    U = reward * P - cost_per_ms * (L + router_overhead_ms)
    return np.argmax(U, axis=1), U

def selection_entropy_bits(P):
    """按行softmax后求每样本熵并平均；若P已是概率分布，可直接用"""
    # 若行和不等于1，归一化一下
    row_sum = P.sum(axis=1, keepdims=True) + 1e-12
    Q = P / row_sum
    Q = np.clip(Q, 1e-12, 1.0)
    H = -(Q * (np.log(Q)/np.log(2))).sum(axis=1)
    return float(H.mean())

