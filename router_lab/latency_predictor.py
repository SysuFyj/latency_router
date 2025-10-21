# latency_predictor.py
import pickle
import numpy as np
from typing import Any

def load_latency_predictor(pkl_path: str) -> Any:
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    return obj

def _maybe_check_feat_dim(predictor: Any, X: np.ndarray) -> None:
    """如果保存了feat_dim，就在这里校验一下线上X的列数是否一致。"""
    try:
        feat_dim = None
        if isinstance(predictor, dict) and "feat_dim" in predictor:
            feat_dim = predictor["feat_dim"]
        elif hasattr(predictor, "feat_dim"):
            feat_dim = getattr(predictor, "feat_dim")
        if feat_dim is not None and X.shape[1] != feat_dim:
            raise ValueError(f"Feature dim mismatch: X has {X.shape[1]} cols, but predictor expects {feat_dim}. "
                             f"(训练时若使用了 --use-cheap-stats，请线上也拼接同样6维特征)")
    except Exception:
        pass

def predict_latencies_ms(predictor: Any, X: np.ndarray) -> np.ndarray:
    """
    统一得到 (N,2) 的延迟预测（毫秒），列顺序：[:,0]=weak, [:,1]=strong
    - 如果 predictor 有 .predict(X)->(N,2) 就直接用
    - 如果是 dict/list/tuple 且含 weak/strong 两个子模型，则分别预测再拼
    """
    X = np.asarray(X)
    _maybe_check_feat_dim(predictor, X)

    # 1) 直接支持具备 .predict(X)->(N,2) 的对象
    if hasattr(predictor, "predict"):
        y = predictor.predict(X)
        y = np.asarray(y)
        if y.ndim == 1:
            raise ValueError("Predictor.predict returned 1D; need 2 columns (weak,strong) or two sub-models.")
        if y.shape[1] != 2:
            raise ValueError(f"Predictor.predict returned shape {y.shape}; expected (N,2).")
        L = y

    # 2) 支持包含 weak/strong 的 dict（即使还有其它键）
    elif isinstance(predictor, dict) and ("weak" in predictor and "strong" in predictor):
        weak_m = predictor["weak"]
        strong_m = predictor["strong"]
        l_w = np.asarray(weak_m.predict(X)).reshape(-1, 1)
        l_s = np.asarray(strong_m.predict(X)).reshape(-1, 1)
        L = np.concatenate([l_w, l_s], axis=1)

    # 3) 支持长度为2的 list/tuple
    elif isinstance(predictor, (list, tuple)) and len(predictor) == 2:
        weak_m, strong_m = predictor
        l_w = np.asarray(weak_m.predict(X)).reshape(-1, 1)
        l_s = np.asarray(strong_m.predict(X)).reshape(-1, 1)
        L = np.concatenate([l_w, l_s], axis=1)

    else:
        raise ValueError(
            "Unsupported latency predictor object. Provide a sklearn Pipeline with predict(X)->(N,2), "
            "or a dict/list/tuple containing two sub-models under keys ('weak','strong')."
        )

    # 清理：确保非负、float32
    L = np.maximum(L, 0.0).astype(np.float32)
    return L
