# routers/base.py
from abc import ABC, abstractmethod
import numpy as np

class BaseRouter(ABC):
    """
    统一接口：
      - fit(X, Y): X:(N,d), Y:(N,2) -> 列 0: weak_correct, 列 1: strong_correct
      - predict_proba(X) -> (N,2): 估计在 weak/strong 上的成功概率
    """
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fitted_ = False
        self.P_ = 2  # 固定两模型：weak, strong

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray):
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        pass
