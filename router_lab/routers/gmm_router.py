# routers/gmm_router.py
import numpy as np
from sklearn.mixture import GaussianMixture
from .base import BaseRouter

class GMMRouter(BaseRouter):
    """
    GMM 后验 p(z|x) × 各簇(weak,strong)平均正确率
    """
    def __init__(self, n_components=8, covariance_type="full", random_state=42, **kwargs):
        super().__init__(n_components=n_components, covariance_type=covariance_type, random_state=random_state, **kwargs)
        self.gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type, random_state=random_state)
        self.cluster_acc_ = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        labels = self.gmm.fit_predict(X)
        K = self.gmm.n_components
        acc = np.zeros((K, 2), dtype=np.float32)
        for k in range(K):
            idx = (labels == k)
            acc[k] = Y[idx].mean(axis=0) if idx.any() else Y.mean(axis=0)
        self.cluster_acc_ = acc
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Router not fitted."
        prob_k = self.gmm.predict_proba(X)
        return prob_k @ self.cluster_acc_
