# routers/kmeans_router.py
import numpy as np
from sklearn.cluster import KMeans
from .base import BaseRouter

def _soft_assign_kmeans(X, centers, eps=1e-9):
    dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)  # (N,K)
    inv = 1.0 / (dists + eps)
    prob = inv / (inv.sum(axis=1, keepdims=True) + eps)
    return prob  # (N,K)

class KMeansRouter(BaseRouter):
    """
    KMeans 聚类 -> 簇内(weak,strong)平均正确率 -> 软分配混合
    """
    def __init__(self, n_clusters=8, random_state=42, **kwargs):
        super().__init__(n_clusters=n_clusters, random_state=random_state, **kwargs)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
        self.cluster_acc_ = None  # (K,2)

    def fit(self, X: np.ndarray, Y: np.ndarray):
        labels = self.kmeans.fit_predict(X)
        K = self.kmeans.n_clusters
        acc = np.zeros((K, 2), dtype=np.float32)
        for k in range(K):
            idx = (labels == k)
            acc[k] = Y[idx].mean(axis=0) if idx.any() else Y.mean(axis=0)
        self.cluster_acc_ = acc
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Router not fitted."
        prob_k = _soft_assign_kmeans(X, self.kmeans.cluster_centers_)
        return prob_k @ self.cluster_acc_
