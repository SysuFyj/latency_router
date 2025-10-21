# routers/knn_router.py
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .base import BaseRouter

class KNNRouter(BaseRouter):
    """
    kNN：邻域样本在 (weak,strong) 上的正确率均值 -> 概率
    """
    def __init__(self, n_neighbors=10, metric="cosine", **kwargs):
        super().__init__(n_neighbors=n_neighbors, metric=metric, **kwargs)
        self.knn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
        self.X_train = None
        self.Y_train = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.X_train = X.astype(np.float32)
        self.Y_train = Y.astype(np.float32)  # (N,2)
        k = min(self.kwargs.get("n_neighbors", 10), len(self.X_train))
        self.knn.set_params(n_neighbors=k)
        self.knn.fit(self.X_train)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Router not fitted."
        k = self.knn.get_params()["n_neighbors"]
        _, idxs = self.knn.kneighbors(X, n_neighbors=k)
        return self.Y_train[idxs].mean(axis=1)  # (N,2)
