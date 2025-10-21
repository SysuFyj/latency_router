# routers/nn_router.py
import numpy as np
from typing import Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .base import BaseRouter

# --------- 小工具 ---------
class _NPDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = X.astype(np.float32)
        self.Y = Y.astype(np.float32)  # (N,2) -> 0/1
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

@torch.no_grad()
def _predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 4096, device: str = "cuda") -> np.ndarray:
    model.eval()
    ds = _NPDataset(X, np.zeros((len(X), 2), dtype=np.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs = []
    for xb, _ in dl:
        xb = xb.to(device)
        logits = model(xb)            # (B,2)
        p = torch.sigmoid(logits)     # (B,2)
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)

def _train_one_model(model: nn.Module,
                     X_tr: np.ndarray, Y_tr: np.ndarray,
                     X_va: np.ndarray, Y_va: np.ndarray,
                     *,
                     epochs: int = 10,
                     batch_size: int = 512,
                     lr: float = 1e-3,
                     weight_decay: float = 0.0,
                     device: str = "cuda",
                     patience: int = 3) -> Tuple[nn.Module, float]:
    """
    训练并返回 在 valid 上按 argmax_prob 得到的 accuracy（不引入延迟）。
    """
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.BCEWithLogitsLoss()
    best_acc, best_state, bad = -1.0, None, 0

    tr_dl = DataLoader(_NPDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True,  num_workers=0, drop_last=False)
    va_dl = DataLoader(_NPDataset(X_va, Y_va), batch_size=4096,  shuffle=False, num_workers=0, drop_last=False)

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # valid：只看 argmax_prob 的正确率
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits)
                choice = torch.argmax(probs, dim=1)            # (B,)
                gt     = torch.argmax(yb, dim=1)               # 选取哪一列为“正确”
                correct += (choice == gt).sum().item()
                total   += yb.size(0)
        acc = correct / max(1, total)

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    # 恢复最佳
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best_acc)

# --------- 模型定义 ---------
class _LinearHead(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.fc = nn.Linear(d_in, 2)
    def forward(self, x):  # x:(B,d)
        return self.fc(x)

class _FFN(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        dim = d_in
        for i in range(depth):
            layers += [nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout)]
            dim = hidden
        layers += [nn.Linear(dim, 2)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

# --------- Router 封装 ---------
class LinearRouter(BaseRouter):
    """
    线性分类器：d -> 2（weak/strong 的成功概率）
    训练目标：两列独立的 BCEWithLogitsLoss；选参在 valid 上按 argmax_prob 的准确率。
    """
    def __init__(self, lr=1e-3, weight_decay=0.0, epochs=10, batch_size=512, patience=3, device=None, **kwargs):
        super().__init__(**kwargs)
        self.hparams = dict(lr=lr, weight_decay=weight_decay, epochs=epochs,
                            batch_size=batch_size, patience=patience)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        d = X.shape[1]
        m = _LinearHead(d)
        # 这里没有 valid，真正的选参在 train.py 外层做；fit 自己只在 train 上训练一个“成品”。
        # 为保持一致性，直接把全部数据当作训练；如果你想要内部 early-stop，需要额外传入 valid。
        # 为简洁起见，走一次小的“内部 valid”为 10% 切分：
        n = len(X)
        idx = np.arange(n)
        np.random.shuffle(idx)
        cut = max(1, int(0.1 * n))
        va_idx, tr_idx = idx[:cut], idx[cut:]
        m, _ = _train_one_model(m, X[tr_idx], Y[tr_idx], X[va_idx], Y[va_idx], device=self.device, **self.hparams)
        self.model = m
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Router not fitted."
        return _predict_proba(self.model, X, device=self.device)

class FFNRouter(BaseRouter):
    """
    多层前馈网络（MLP）作为路由器。
    """
    def __init__(self, hidden=256, depth=2, dropout=0.1,
                 lr=1e-3, weight_decay=0.0, epochs=15, batch_size=512, patience=5,
                 device=None, **kwargs):
        super().__init__(**kwargs)
        self.hparams = dict(hidden=hidden, depth=depth, dropout=dropout,
                            lr=lr, weight_decay=weight_decay, epochs=epochs,
                            batch_size=batch_size, patience=patience)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        d = X.shape[1]
        m = _FFN(d, hidden=self.hparams["hidden"],
                    depth=self.hparams["depth"], dropout=self.hparams["dropout"])
        # 同上，内部用 10% 做个小 valid 以便 early-stop
        n = len(X)
        idx = np.arange(n)
        np.random.shuffle(idx)
        cut = max(1, int(0.1 * n))
        va_idx, tr_idx = idx[:cut], idx[cut:]
        m, _ = _train_one_model(
            m, X[tr_idx], Y[tr_idx], X[va_idx], Y[va_idx],
            device=self.device,
            lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"],
            epochs=self.hparams["epochs"], batch_size=self.hparams["batch_size"],
            patience=self.hparams["patience"]
        )
        self.model = m
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Router not fitted."
        return _predict_proba(self.model, X, device=self.device)
