#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 npz 训练 weak/strong 延迟预测器，并以 .pkl 输出一个对象：
  - 有 .predict(X)->(N,2) 接口（列顺序：weak, strong）
  - 兼容你的 latency_predictor.py

用法示例：
  python train_latency_predictor_npz_to_pkl.py \
    --npz your_data.npz \
    --out latency_pair.pkl \
    --cv 5 \
    --pca-dim 0 \
    --use-cheap-stats   # 如需把便宜文本统计特征拼进 X（可选）

依赖：
  pip install numpy pandas scikit-learn
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import re
from typing import Dict, Tuple
from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

def check_y(name, y):
    y = np.asarray(y, dtype=float).ravel()
    print(f"[{name}] n={y.size}  nan={np.isnan(y).sum()}  inf={np.isinf(y).sum()}  "
          f"min={np.nanmin(y):.6g}  p50={np.nanpercentile(y,50):.6g}  "
          f"p99={np.nanpercentile(y,99):.6g}  max={np.nanmax(y):.6g}")
    # 如果存在极端大值，expm1(·) 往返可能在检查时溢出
    if np.nanmax(y) > 1e300:
        print("[warn] y 最大值 > 1e300，建议先缩放或去除异常值。")

# ---------- 便宜文本统计（可选拼进 X 的 6 维） ----------
def cheap_text_stats(prompts: np.ndarray) -> np.ndarray:
    prompts = prompts.astype(str)
    n = prompts.shape[0]
    feats = np.zeros((n, 6), dtype=float)
    for i, s in enumerate(prompts):
        words = s.split()
        num_words   = len(words)
        num_chars   = len(s)
        num_punct   = len(re.findall(r"[.,!?;:]", s))
        num_qmark   = s.count("?")
        num_exclaim = s.count("!")
        avg_wlen    = (sum(len(w) for w in words)/num_words) if num_words > 0 else 0.0
        feats[i] = [num_words, num_chars, num_punct, num_qmark, num_exclaim, avg_wlen]
    return feats


# ---------- 指标 ----------
def pctl_abs_err(y_true, y_pred, q=0.95) -> float:
    ae = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return float(np.quantile(ae, q))

def spearman_rho(y_true, y_pred) -> float:
    s_true = pd.Series(y_true).rank(method="average").to_numpy()
    s_pred = pd.Series(y_pred).rank(method="average").to_numpy()
    if s_true.std() == 0 or s_pred.std() == 0:
        return float("nan")
    return float(np.corrcoef(s_true, s_pred)[0, 1])

def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return dict(
        MAE   = mean_absolute_error(y_true, y_pred),
        MedAE = median_absolute_error(y_true, y_pred),
        RMSE  = float(np.sqrt(mean_squared_error(y_true, y_pred))),
        R2    = r2_score(y_true, y_pred),
        P90AE = pctl_abs_err(y_true, y_pred, 0.90),
        P95AE = pctl_abs_err(y_true, y_pred, 0.95),
        Spearman = spearman_rho(y_true, y_pred),
    )


# ---------- 模型构建与调参 ----------
def build_ridge_pipeline(pca_dim: int = 0) -> Pipeline:
    steps = [("scaler", StandardScaler(with_mean=True, with_std=True))]
    if pca_dim and pca_dim > 0:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=42)))
    steps.append(("ridge", Ridge(max_iter=10000, random_state=42)))
    return Pipeline(steps)

def fit_with_search(X_tr, y_tr, use_log_target: bool, cv: int, pca_dim: int):
    base = build_ridge_pipeline(pca_dim=pca_dim)
    alphas = np.logspace(-3, 3, 25)
    inner = KFold(n_splits=cv, shuffle=True, random_state=42)

    if use_log_target:
        est = TransformedTargetRegressor(regressor=base, func=np.log1p, inverse_func=np.expm1)
        param_grid = {"regressor__ridge__alpha": alphas}
    else:
        est = base
        param_grid = {"ridge__alpha": alphas}

    gscv = GridSearchCV(
        estimator=est,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=inner,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=False,
    )
    gscv.fit(X_tr, y_tr)
    return gscv  # 可直接 .predict(X)


# ---------- 训练单个头（weak/strong）并基于 Holdout MAE 选 RAW or LOG1P ----------
def train_one_head(tag: str, X_tr, y_tr, X_te, y_te, cv: int, pca_dim: int):
    gs_raw = fit_with_search(X_tr, y_tr, use_log_target=False, cv=cv, pca_dim=pca_dim)
    ypr_raw = gs_raw.predict(X_te)
    rep_raw = regression_report(y_te, ypr_raw)

    gs_log = fit_with_search(X_tr, y_tr, use_log_target=True, cv=cv, pca_dim=pca_dim)
    ypr_log = gs_log.predict(X_te)
    rep_log = regression_report(y_te, ypr_log)

    use_log = rep_log["MAE"] < rep_raw["MAE"]
    best = gs_log if use_log else gs_raw
    ypr  = ypr_log if use_log else ypr_raw
    rep  = rep_log if use_log else rep_raw

    print(f"\n==== [{tag}] RESULTS ====")
    print(f"Picked: {'LOG1P' if use_log else 'RAW'} (by Holdout MAE)")
    for k in ["MAE","MedAE","RMSE","R2","P90AE","P95AE","Spearman"]:
        print(f"{k:>8}: {rep[k]:.4f}")

    return best, rep


# ---------- 训练脚本主体 ----------
@dataclass
class LatencyPair:
    """可被 pickle 的预测器对象，满足 .predict(X)->(N,2)。"""
    weak_model: object
    strong_model: object
    feat_dim: int
    notes: str = ""

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.feat_dim:
            raise ValueError(f"Expected X with shape (_, {self.feat_dim}), got {X.shape}")
        lw = np.asarray(self.weak_model.predict(X)).reshape(-1, 1)
        ls = np.asarray(self.strong_model.predict(X)).reshape(-1, 1)
        L = np.concatenate([lw, ls], axis=1)
        return np.maximum(L, 0.0)  # 毫秒非负

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, default="latency_pair.pkl")
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--pca-dim", type=int, default=0, help="对 X 做 PCA 降维（0=不做）")
    ap.add_argument("--use_cheap_stats", action="store_true", help="在 embed 右侧拼 6 维文本统计特征")
    args = ap.parse_args()

    # 读取
    Z = np.load(args.npz, allow_pickle=True)
    prompts  = Z["text"]
    embed    = Z["embed"].astype(float)              # (N, D)
    y_weak   = Z["latency_weak_ms"].astype(float)
    y_strong = Z["latency_strong_ms"].astype(float)
    split    = Z["split"].astype(str)


    if args.use_cheap_stats:
        cheap = cheap_text_stats(prompts)           # (N, 6)
        X = np.hstack([embed, cheap])
        notes = "X = [embed, cheap_text_stats(6)]"
    else:
        X = embed
        notes = "X = embed only"

    feat_dim = X.shape[1]

    # 划分
    is_tr = (split == "trai")
    if is_tr.sum() == len(is_tr):
        raise ValueError("split 全为 train，无法评估。请提供非 train 的样本（val/test）。")

    X_tr, X_te = X[is_tr], X[~is_tr]
    yw_tr, yw_te = y_weak[is_tr], y_weak[~is_tr]
    ys_tr, ys_te = y_strong[is_tr], y_strong[~is_tr]

    print(f"Train: {X_tr.shape[0]} | Eval: {X_te.shape[0]} | Feature dim: {feat_dim}")

    # 训练两个头
    check_y("weak_tr", yw_tr)
    check_y("strong_tr", ys_tr)
    weak_model,  rep_w = train_one_head("weak",   X_tr, yw_tr, X_te, yw_te, cv=args.cv, pca_dim=args.pca_dim)
    strong_model,rep_s = train_one_head("strong", X_tr, ys_tr, X_te, ys_te, cv=args.cv, pca_dim=args.pca_dim)

    # 打包并保存为 pkl（兼容你的加载器）
    # pair = LatencyPair(weak_model=weak_model, strong_model=strong_model, feat_dim=feat_dim, notes=notes)
    # with open(args.out, "wb") as f:
    #     pickle.dump(pair, f)
    pkg = {
    "weak": weak_model,
    "strong": strong_model,
    "feat_dim": feat_dim,
    "notes": notes,}
    with open(args.out, "wb") as f:
        pickle.dump(pkg, f)
    print(f"[Saved] {args.out} (dict with keys: weak, strong, feat_dim, notes)")
    print(f"\n[Saved] {args.out}")
    print("\n==== SUMMARY ====")
    print(f"Weak  MAE: {rep_w['MAE']:.4f} | P90AE: {rep_w['P90AE']:.4f} | Spearman: {rep_w['Spearman']:.4f}")
    print(f"Strong MAE: {rep_s['MAE']:.4f} | P90AE: {rep_s['P90AE']:.4f} | Spearman: {rep_s['Spearman']:.4f}")
    print("完成。")

if __name__ == "__main__":
    main()
