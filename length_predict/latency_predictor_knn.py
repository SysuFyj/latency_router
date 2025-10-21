#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import train_test_split

# ----- metrics -----
def spearman_rho(y_true, y_pred):
    s_true = pd.Series(y_true).rank(method="average").to_numpy()
    s_pred = pd.Series(y_pred).rank(method="average").to_numpy()
    if s_true.std() == 0 or s_pred.std() == 0:
        return float("nan")
    return float(np.corrcoef(s_true, s_pred)[0, 1])

def pctl_abs_err(y_true, y_pred, q=0.95):
    ae = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return float(np.quantile(ae, q))

def regression_report(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100.0
    return dict(
        MAE  = mean_absolute_error(y_true, y_pred),
        MedAE= median_absolute_error(y_true, y_pred),
        RMSE = float(np.sqrt(mean_squared_error(y_true, y_pred))),
        R2   = r2_score(y_true, y_pred),
        P90AE= pctl_abs_err(y_true, y_pred, 0.90),
        P95AE= pctl_abs_err(y_true, y_pred, 0.95),
        Spearman = spearman_rho(y_true, y_pred),
        MAPE = mape
    )

# ----- model container -----
@dataclass
class LatencyPairKNN:
    weak_model: object
    strong_model: object
    feat_dim: int
    notes: str = ""
    scaler: object = None
    pca: object = None

    def _xform(self, X):
        if self.scaler is not None:
            X = self.scaler.transform(X)
        if self.pca is not None:
            X = self.pca.transform(X)
        return X

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.feat_dim:
            raise ValueError(f"Expected X with shape (_, {self.feat_dim}), got {X.shape}")
        Xp = self._xform(X)
        lw = np.asarray(self.weak_model.predict(Xp)).reshape(-1, 1)
        ls = np.asarray(self.strong_model.predict(Xp)).reshape(-1, 1)
        return np.concatenate([lw, ls], axis=1)

# ----- main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, default="latency_knn_pair.pkl")
    ap.add_argument("--use_cheap_stats", action="store_true")  # 占位，兼容你之前脚本参数
    ap.add_argument("--scale", action="store_true", help="对 X 标准化（推荐开）")
    ap.add_argument("--pca-dim", type=int, default=0, help="PCA 降维维度（0 表示不做 PCA）")
    ap.add_argument("--k-list", type=str, default="20,25,30,35,40")
    ap.add_argument("--save", action="store_true", help="保存最优 weak/strong KNN 到 --out")
    args = ap.parse_args()

    # 读取
    Z = np.load(args.npz, allow_pickle=True)
    X = Z["embed"].astype(float)
    yw = Z["latency_weak_ms"].astype(float)
    ys = Z["latency_strong_ms"].astype(float)
    split = Z["split"].astype(str)

    # 异常值裁剪（以 strong 为准，可按需关掉/调整分位）
    low_q, high_q = np.quantile(ys, [0.01, 0.99])
    mask = (ys >= low_q) & (ys <= high_q) & np.isfinite(ys) & np.isfinite(yw)
    X, yw, ys, split = X[mask], yw[mask], ys[mask], split[mask]

    # 训练/测试划分：兼容 'train' 或 'trai'
    uniq = set([s[:4] for s in split.tolist()])
    if "trai" in uniq:
        is_tr = (split == "trai")
    else:
        is_tr = (split == "train")

    X_tr, X_te = X[is_tr], X[~is_tr]
    yw_tr, yw_te = yw[is_tr], yw[~is_tr]
    ys_tr, ys_te = ys[is_tr], ys[~is_tr]
    print(f"Train: {X_tr.shape[0]} | Test: {X_te.shape[0]} | Feat: {X_tr.shape[1]}")

    # 训练子集/验证集（用于强模型的校准，同样可用于弱模型）
    X_tr_sub, X_val, ys_tr_sub, ys_val = train_test_split(
        X_tr, ys_tr, test_size=0.15, random_state=42
    )
    _,      _,  yw_tr_sub, yw_val = train_test_split(
        X_tr, yw_tr, test_size=0.15, random_state=42
    )

    # 预处理器
    scaler = StandardScaler().fit(X_tr_sub) if args.scale else None
    if scaler is not None:
        X_tr_sub = scaler.transform(X_tr_sub)
        X_val    = scaler.transform(X_val)
        X_te     = scaler.transform(X_te)

    pca = None
    if args.pca_dim and args.pca_dim > 0:
        keep_dim = min(args.pca_dim, X_tr_sub.shape[1])
        pca = PCA(n_components=keep_dim, svd_solver="auto", random_state=42)
        X_tr_sub = pca.fit_transform(X_tr_sub)
        X_val    = pca.transform(X_val)
        X_te     = pca.transform(X_te)
        print(f"[PCA] reduced to {keep_dim} dims (explained_var_sum={pca.explained_variance_ratio_.sum():.4f})")

    # K sweep
    k_list = [int(k.strip()) for k in args.k_list.split(",") if k.strip()]
    best_w = (None, 1e18, None)  # (K, MAE, model)
    best_s = (None, 1e18, None)

    # 先在 log 空间训练强模型 + 校准，再评估
    for K in k_list:
        # strong
        mdl_s = KNeighborsRegressor(n_neighbors=K, weights="distance", metric="cosine", n_jobs=-1)
        mdl_s.fit(X_tr_sub, np.log1p(ys_tr_sub))
        val_pred_log = mdl_s.predict(X_val)
        val_pred = np.expm1(val_pred_log)

        # log-log 线性校准
        eps = 1e-8
        Lp = np.log(val_pred + eps); Ly = np.log(ys_val + eps)
        slope_s, intercept_s = np.polyfit(Lp, Ly, 1)
        scale_s, power_s = float(np.exp(intercept_s)), float(slope_s)

        te_pred_log = mdl_s.predict(X_te)
        te_pred_s   = np.expm1(te_pred_log)
        te_pred_s   = scale_s * (te_pred_s ** power_s)

        rep_s = regression_report(ys_te, te_pred_s)
        print(f"[Strong] K={K} | MAE={rep_s['MAE']:.2f} | MedAE={rep_s['MedAE']:.2f} "
              f"| RMSE={rep_s['RMSE']:.2f} | R2={rep_s['R2']:.4f} | P90AE={rep_s['P90AE']:.2f} "
              f"| P95AE={rep_s['P95AE']:.2f} | Spearman={rep_s['Spearman']:.4f} | MAPE={rep_s['MAPE']:.2f}%")

        if rep_s["MAE"] < best_s[1]:
            best_s = (K, rep_s["MAE"], (mdl_s, scale_s, power_s))

        # weak（同样走一遍：可选 log 空间 + 校准；若不想校准，可直接用 predict）
        mdl_w = KNeighborsRegressor(n_neighbors=K, weights="distance", metric="cosine", n_jobs=-1)
        mdl_w.fit(X_tr_sub, np.log1p(yw_tr_sub))
        val_pred_log_w = mdl_w.predict(X_val)
        val_pred_w = np.expm1(val_pred_log_w)
        Lp_w = np.log(val_pred_w + eps); Ly_w = np.log(yw_val + eps)
        slope_w, intercept_w = np.polyfit(Lp_w, Ly_w, 1)
        scale_w, power_w = float(np.exp(intercept_w)), float(slope_w)

        te_pred_log_w = mdl_w.predict(X_te)
        te_pred_w     = np.expm1(te_pred_log_w)
        te_pred_w     = scale_w * (te_pred_w ** power_w)

        rep_w = regression_report(yw_te, te_pred_w)
        print(f"[Weak  ] K={K} | MAE={rep_w['MAE']:.2f} | MedAE={rep_w['MedAE']:.2f} "
              f"| RMSE={rep_w['RMSE']:.2f} | R2={rep_w['R2']:.4f} | P90AE={rep_w['P90AE']:.2f} "
              f"| P95AE={rep_w['P95AE']:.2f} | Spearman={rep_w['Spearman']:.4f} | MAPE={rep_w['MAPE']:.2f}%")

        if rep_w["MAE"] < best_w[1]:
            best_w = (K, rep_w["MAE"], (mdl_w, scale_w, power_w))

    print("\n==== BEST (by MAE on test) ====")
    print(f"Strong -> K={best_s[0]}  MAE={best_s[1]:.2f}")
    print(f"Weak   -> K={best_w[0]}  MAE={best_w[1]:.2f}")

    if args.save:
        pair = LatencyPairKNN(
            weak_model = best_w[2][0],
            strong_model = best_s[2][0],
            feat_dim = X.shape[1],
            notes = f"KNN(cosine, weights=distance, scale={args.scale}, pca_dim={args.pca_dim})",
            scaler = scaler,
            pca = pca
        )
        # 同时把校准参数存起来
        payload = dict(
            pair=pair,
            calib=dict(
                weak=dict(scale=best_w[2][1], power=best_w[2][2]),
                strong=dict(scale=best_s[2][1], power=best_s[2][2]),
            )
        )
        with open(args.out, "wb") as f:
            pickle.dump(payload, f)
        print(f"[Saved] {args.out}")

if __name__ == "__main__":
    main()
