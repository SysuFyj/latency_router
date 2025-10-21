#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
多模型（XGBoost / RF / HistGBDT / GBDT / ExtraTrees）训练 weak/strong 延迟预测器，并输出 .pkl。
- 接口：.predict(X)->(N,2)，列顺序 (weak, strong)
- 评估：MAE/MedAE/RMSE/R2/P90AE/P95AE/Spearman + Acc@5%@10%@20% + MeanAcc
- 若模型支持，保存训练/验证曲线 PNG：loss_curve_weak.png / loss_curve_strong.png

用法：
  python train_latency_predictor_multi.py \
    --npz your_data.npz \
    --out latency_pair.pkl \
    --cv 5 \
    --pca-dim 0 \
    --use-cheap-stats \
    --models xgb,rf,hgb,gbdt,etr \
    --save-loss

依赖：
  pip install numpy pandas scikit-learn matplotlib
  # 可选：pip install xgboost
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import re
import os
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor

# 可选的 xgboost
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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

def acc_within_pct(y_true, y_pred, pct: float) -> float:
    """相对误差阈值准确率：|y-yhat|/max(y,1e-9) <= pct"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), 1e-9)
    ok = (np.abs(y_true - y_pred) / denom) <= pct
    return float(np.mean(ok))

def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rep = dict(
        MAE   = mean_absolute_error(y_true, y_pred),
        MedAE = median_absolute_error(y_true, y_pred),
        RMSE  = float(np.sqrt(mean_squared_error(y_true, y_pred))),
        R2    = r2_score(y_true, y_pred),
        P90AE = pctl_abs_err(y_true, y_pred, 0.90),
        P95AE = pctl_abs_err(y_true, y_pred, 0.95),
        Spearman = spearman_rho(y_true, y_pred),
    )
    # 新增准确率
    rep["Acc@5%"]  = acc_within_pct(y_true, y_pred, 0.05)
    rep["Acc@10%"] = acc_within_pct(y_true, y_pred, 0.10)
    rep["Acc@20%"] = acc_within_pct(y_true, y_pred, 0.20)
    rep["MeanAcc"] = (rep["Acc@5%"] + rep["Acc@10%"] + rep["Acc@20%"]) / 3.0
    return rep


# ---------- 工具：安全打印 y 统计 ----------
def check_y(name, y):
    y = np.asarray(y, dtype=float).ravel()
    print(f"[{name}] n={y.size}  nan={np.isnan(y).sum()}  inf={np.isinf(y).sum()}  "
          f"min={np.nanmin(y):.6g}  p50={np.nanpercentile(y,50):.6g}  "
          f"p99={np.nanpercentile(y,99):.6g}  max={np.nanmax(y):.6g}")
    if np.nanmax(y) > 1e300:
        print("[warn] y 最大值 > 1e300，建议先缩放或去除异常值。")


# ---------- 模型候选与参数网格 ----------
def build_candidates(model_names: List[str], random_state: int = 42):
    cands = []

    if "rf" in model_names:
        cands.append((
            "rf",
            RandomForestRegressor(random_state=random_state, n_jobs=-1, oob_score=False),
            {
                "n_estimators": [200, 400],
                "max_depth": [None, 12, 20],
                "min_samples_leaf": [1, 2, 4],
            }
        ))

    if "etr" in model_names:
        cands.append((
            "etr",
            ExtraTreesRegressor(random_state=random_state, n_jobs=-1),
            {
                "n_estimators": [300, 600],
                "max_depth": [None, 12, 20],
                "min_samples_leaf": [1, 2, 4],
            }
        ))

    if "gbdt" in model_names:
        cands.append((
            "gbdt",
            GradientBoostingRegressor(random_state=random_state),
            {
                "n_estimators": [200, 400],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
                "subsample": [0.7, 1.0],
            }
        ))

    if "hgb" in model_names:
        cands.append((
            "hgb",
            HistGradientBoostingRegressor(random_state=random_state, early_stopping=True, validation_fraction=0.1),
            {
                "max_depth": [None, 8, 12],
                "learning_rate": [0.05, 0.1],
                "max_bins": [255],
                "l2_regularization": [0.0, 1e-4, 1e-3],
            }
        ))

    if "xgb" in model_names and HAS_XGB:
        cands.append((
            "xgb",
            XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                random_state=random_state,
                nthread=-1,
                eval_metric="rmse",
            ),
            {
                "n_estimators": [400, 800],
                "max_depth": [6, 8],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.7, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "reg_lambda": [1.0, 3.0],
            }
        ))
    elif "xgb" in model_names and not HAS_XGB:
        print("[INFO] 未安装 xgboost，跳过 XGBRegressor。")

    return cands


# ---------- 逐候选模型做 GSCV，取 Holdout MAE 最优 ----------
def fit_and_select(
    tag: str,
    X_tr, y_tr, X_val, y_val,
    model_names: List[str],
    cv: int,
    save_loss: bool,
    out_dir: str,
):
    best_name, best_est, best_pred, best_rep = None, None, None, None
    candidates = build_candidates(model_names)
    inner = KFold(n_splits=cv, shuffle=True, random_state=42)

    for name, base_est, grid in candidates:
        print(f"\n--[{tag}] Trying model: {name} --")
        gscv = GridSearchCV(
            estimator=base_est,
            param_grid=grid,
            scoring="neg_mean_absolute_error",
            cv=inner,
            n_jobs=-1,
            refit=True,
            verbose=0,
            return_train_score=False,
        )
        # 对 X 做标准化/降维？这类树模型通常不需要；若要可在外面先做 PCA 再入模
        gscv.fit(X_tr, y_tr)
        y_pred = gscv.predict(X_val)
        rep = regression_report(y_val, y_pred)
        print(f"[{tag}] {name} Holdout MAE={rep['MAE']:.4f}  MeanAcc={rep['MeanAcc']:.4f}  R2={rep['R2']:.4f}")

        # 记录 best（按 MAE）
        if (best_rep is None) or (rep["MAE"] < best_rep["MAE"]):
            best_name, best_est, best_pred, best_rep = name, gscv.best_estimator_, y_pred, rep

    print(f"\n===> [{tag}] Picked model: {best_name}  (MAE={best_rep['MAE']:.4f}, MeanAcc={best_rep['MeanAcc']:.4f})")
    # 画 loss/score 曲线（如果支持）
    if save_loss:
        os.makedirs(out_dir, exist_ok=True)
        png = os.path.join(out_dir, f"loss_curve_{tag}.png")
        ok = plot_loss_curve_if_available(best_name, best_est, X_tr, y_tr, X_val, y_val, png)
        if ok:
            print(f"[{tag}] Saved loss curve: {png}")
        else:
            print(f"[{tag}] 该模型不支持逐轮损失曲线，已跳过绘图。")

    # 打印详细指标
    print(f"\n==== [{tag}] REPORT ====")
    for k in ["MAE","MedAE","RMSE","R2","P90AE","P95AE","Spearman","Acc@5%","Acc@10%","Acc@20%","MeanAcc"]:
        print(f"{k:>8}: {best_rep[k]:.4f}")

    return best_est, best_rep


def plot_loss_curve_if_available(name: str, est, X_tr, y_tr, X_val, y_val, out_png: str) -> bool:
    """尝试画训练/验证 RMSE 曲线；仅对部分模型可用：xgb, hgb"""
    try:
        if name == "xgb" and HAS_XGB:
            # 重新用最佳参数训练并记录 evals_result
            params = est.get_params()
            n_estimators = params.pop("n_estimators", 400)
            model = XGBRegressor(**params, n_estimators=n_estimators, eval_metric="rmse")
            evals_result = {}
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_tr, y_tr), (X_val, y_val)],
                eval_names=["train","valid"],
                verbose=False,
                callbacks=[],
            )
            evals_result = model.evals_result()
            train_rmse = evals_result["train"]["rmse"]
            valid_rmse = evals_result["valid"]["rmse"]

            plt.figure()
            plt.plot(range(1, len(train_rmse)+1), train_rmse, label="train")
            plt.plot(range(1, len(valid_rmse)+1), valid_rmse, label="valid")
            plt.xlabel("Iteration")
            plt.ylabel("RMSE")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_png, dpi=150)
            plt.close()
            return True

        if name == "hgb":
            # HistGradientBoostingRegressor: 使用训练后的 staged 评分
            # scikit-learn 暂无直接 staged_loss_；但有 train_score_（训练集 deviance）与 validation_score_（若 early_stopping=True）
            if hasattr(est, "train_score_"):
                train = np.array(est.train_score_, dtype=float)
                plt.figure()
                plt.plot(range(1, len(train)+1), train, label="train_score")
                if hasattr(est, "validation_score_") and est.validation_score_ is not None:
                    valid = np.array(est.validation_score_, dtype=float)
                    # 注意：validation_score_ 越大越好（R2）；为了“loss 曲线”的直观，我们画 1 - R2
                    plt.plot(range(1, len(valid)+1), 1.0 - valid, label="1 - valid_R2")
                plt.xlabel("Iteration")
                plt.ylabel("Loss/Score")
                plt.legend()
                plt.tight_layout()
                plt.savefig(out_png, dpi=150)
                plt.close()
                return True
        return False
    except Exception as e:
        print(f"[plot] 绘图失败：{e}")
        return False


# ---------- 可被 pickle 的二头预测器 ----------
@dataclass
class LatencyPair:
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
    ap.add_argument("--use-cheap-stats", action="store_true", help="在 embed 右侧拼 6 维文本统计特征")
    ap.add_argument("--models", type=str, default="xgb,rf,hgb,gbdt,etr",
                    help="候选模型逗号分隔（可选：xgb,rf,hgb,gbdt,etr）")
    ap.add_argument("--save-loss", action="store_true", help="若支持则保存训练/验证曲线 PNG")
    args = ap.parse_args()

    # 读取
    Z = np.load(args.npz, allow_pickle=True)
    prompts  = Z["text"]
    embed    = Z["embed"].astype(float)              # (N, D)
    y_weak   = Z["latency_weak_ms"].astype(float)
    y_strong = Z["latency_strong_ms"].astype(float)
    split    = Z["split"].astype(str)

    # 组装 X
    if args.use_cheap_stats:
        cheap = cheap_text_stats(prompts)           # (N, 6)
        X = np.hstack([embed, cheap])
        notes = "X = [embed, cheap_text_stats(6)]"
    else:
        X = embed
        notes = "X = embed only"

    # 可选 PCA（树模型不依赖，但你可用于压维/去噪）
    feat_input = X
    if args.pca_dim and args.pca_dim > 0:
        pca = PCA(n_components=args.pca_dim, random_state=42)
        feat_input = pca.fit_transform(X)
        notes += f" | PCA({args.pca_dim})"
        feat_dim = args.pca_dim
    else:
        pca = None
        feat_dim = X.shape[1]

    # 划分：使用 split 中的非 "train" 作为评估
    is_tr = (split == "train") | (split == "trai")
    if is_tr.sum() == len(is_tr):
        raise ValueError("split 全为 train，无法评估。请提供非 train 的样本（val/test）。")

    X_tr, X_te = feat_input[is_tr], feat_input[~is_tr]
    yw_tr, yw_te = y_weak[is_tr], y_weak[~is_tr]
    ys_tr, ys_te = y_strong[is_tr], y_strong[~is_tr]

    print(f"Train: {X_tr.shape[0]} | Eval: {X_te.shape[0]} | Feature dim: {feat_dim}")
    check_y("weak_tr", yw_tr)
    check_y("strong_tr", ys_tr)

    model_names = [s.strip().lower() for s in args.models.split(",") if s.strip()]

    # 为 weak / strong 分别选择最优模型
    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    weak_model,  rep_w = fit_and_select("weak",   X_tr, yw_tr, X_te, yw_te, model_names, args.cv, args.save_loss, out_dir)
    strong_model,rep_s = fit_and_select("strong", X_tr, ys_tr, X_te, ys_te, model_names, args.cv, args.save_loss, out_dir)

    # 打包并保存
    pair = LatencyPair(weak_model=weak_model, strong_model=strong_model, feat_dim=feat_dim, notes=notes)
    with open(args.out, "wb") as f:
        pickle.dump(pair, f)
    print(f"\n[Saved] {args.out}  (LatencyPair with .predict(X)->(N,2))")

    # 汇总
    print("\n==== SUMMARY ====")
    print(f"Weak  MAE: {rep_w['MAE']:.4f} | MeanAcc: {rep_w['MeanAcc']:.4f} | R2: {rep_w['R2']:.4f}")
    print(f"Strong MAE: {rep_s['MAE']:.4f} | MeanAcc: {rep_s['MeanAcc']:.4f} | R2: {rep_s['R2']:.4f}")
    if args.save_loss:
        print("（若所选模型支持，已保存 loss/score 曲线 PNG 到输出目录。）")
    print("完成。")


if __name__ == "__main__":
    main()
