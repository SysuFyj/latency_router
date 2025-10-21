#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ridge 调参 + 多指标评估（含可选 log1p(target) 版本）
用法：
  python ridge_tuned_metrics.py --csv latency_data.csv --test-size 0.2 --cv 5 --save-pred
"""

import argparse
import re
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, median_absolute_error,
    explained_variance_score
)
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------- 特征工程：在你已有的长度特征基础上增加便宜统计特征 ----------
def add_text_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["q_len_tokens"] = df["prompt"].astype(str).apply(lambda x: len(x.split()))
    df["output_len"]   = df["output"].astype(str).apply(lambda x: len(str(x).split()))

    prompts = df["prompt"].astype(str)
    df["num_sentences"]  = prompts.apply(lambda s: s.count(".") + s.count("?") + s.count("!"))
    df["num_punct"]      = prompts.apply(lambda s: len(re.findall(r"[.,!?;:]", s)))
    df["num_qmark"]      = prompts.apply(lambda s: s.count("?"))
    df["num_exclaim"]    = prompts.apply(lambda s: s.count("!"))

    def avg_word_len(s: str) -> float:
        tokens = s.split()
        return float(np.mean([len(w) for w in tokens])) if tokens else 0.0

    df["avg_word_len"]   = prompts.apply(avg_word_len)
    df["num_digits"]     = prompts.apply(lambda s: sum(c.isdigit() for c in s))
    df["upper_ratio"]    = prompts.apply(lambda s: (sum(c.isupper() for c in s)) / (len(s) + 1e-9))
    df["ratio_output_input"] = (df["output_len"] / (df["q_len_tokens"] + 1e-9)).replace([np.inf, -np.inf], 0)

    # 简单交互项（让线性模型也能吃到一点非线性）
    df["len_token_x_avg_word"] = df["q_len_tokens"] * df["avg_word_len"]
    df["len_char_x_punct"]     = df["q_len_chars"] * df["num_punct"]

    # 缺失兜底
    for c in [
        "q_len_tokens", "output_len", "num_sentences", "num_punct", "num_qmark", "num_exclaim",
        "avg_word_len", "num_digits", "upper_ratio", "ratio_output_input",
        "len_token_x_avg_word", "len_char_x_punct", "q_len_chars"
    ]:
        if c not in df.columns:
            df[c] = 0.0
    return df


# ---------- 评估指标 ----------
def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    eps = 1e-9
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)

    # 处理除零：只在 y_true>eps 的样本上算 MAPE/SMAPE/RMSLE
    mask_pos = y_true > eps
    if mask_pos.sum() > 0:
        mape = float(np.mean(np.abs((y_true[mask_pos] - y_pred[mask_pos]) / (y_true[mask_pos] + eps))))
        smape = float(np.mean(2.0 * np.abs(y_true[mask_pos] - y_pred[mask_pos]) /
                              (np.abs(y_true[mask_pos]) + np.abs(y_pred[mask_pos]) + eps)))
        # RMSLE：需要非负
        y_true_pos = np.clip(y_true[mask_pos], 0, None)
        y_pred_pos = np.clip(y_pred[mask_pos], 0, None)
        rmsle = float(np.sqrt(np.mean((np.log1p(y_true_pos) - np.log1p(y_pred_pos)) ** 2)))
    else:
        mape = np.nan
        smape = np.nan
        rmsle = np.nan

    # 相关性
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.std() > 0 and y_pred.std() > 0 else np.nan
    # Spearman ρ：用秩相关，避免 SciPy 依赖
    s_true = pd.Series(y_true).rank().to_numpy()
    s_pred = pd.Series(y_pred).rank().to_numpy()
    spearman = float(np.corrcoef(s_true, s_pred)[0, 1]) if s_true.std() > 0 and s_pred.std() > 0 else np.nan

    evs = explained_variance_score(y_true, y_pred)

    return {
        "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MedAE": medae,
        "MAPE": mape, "SMAPE": smape, "RMSLE": rmsle,
        "Pearson_r": pearson_r, "Spearman_rho": spearman, "ExplainedVar": evs,
    }


def print_report(title: str, metrics: dict):
    print(f"\n=== {title} ===")
    for k in ["MAE", "RMSE", "R2", "MedAE", "MAPE", "SMAPE", "RMSLE", "Pearson_r", "Spearman_rho", "ExplainedVar", "MSE"]:
        v = metrics.get(k, None)
        if v is not None:
            print(f"{k:>12}: {v:.6f}" if isinstance(v, (int, float, np.floating)) else f"{k:>12}: {v}")


# ---------- 训练 + 调参（支持 raw / log1p 两种目标） ----------
def fit_ridge_with_search(X_train, y_train, preprocess, use_log_target: bool, cv_splits: int):
    base = Ridge(random_state=42, fit_intercept=True, max_iter=10000, solver="auto")
    pipe = Pipeline([
        ("prep", preprocess),
        ("model", base),
    ])

    alphas = np.logspace(-3, 3, 25)
    inner_cv = KFold(n_splits=cv_splits, shuffle=True, random_state=42)

    if use_log_target:
        # 包一层 TTR：target 做 log1p / 预测做 expm1
        search_estimator = TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
        # 注意参数名需要从 regressor（也就是上面的 pipe）往里写
        param_grid = {"regressor__model__alpha": alphas}
    else:
        search_estimator = pipe
        param_grid = {"model__alpha": alphas}

    gscv = GridSearchCV(
        estimator=search_estimator,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=inner_cv,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=False,
    )
    gscv.fit(X_train, y_train)
    return gscv

def pctl_abs_err(y_true, y_pred, q=0.95):
    ae = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return float(np.quantile(ae, q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="latency_data.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv", type=int, default=5, help="GridSearch 的折数")
    parser.add_argument("--save-pred", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    required = {"prompt", "output", "q_len_chars", "te2e", "model_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")

    # 特征
    df = add_text_stats(df)
    cat_cols = ["model_name"]
    num_cols = [
        "q_len_tokens", "q_len_chars", "output_len",
        "num_sentences", "num_punct", "num_qmark", "num_exclaim",
        "avg_word_len", "num_digits", "upper_ratio", "ratio_output_input",
        "len_token_x_avg_word", "len_char_x_punct",
    ]

    X = df[cat_cols + num_cols]
    y = df["te2e"].astype(float)

    # 预处理：类别 OHE（稀疏） + 数值 中位数填充 + 标准化（with_mean=False 兼容稀疏拼接）
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler(with_mean=False)),
            ]), num_cols),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    # 划分留出集
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size, random_state=42)

    # 1) 原始目标
    gs_raw = fit_ridge_with_search(X_tr, y_tr, preprocess, use_log_target=False, cv_splits=args.cv)
    best_alpha_raw = gs_raw.best_params_.get("model__alpha")
    best_cv_mae_raw = -gs_raw.best_score_
    print(f"\n[RAW] Best alpha: {best_alpha_raw:.6f} | CV MAE: {best_cv_mae_raw:.6f}")

    y_pred_raw = gs_raw.predict(X_te)
    rep_raw = regression_report(y_te, y_pred_raw)
    print_report("[RAW] Hold-out Metrics", rep_raw)
    print("P90 AE (RAW):",  pctl_abs_err(y_te,  y_pred_raw, 0.90))
    print("P95 AE (RAW):",  pctl_abs_err(y_te,  y_pred_raw, 0.95))
    if args.save_pred:
        pd.DataFrame({"y_true": y_te, "y_pred": y_pred_raw}).to_csv("pred_ridge_raw.csv", index=False)
        print("[Saved] pred_ridge_raw.csv")

    # 2) log1p 目标
    gs_log = fit_ridge_with_search(X_tr, y_tr, preprocess, use_log_target=True, cv_splits=args.cv)
    # 注意：TransformedTargetRegressor 的参数需要从 regressor 中取
    # 但这里我们只关心 report，因此简化输出
    best_cv_mae_log = -gs_log.best_score_
    print(f"\n[LOG1P] Best (alpha searched) | CV MAE: {best_cv_mae_log:.6f}")

    y_pred_log = gs_log.predict(X_te)
    rep_log = regression_report(y_te, y_pred_log)
    print_report("[LOG1P] Hold-out Metrics", rep_log)
    print("P90 AE (RAW):",  pctl_abs_err(y_te,  y_pred_log, 0.90))
    print("P95 AE (RAW):",  pctl_abs_err(y_te,  y_pred_log, 0.95))
    if args.save_pred:
        pd.DataFrame({"y_true": y_te, "y_pred": y_pred_log}).to_csv("pred_ridge_log1p.csv", index=False)
        print("[Saved] pred_ridge_log1p.csv")

    # 简要建议：报告哪条更优
    better = "LOG1P" if rep_log["MAE"] < rep_raw["MAE"] else "RAW"
    print(f"\n===> 建议采用: {better} 目标（以 Hold-out MAE 为准）")


if __name__ == "__main__":
    main()
