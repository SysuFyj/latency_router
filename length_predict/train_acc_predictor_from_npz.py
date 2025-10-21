#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于 .npz 的准确率预测（weak 或 strong）：
  特征：
    - output_len：weak/strong 输出长度（按 --target 切换）
    - latency_ms：weak/strong 延迟（按 --target 切换）
    - prompt_len：text 的字符数
    - task dummies：来自 npz 的 task/dataset/source（任一存在即可）
    - embed（可选 --use-embed）：npz["embed"]；可 --pca-dim 降维

模型（--model）：
  - logreg_l2, logreg_l1, rf, gbdt

指标（交叉验证）：
  - ACC, ROC-AUC, LogLoss, Brier, AP（PR-AUC）

输出：
  - 训练好并可 predict_proba 的 .pkl（Pipeline）

依赖：
  pip install numpy pandas scikit-learn
"""

import argparse
import pickle
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss, average_precision_score,
    brier_score_loss
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline


# -------------- 参数 --------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help=".npz 路径")
    ap.add_argument("--target", choices=["weak", "strong"], default="strong",
                    help="预测哪侧的正确率（默认 strong）")
    ap.add_argument("--use-embed", action="store_true", help="是否使用 npz['embed'] 作为特征")
    ap.add_argument("--pca-dim", type=int, default=0, help="对 embed 做 PCA 降维到该维数（0 表示不做）")
    ap.add_argument("--model", choices=["logreg_l2", "logreg_l1", "rf", "gbdt"], default="logreg_l2")
    ap.add_argument("--cv", type=int, default=5, help="交叉验证折数")
    ap.add_argument("--balanced", action="store_true", help="对类别不平衡使用 class_weight='balanced'")
    ap.add_argument("--out", type=str, default="acc_predictor.pkl", help="导出模型 pkl 路径")
    return ap.parse_args()


# -------------- 数据加载与特征构造 --------------
def safe_len_array(obj_arr) -> np.ndarray:
    arr = np.asarray(obj_arr, dtype=object)
    out = np.fromiter((len(str(x)) if x is not None else 0 for x in arr),
                      dtype=np.int32, count=len(arr))
    return out.astype(float)

def infer_task_series(Z: Dict[str, np.ndarray], n: int) -> pd.Series:
    # 优先级：task > dataset > source；任一存在则使用；否则 unknown
    for key in ["task", "dataset", "source"]:
        if key in Z:
            vals = Z[key]
            if len(vals) == n:
                return pd.Series(vals).astype(str)
    return pd.Series(["unknown"] * n, dtype=str)

def load_and_build_features(npz_path: str, target_side: str, use_embed: bool, pca_dim: int
                            ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict]:
    Z = np.load(npz_path, allow_pickle=True)

    # 基础字段检查
    needed = ["text", "weak_correct", "strong_correct", "latency_weak_ms", "latency_strong_ms"]
    for k in needed:
        if k not in Z:
            raise ValueError(f"npz 缺少字段：{k}")

    n = len(Z["text"])
    df = pd.DataFrame({
        "text": Z["text"],
        "weak_correct": Z["weak_correct"].astype(int),
        "strong_correct": Z["strong_correct"].astype(int),
        "latency_weak_ms": Z["latency_weak_ms"].astype(float),
        "latency_strong_ms": Z["latency_strong_ms"].astype(float),
    })

    # 输出长度：若缺列则置空
    weak_output = Z["weak_output"] if "weak_output" in Z else np.array([""] * n, dtype=object)
    strong_output = Z["strong_output"] if "strong_output" in Z else np.array([""] * n, dtype=object)
    df["prompt_len"] = safe_len_array(df["text"])
    df["weak_output_len"] = safe_len_array(weak_output)
    df["strong_output_len"] = safe_len_array(strong_output)

    # 目标侧选择
    if target_side == "weak":
        df["output_len"] = df["weak_output_len"]
        df["latency_ms"] = df["latency_weak_ms"]
        y = df["weak_correct"].to_numpy().astype(int)
    else:
        df["output_len"] = df["strong_output_len"]
        df["latency_ms"] = df["latency_strong_ms"]
        y = df["strong_correct"].to_numpy().astype(int)

    # 任务哑变量
    task_series = infer_task_series(Z, n)
    df["task"] = task_series
    task_dummies = pd.get_dummies(task_series, prefix="task", drop_first=False)

    # 数值主特征
    X_num = df[["output_len", "latency_ms", "prompt_len"]].to_numpy(dtype=float)

    # embed
    meta = {"embed_used": False, "pca_dim": 0, "task_levels": list(task_dummies.columns),
            "target_side": target_side, "model_input_cols": ["output_len","latency_ms","prompt_len"]}

    if use_embed:
        if "embed" not in Z:
            raise ValueError("指定了 --use-embed 但 npz 中没有 'embed' 字段")
        E = np.asarray(Z["embed"])
        if E.ndim != 2 or len(E) != n:
            raise ValueError(f"embed 形状不合法，期望 (N,D)，实际 {E.shape}")
        # 标准化 -> （可选）PCA
        scaler = StandardScaler(with_mean=True, with_std=True)
        E_std = scaler.fit_transform(E)
        if pca_dim and pca_dim > 0 and pca_dim < E_std.shape[1]:
            pca = PCA(n_components=pca_dim, random_state=42)
            E_final = pca.fit_transform(E_std)
            meta["pca_components_"] = pca.components_
            meta["pca_mean_"] = pca.mean_
            meta["pca_dim"] = int(pca_dim)
        else:
            E_final = E_std
            meta["pca_dim"] = int(E_std.shape[1])
        meta["embed_used"] = True
    else:
        E_final = None

    # 组装特征矩阵
    X = np.hstack([X_num, task_dummies.to_numpy(dtype=float)]) if task_dummies is not None else X_num
    if E_final is not None:
        X = np.hstack([X, E_final])

    # 记录列信息（便于复现）
    meta["num_dim"] = X_num.shape[1]
    meta["task_dummy_cols"] = list(task_dummies.columns)
    meta["X_dim"] = X.shape[1]

    # 清理非法值
    mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]
    df_clean = df.loc[mask].reset_index(drop=True)

    return df_clean, X, y, meta


# -------------- 模型工厂 --------------
def make_model(name: str, balanced: bool) -> Pipeline:
    cw = "balanced" if balanced and name.startswith("logreg") else None

    if name == "logreg_l2":
        clf = LogisticRegression(
            penalty="l2", solver="lbfgs", max_iter=2000,
            class_weight=cw, n_jobs=None
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif name == "logreg_l1":
        clf = LogisticRegression(
            penalty="l1", solver="saga", max_iter=3000,
            class_weight=cw, n_jobs=None
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif name == "rf":
        clf = RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, class_weight="balanced" if balanced else None,
            random_state=42
        )
        pipe = Pipeline([("clf", clf)])  # 树模型不强制标准化
    elif name == "gbdt":
        clf = GradientBoostingClassifier(
            random_state=42
        )
        pipe = Pipeline([("clf", clf)])
    else:
        raise ValueError(f"未知模型：{name}")

    return pipe


# -------------- 交叉验证 --------------
def cv_eval(pipe: Pipeline, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Tuple[float, float]]:
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    accs = []
    aucs = []
    lls  = []
    brs  = []
    aps  = []

    for tr, va in skf.split(X, y):
        pipe.fit(X[tr], y[tr])

        # 所有给定模型都支持 predict_proba；直接调用 Pipeline 的方法更稳妥
        p1 = pipe.predict_proba(X[va])[:, 1]
        yhat = (p1 >= 0.5).astype(int)

        accs.append(accuracy_score(y[va], yhat))
        try:
            aucs.append(roc_auc_score(y[va], p1))
        except ValueError:
            aucs.append(np.nan)
        try:
            lls.append(log_loss(y[va], np.c_[1 - p1, p1], labels=[0, 1]))
        except ValueError:
            lls.append(np.nan)
        try:
            aps.append(average_precision_score(y[va], p1))
        except ValueError:
            aps.append(np.nan)
        try:
            brs.append(brier_score_loss(y[va], p1))
        except ValueError:
            brs.append(np.nan)

    def ms(xs):
        return float(np.nanmean(xs)), float(np.nanstd(xs))

    return {
        "ACC": ms(accs),
        "ROC-AUC": ms(aucs),
        "LogLoss": ms(lls),
        "Brier": ms(brs),
        "AP": ms(aps),
    }


# -------------- 主流程 --------------
def main():
    args = parse_args()
    out_path = Path(args.out)

    # 加载与构造特征
    df, X, y, meta = load_and_build_features(
        args.npz, target_side=args.target,
        use_embed=args.use_embed, pca_dim=args.pca_dim
    )
    print(f"[INFO] Samples={len(df)}, X_dim={X.shape[1]}, target={args.target}")
    print(f"[INFO] Using embed={meta['embed_used']}, pca_dim={meta['pca_dim']}, tasks={len(meta['task_dummy_cols'])}")

    # 模型
    pipe = make_model(args.model, balanced=args.balanced)

    # 交叉验证
    scores = cv_eval(pipe, X, y, cv=args.cv)
    print("== CV Metrics ==")
    for k, (m, s) in scores.items():
        if k in ("LogLoss", "Brier"):
            print(f"{k:8s}: {m:.4f} ± {s:.4f} (越低越好)")
        else:
            print(f"{k:8s}: {m:.4f} ± {s:.4f}")

    # 全量拟合并导出
    pipe.fit(X, y)
    bundle = {
        "pipeline": pipe,
        "meta": meta,
        "feature_note": "X = [output_len, latency_ms, prompt_len, task_dummies, (embed/PCA)?]"
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[OK] Saved model to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
