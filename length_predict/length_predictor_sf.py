#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

# ==== 1. 数据集 ====
class PromptDataset(Dataset):
    def __init__(self, npz_path, split="trai"):
        Z = np.load(npz_path, allow_pickle=True)
        mask = Z["split"] == split

        # 输入：prompt 文本
        self.prompts = Z["text"][mask]

        # 目标：weak/strong 输出的词数（words）
        if "weak_output" not in Z or "strong_output" not in Z:
            raise KeyError("npz 缺少 weak_output / strong_output 字段。")

        weak_out = Z["weak_output"][mask].astype(object)
        strong_out = Z["strong_output"][mask].astype(object)

        def count_words(s):
            s = "" if s is None else str(s)
            return len(s.split())

        weak_len = np.array([count_words(x) for x in weak_out], dtype=np.float32)
        strong_len = np.array([count_words(x) for x in strong_out], dtype=np.float32)

        # y: [weak_words, strong_words]
        self.y = torch.tensor(np.stack([weak_len, strong_len], axis=1), dtype=torch.float32)

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx], self.y[idx]


# ==== 2. 模型 ====
class STRegressor(nn.Module):
    def __init__(self, model_name="all-MiniLM-L6-v2", hidden_dim=128, device="cuda:0"):
        super().__init__()
        self.device = device

        # 句向量编码器（SentenceTransformer）
        self.encoder = SentenceTransformer(model_name, device=device)

        # 冻结编码器参数（仅训回归头；如需微调可提高 encoder 的学习率）
        for param in self.encoder.parameters():
            param.requires_grad = False

        embedding_dim = self.encoder.get_sentence_embedding_dimension()

        # 回归层：输出 [weak_words, strong_words]
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, texts):
        # texts: List[str]
        features = self.encoder.tokenize(texts)
        features = {k: v.to(self.device) for k, v in features.items()}
        embeddings = self.encoder.forward(features)['sentence_embedding']  # (B, D)
        preds = self.regressor(embeddings)                                 # (B, 2)
        return torch.relu(preds)  # 词数非负；若不需要可移除


# ==== 3. 训练 ====
def train_model(npz_path, model_name="all-MiniLM-L6-v2",
                epochs=100, batch_size=16, device="cuda:0"):

    train_ds = PromptDataset(npz_path, split="trai")
    val_ds   = PromptDataset(npz_path, split="vali")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    model = STRegressor(model_name=model_name, device=device).to(device)

    # 用 SmoothL1 对重尾/异常更鲁棒；如需原脚本风格可改回 nn.MSELoss()
    criterion = nn.SmoothL1Loss(beta=1.0)

    # 仅训练回归层；如果你想轻微微调 encoder，把 lr_encoder 提高到 5e-6~1e-5
    optimizer = optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-5},   # 极低学习率（几乎冻结）
        {"params": model.regressor.parameters(), "lr": 1e-4}  # 回归头学习率
    ])

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for texts, y in train_loader:
            y = y.to(device)
            pred = model(texts)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)

        avg_loss = total_loss / len(train_loader.dataset)

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for texts, y in val_loader:
                y = y.to(device)
                pred = model(texts)
                loss = criterion(pred, y)
                val_loss += loss.item() * y.size(0)
        val_loss /= len(val_loader.dataset)

        train_losses.append(avg_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}/{epochs}: train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}")

    # 绘制 loss 曲线（文件名改由参数传入，逻辑不变）
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (on word counts)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    # 注意：此处具体保存路径在 __main__ 里通过参数传入
    return model


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="输入数据 npz 路径")
    ap.add_argument("--out-model", required=True, help="模型权重输出路径 .pt")
    ap.add_argument("--out-plot", required=True, help="Loss 曲线输出路径 .png")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()

    device = args.device  # 保持原先逻辑：默认 "cuda:0"
    model = train_model(args.npz, epochs=args.epochs, batch_size=args.batch_size, device=device)

    # 保存模型（仅把路径改为参数，不改 save 逻辑）
    torch.save(model.state_dict(), args.out_model)

    # 保存曲线图（把保存路径改为参数，不改变绘图/显示逻辑）
    # 由于上面的绘图在函数里创建了 figure，这里直接保存一次
    plt.savefig(args.out_plot)
    plt.show()
