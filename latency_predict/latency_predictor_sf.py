import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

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
        self.prompts = Z["text"][mask]
        self.y = torch.tensor(
            np.stack([Z["latency_weak_ms"][mask], Z["latency_strong_ms"][mask]], axis=1),
            dtype=torch.float32
        )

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

        # 冻结编码器参数（部分微调）
        for param in self.encoder.parameters():
            param.requires_grad = False

        embedding_dim = self.encoder.get_sentence_embedding_dimension()

        # 回归层
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, texts):
        features = self.encoder.tokenize(texts)
        features = {k: v.to(self.device) for k, v in features.items()}
        embeddings = self.encoder.forward(features)['sentence_embedding']
        preds = self.regressor(embeddings)
        return preds


# ==== 3. 训练 ====
def train_model(npz_path, model_name="all-MiniLM-L6-v2",
                epochs=100, batch_size=16, device="cuda:0"):

    train_ds = PromptDataset(npz_path, split="trai")
    val_ds = PromptDataset(npz_path, split="vali")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = STRegressor(model_name=model_name, device=device).to(device)
    criterion = nn.MSELoss()

    # 仅训练回归层参数（encoder基本冻结）
    optimizer = optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-6},  # 极低学习率
        {"params": model.regressor.parameters(), "lr": 1e-4}  # 较高学习率
    ])

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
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
        val_loss = 0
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

    # 绘制 loss 曲线
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.savefig("sf_loss_curve.png")
    plt.show()

    return model


if __name__ == "__main__":
    device = "cuda:0"  # 此时 CUDA_VISIBLE_DEVICES=3，因此实际是 GPU:3
    model = train_model("./data/gsm.npz", epochs=150, batch_size=8, device=device)
    torch.save(model.state_dict(), "sf_latency_regressor_partial.pt")
