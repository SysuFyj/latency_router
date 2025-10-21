import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt   # 新增

# ==== 1. 数据加载 ====
class LatencyDataset(Dataset):
    def __init__(self, npz_path, split="trai"):
        Z = np.load(npz_path)
        mask = Z["split"] == split
        self.embeds = torch.tensor(Z["embed"][mask], dtype=torch.float32)
        self.y_weak = torch.tensor(Z["latency_weak_ms"][mask], dtype=torch.float32)
        self.y_strong = torch.tensor(Z["latency_strong_ms"][mask], dtype=torch.float32)

    def __len__(self):
        return len(self.embeds)

    def __getitem__(self, idx):
        return self.embeds[idx], torch.stack([self.y_weak[idx], self.y_strong[idx]])

# ==== 2. 模型定义 ====
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2)   # 输出两个值: 弱模型延迟 & 强模型延迟
        )

    def forward(self, x):
        return self.net(x)

# ==== 3. 训练 ====
def train_model(npz_path, epochs=10, batch_size=32, lr=1e-3):
    train_ds = LatencyDataset(npz_path, split="trai")
    val_ds   = LatencyDataset(npz_path, split="vali")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    model = MLPRegressor(input_dim=train_ds.embeds.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)

        avg_loss = total_loss / len(train_loader.dataset)

        # eval
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                pred = model(X)
                loss = criterion(pred, y)
                val_loss += loss.item() * X.size(0)
        val_loss /= len(val_loader.dataset)

        train_losses.append(avg_loss)
        val_losses.append(val_loss)

        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}: train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}")

    # ==== 绘制曲线 ====
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_curve.png", dpi=150)  # 保存到文件
    plt.show()

    return model

if __name__ == "__main__":
    model = train_model("./data/gsm.npz", epochs=1000, batch_size=32)
    torch.save(model.state_dict(), "latency_predictor.pt")
