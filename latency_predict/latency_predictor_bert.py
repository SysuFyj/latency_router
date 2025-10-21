import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
import torch.optim as optim
import matplotlib.pyplot as plt

# ==== 1. 数据集 ====
class PromptDataset(Dataset):
    def __init__(self, npz_path, split="trai", model_name="bert-base-uncased"):
        Z = np.load(npz_path, allow_pickle=True)
        mask = Z["split"] == split
        self.prompts = Z["text"][mask]
        self.y = torch.tensor(
            np.stack([Z["latency_weak_ms"][mask], Z["latency_strong_ms"][mask]], axis=1),
            dtype=torch.float32
        )
        self.tokenizer = BertTokenizer.from_pretrained(model_name)

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = str(self.prompts[idx])
        encoding = self.tokenizer(prompt, padding="max_length", truncation=True,
                                  max_length=256, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        return item, self.y[idx]


# ==== 2. 模型 ====
class BertRegressor(nn.Module):
    def __init__(self, model_name="bert-base-uncased", hidden_dim=128, freeze_layers=10):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        # 冻结前若干层
        for name, param in self.bert.named_parameters():
            if any(f"encoder.layer.{i}." in name for i in range(freeze_layers)):
                param.requires_grad = False
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        pooled_output = outputs.pooler_output
        preds = self.regressor(pooled_output)
        return preds


# ==== 2.5 指标函数：MAE 与 R²（分别对 weak/strong）====
@torch.no_grad()
def compute_metrics(y_true_tensor, y_pred_tensor):
    """
    y_true_tensor, y_pred_tensor: (N, 2) [weak, strong]
    返回:
      mae: float  (对两个通道取平均)
      mae_w, mae_s: float
      r2_w, r2_s: float
    """
    y_true = y_true_tensor.cpu().numpy()
    y_pred = y_pred_tensor.cpu().numpy()

    # MAE
    abs_err = np.abs(y_true - y_pred)
    mae_w = abs_err[:, 0].mean()
    mae_s = abs_err[:, 1].mean()
    mae = abs_err.mean()

    # R²（按通道）
    def r2(one_true, one_pred):
        ss_res = np.sum((one_true - one_pred) ** 2)
        ss_tot = np.sum((one_true - one_true.mean()) ** 2)
        # 处理全常数的退化情形
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    r2_w = r2(y_true[:, 0], y_pred[:, 0])
    r2_s = r2(y_true[:, 1], y_pred[:, 1])

    return {
        "mae": float(mae),
        "mae_w": float(mae_w),
        "mae_s": float(mae_s),
        "r2_w": float(r2_w),
        "r2_s": float(r2_s),
    }


# ==== 3. 训练 ====
def train_model(npz_path, model_name="bert-base-uncased",
                epochs=100, batch_size=8, lr=2e-5, device="cuda"):
    train_ds = PromptDataset(npz_path, split="trai", model_name=model_name)
    val_ds   = PromptDataset(npz_path, split="vali", model_name=model_name)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    model = BertRegressor(model_name=model_name).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * len(train_loader) * epochs),
        num_training_steps=len(train_loader) * epochs
    )

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    patience, patience_counter = 5, 0

    for epoch in range(epochs):
        # ---- train ----
        model.train()
        total_loss = 0
        for batch, y in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(**batch)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * y.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        # ---- val ----
        model.eval()
        val_loss = 0
        # 为了计算 MAE/R²，收集全部预测与标签
        val_preds, val_trues = [], []
        with torch.no_grad():
            for batch, y in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                y = y.to(device)
                pred = model(**batch)
                loss = criterion(pred, y)
                val_loss += loss.item() * y.size(0)

                val_preds.append(pred)
                val_trues.append(y)

        val_loss /= len(val_loader.dataset)
        train_losses.append(avg_loss)
        val_losses.append(val_loss)

        # 计算 MAE/R²（基于完整验证集）
        val_preds = torch.cat(val_preds, dim=0)
        val_trues = torch.cat(val_trues, dim=0)
        val_metrics = compute_metrics(val_trues, val_preds)

        # ---- 日志（单行输出，包含 MSE/MAE/R²）----
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"train_mse={avg_loss:.4f} | "
            f"val_mse={val_loss:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} "
            f"(w={val_metrics['mae_w']:.4f}, s={val_metrics['mae_s']:.4f}) | "
            f"val_r2_w={val_metrics['r2_w']:.4f} | "
            f"val_r2_s={val_metrics['r2_s']:.4f}"
        )

        # Early stopping（仍以 val MSE 为准）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "bert_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    # ---- loss 曲线 ----
    plt.plot(train_losses, label="Train Loss (MSE)", alpha=0.7)
    plt.plot(val_losses, label="Val Loss (MSE)", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bert_loss_curve_stable.png")
    plt.show()

    return model


if __name__ == "__main__":
    model = train_model("./data/gsm.npz", epochs=500, batch_size=8)
