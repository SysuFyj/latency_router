import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
import torch.optim as optim
import matplotlib.pyplot as plt

# ==== 1. 数据集 ====
def _resolve_split_mask(Z, split):
    """兼容 'train'/'val' 以及 'trai'/'vali' 命名。"""
    s = Z["split"]
    uniq = set(np.unique(s))
    # 直接命中
    if split in uniq:
        return s == split
    # 兼容常见缩写
    mapping = {
        "train": ["trai", "train"],
        "val":   ["vali", "val", "valid", "validation"],
        "test":  ["test", "eval"]
    }
    for k, aliases in mapping.items():
        if split.startswith(k):
            for a in aliases:
                if a in uniq:
                    return s == a
    # 都没匹配上就原样试（避免崩）
    return s == split

class PromptDataset(Dataset):
    def __init__(self, npz_path, split="train", model_name="bert-base-uncased",
                 max_input_len=256, length_unit="tokens"):
        """
        length_unit: 'tokens'（默认，按BERT分词长度） / 'chars' / 'words'
        预测目标：y[:,0] = weak_output 长度；y[:,1] = strong_output 长度
        """
        Z = np.load(npz_path, allow_pickle=True)
        mask = _resolve_split_mask(Z, split)

        # 必要字段检查
        for key in ["text", "weak_output", "strong_output", "split"]:
            if key not in Z:
                raise KeyError(f"npz缺少字段: {key}")

        self.prompts = Z["text"][mask]
        weak_outs = Z["weak_output"][mask]
        strong_outs = Z["strong_output"][mask]

        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_input_len = max_input_len
        self.length_unit = length_unit

        # ======= 计算目标长度（一次性）=======
        def measure_len(s: str) -> int:
            s = "" if s is None else str(s)
            if self.length_unit == "tokens":
                # 与BERT保持一致（不加CLS/SEP，统计纯内容）
                ids = self.tokenizer(
                    s, add_special_tokens=False, return_tensors="pt"
                )["input_ids"]
                return int(ids.size(1))
            elif self.length_unit == "chars":
                return len(s)
            elif self.length_unit == "words":
                return len(s.split())
            else:
                raise ValueError(f"未知 length_unit: {self.length_unit}")

        weak_len = np.array([measure_len(x) for x in weak_outs], dtype=np.int32)
        strong_len = np.array([measure_len(x) for x in strong_outs], dtype=np.int32)

        # 注意：保持以前顺序一致 -> [:,0] weak, [:,1] strong
        self.y = torch.tensor(np.stack([weak_len, strong_len], axis=1), dtype=torch.float32)

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = str(self.prompts[idx])
        encoding = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_input_len,
            return_tensors="pt"
        )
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
            nn.Linear(hidden_dim, 2)  # 输出 [weak_len, strong_len]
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
    y_true_tensor, y_pred_tensor: (N, 2) [weak_len, strong_len]
    """
    y_true = y_true_tensor.cpu().numpy()
    y_pred = y_pred_tensor.cpu().numpy()

    abs_err = np.abs(y_true - y_pred)
    mae_w = abs_err[:, 0].mean()
    mae_s = abs_err[:, 1].mean()
    mae = abs_err.mean()

    def r2(one_true, one_pred):
        ss_res = np.sum((one_true - one_pred) ** 2)
        ss_tot = np.sum((one_true - one_true.mean()) ** 2)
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
                epochs=100, batch_size=8, lr=2e-5, device="cuda",
                split_train="train", split_val="val",
                max_input_len=256, length_unit="tokens"):
    train_ds = PromptDataset(npz_path, split=split_train, model_name=model_name,
                             max_input_len=max_input_len, length_unit=length_unit)
    val_ds   = PromptDataset(npz_path, split=split_val, model_name=model_name,
                             max_input_len=max_input_len, length_unit=length_unit)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    model = BertRegressor(model_name=model_name).to(device)
    criterion = nn.MSELoss()  # 如需更稳健，可改 nn.SmoothL1Loss(beta=1.0)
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

        val_preds = torch.cat(val_preds, dim=0)
        val_trues = torch.cat(val_trues, dim=0)
        val_metrics = compute_metrics(val_trues, val_preds)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"train_mse={avg_loss:.4f} | "
            f"val_mse={val_loss:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} "
            f"(w={val_metrics['mae_w']:.4f}, s={val_metrics['mae_s']:.4f}) | "
            f"val_r2_w={val_metrics['r2_w']:.4f} | "
            f"val_r2_s={val_metrics['r2_s']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "bert_len_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    # ---- loss 曲线 ----
    plt.figure()
    plt.plot(train_losses, label="Train MSE", alpha=0.7)
    plt.plot(val_losses, label="Val MSE", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("MSE (on length)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bert_len_loss_curve.png")
    plt.show()

    return model


if __name__ == "__main__":
    # 若你的 split 是 'trai'/'vali'，这里直接设：
    # model = train_model("./data/gsm.npz", epochs=500, batch_size=8,
    #                     split_train="trai", split_val="vali")
    model = train_model("./data/arceasy.npz", epochs=500, batch_size=8,
                        split_train="train", split_val="val",
                        length_unit="words")  # 可改为 'chars' / 'words'
