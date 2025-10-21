#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import train_test_split

# ======== 数据集定义 ========
class LatencyDataset(Dataset):
    def __init__(self, texts, embeds, y_weak, y_strong, tokenizer, max_len=512):
        self.texts = texts
        self.embeds = embeds
        self.y_weak = y_weak
        self.y_strong = y_strong
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        prompt = self.texts[idx]
        embed_features = self.embeds[idx]

        # 把 embedding 转成字符串附加到文本
        embed_str = " ".join([f"{v:.4f}" for v in embed_features[:20]])  # 限制长度
        text = f"指令：预测两个模型的推理延迟（单位ms）\n输入：{prompt}\n附加特征：{embed_str}\n输出："

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "y_weak": torch.tensor(self.y_weak[idx], dtype=torch.float32),
            "y_strong": torch.tensor(self.y_strong[idx], dtype=torch.float32),
        }

# ======== 自定义模型 ========
from torch import nn
class QwenLatencyModel(nn.Module):
    def __init__(self, base_model, hidden_size):
        super().__init__()
        self.base = base_model
        dtype = next(base_model.parameters()).dtype  # 获取模型 dtype
        self.reg_head_weak = nn.Linear(hidden_size, 1).to(dtype)
        self.reg_head_strong = nn.Linear(hidden_size, 1).to(dtype)

    def forward(self, input_ids, attention_mask, y_weak=None, y_strong=None):
        outputs = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False
        )
        seq_len = attention_mask.sum(dim=1) - 1           # (B,)
        idx = seq_len.clamp(min=0)                         # 安全
        last_hidden = outputs.hidden_states[-1][torch.arange(input_ids.size(0)), idx, :]

        pred_weak = self.reg_head_weak(last_hidden).squeeze(-1)
        pred_strong = self.reg_head_strong(last_hidden).squeeze(-1)

        loss = None
        if y_weak is not None and y_strong is not None:
            loss = nn.L1Loss()(pred_weak, y_weak) + nn.L1Loss()(pred_strong, y_strong)
        return {"loss": loss, "pred_weak": pred_weak, "pred_strong": pred_strong}

# ======== 主训练脚本 ========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, required=True, help="npz文件路径")
    parser.add_argument("--out_dir", type=str, default="qwen_latency_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=512)
    args = parser.parse_args()

    print("🔍 加载数据...")
    data = np.load(args.npz, allow_pickle=True)
    texts = data["text"]
    embeds = data["embed"]
    y_weak = data["latency_weak_ms"].astype(float)
    y_strong = data["latency_strong_ms"].astype(float)
    split = data["split"]

    train_mask = split == "trai"
    test_mask = ~train_mask

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct", trust_remote_code=True)

    train_dataset = LatencyDataset(
        texts[train_mask],
        embeds[train_mask],
        y_weak[train_mask],
        y_strong[train_mask],
        tokenizer,
        max_len=args.max_len
    )
    test_dataset = LatencyDataset(
        texts[test_mask],
        embeds[test_mask],
        y_weak[test_mask],
        y_strong[test_mask],
        tokenizer,
        max_len=args.max_len
    )

    print("📦 加载模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-0.5B-Instruct",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16)


    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    base_model = get_peft_model(base_model, lora_config)

    model = QwenLatencyModel(base_model, base_model.config.hidden_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    print("🚀 开始训练...")
    train_losses, val_losses = [], []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_weak_b = batch["y_weak"].to(device)
            y_strong_b = batch["y_strong"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, y_weak=y_weak_b, y_strong=y_strong_b)
            loss = out["loss"]
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        train_losses.append(avg_loss)

        # 验证
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                y_weak_b = batch["y_weak"].to(device)
                y_strong_b = batch["y_strong"].to(device)

                out = model(input_ids=input_ids, attention_mask=attention_mask, y_weak=y_weak_b, y_strong=y_strong_b)
                total_val_loss += out["loss"].item() * input_ids.size(0)
        avg_val_loss = total_val_loss / len(test_loader.dataset)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{args.epochs} → Train Loss: {avg_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    print("✅ 训练完成，保存模型")
    os.makedirs(args.out_dir, exist_ok=True)
    model.base.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    # 输出 loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.savefig(os.path.join(args.out_dir, "qwen_loss_curve.png"))
    print(f"📊 Loss 曲线已保存到 {os.path.join(args.out_dir, 'qwen_loss_curve.png')}")
