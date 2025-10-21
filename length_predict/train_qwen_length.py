#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

# ======== 数据集：目标改为“词数（words）” ========
class LengthDataset(Dataset):
    def __init__(self, texts, embeds, weak_out, strong_out, tokenizer, max_len=512):
        self.texts = texts
        self.embeds = embeds
        self.tokenizer = tokenizer
        self.max_len = max_len

        def count_words(s):
            s = "" if s is None else str(s)
            return len(s.split())

        # 词数作为监督信号（float32）
        self.y_weak = np.array([count_words(x) for x in weak_out], dtype=np.float32)
        self.y_strong = np.array([count_words(x) for x in strong_out], dtype=np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        prompt = self.texts[idx]
        embed_features = self.embeds[idx]

        # 把 embedding 的前若干维拼进文本（与你原脚本一致）
        embed_str = " ".join([f"{v:.4f}" for v in embed_features[:20]])
        text = (
            "指令：预测两个模型的输出长度（单位：words）\n"
            f"输入：{prompt}\n"
            f"附加特征：{embed_str}\n"
            "输出："
        )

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

# ======== 模型：在 Qwen 最后一层隐藏上加双头回归 ========
from torch import nn

class QwenLengthModel(nn.Module):
    def __init__(self, base_model, hidden_size, pool="last"):
        """
        pool: 'last' 使用最后一个非 PAD token 的隐藏；'mean' 对有效 token 做均值池化（更稳）。
        """
        super().__init__()
        self.base = base_model
        self.pool = pool
        dtype = next(base_model.parameters()).dtype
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
        last_hidden_states = outputs.hidden_states[-1]  # (B, T, H)

        if self.pool == "mean":
            # 均值池化（只对有效 token）
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden_states)
            pooled = (last_hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            # 取序列最后一个非 PAD 位置
            seq_len = attention_mask.sum(dim=1) - 1  # (B,)
            idx = seq_len.clamp(min=0)
            pooled = last_hidden_states[torch.arange(input_ids.size(0)), idx, :]  # (B, H)

        pred_weak = self.reg_head_weak(pooled).squeeze(-1)
        pred_strong = self.reg_head_strong(pooled).squeeze(-1)

        loss = None
        if y_weak is not None and y_strong is not None:
            # 词数是非负且偏长尾，用 SmoothL1 更稳；如需改回 L1 可替换
            loss_fn = nn.SmoothL1Loss(beta=1.0)
            loss = loss_fn(pred_weak, y_weak) + loss_fn(pred_strong, y_strong)
        return {"loss": loss, "pred_weak": pred_weak, "pred_strong": pred_strong}

# ======== 主训练脚本 ========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, required=True, help="npz文件路径（需要 text/embed/weak_output/strong_output/split）")
    parser.add_argument("--out_dir", type=str, default="qwen_length_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--pool", type=str, default="last", choices=["last","mean"], help="隐藏层池化方式")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B-Instruct")
    args = parser.parse_args()

    print("🔍 加载数据...")
    data = np.load(args.npz, allow_pickle=True)
    texts = data["text"]
    embeds = data["embed"]
    weak_out = data["weak_output"]
    strong_out = data["strong_output"]
    split = data["split"].astype(str)

    train_mask = (split == "trai") | (split == "train")
    test_mask = ~train_mask

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    # Qwen 系一般是右侧填充更稳（按需）
    tokenizer.padding_side = "right"

    train_dataset = LengthDataset(
        texts[train_mask], embeds[train_mask], weak_out[train_mask], strong_out[train_mask],
        tokenizer, max_len=args.max_len
    )
    test_dataset = LengthDataset(
        texts[test_mask], embeds[test_mask], weak_out[test_mask], strong_out[test_mask],
        tokenizer, max_len=args.max_len
    )

    print("📦 加载模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    # LoRA 低秩微调
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    base_model = get_peft_model(base_model, lora_config)

    model = QwenLengthModel(base_model, base_model.config.hidden_size, pool=args.pool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    print("🚀 开始训练...")
    train_losses, val_losses = [], []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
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
        total_val_loss = 0.0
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

    print("✅ 训练完成，保存模型（PEFT/LoRA）")
    os.makedirs(args.out_dir, exist_ok=True)
    # 保存 LoRA 适配器 + tokenizer（下次加载时：from_pretrained + PeftModel.from_pretrained）
    model.base.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    # 输出 loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (word counts)")
    plt.title("Training Loss Curve (Words)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "qwen_length_loss_curve.png"))
    print(f"📊 Loss 曲线已保存到 {os.path.join(args.out_dir, 'qwen_length_loss_curve.png')}")
