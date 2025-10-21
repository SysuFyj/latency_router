#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ====== 数据集（以 words 作为长度单位）======
class PromptDataset(Dataset):
    def __init__(self, npz_path, split="val"):
        Z = np.load(npz_path, allow_pickle=True)
        s = Z["split"].astype(str)
        split = split.lower()
        # 兼容 trai/vali 与 train/val
        def _mask(name):
            if name in np.unique(s):
                return s == name
            mapping = {"train":["trai","train"], "val":["vali","val","valid","validation"], "test":["test","eval"]}
            for k, aliases in mapping.items():
                if name.startswith(k):
                    for a in aliases:
                        if a in np.unique(s):
                            return s == a
            return s == name
        mask = _mask(split)

        self.prompts = Z["text"][mask]

        if "weak_output" not in Z or "strong_output" not in Z:
            raise KeyError("npz 缺少 weak_output / strong_output 字段。")
        weak_out = Z["weak_output"][mask].astype(object)
        strong_out = Z["strong_output"][mask].astype(object)

        def count_words(x):
            x = "" if x is None else str(x)
            return len(x.split())

        weak_len = np.array([count_words(t) for t in weak_out], dtype=np.float32)
        strong_len = np.array([count_words(t) for t in strong_out], dtype=np.float32)
        self.y = torch.tensor(np.stack([weak_len, strong_len], axis=1), dtype=torch.float32)

    def __len__(self): return len(self.prompts)
    def __getitem__(self, idx): return self.prompts[idx], self.y[idx]


# ====== 两种可选模型 ======
# 1) BERT 版
class BertRegressor(nn.Module):
    def __init__(self, model_name="bert-base-uncased", hidden_dim=128, freeze_layers=10):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size  # 通常 768
        for name, p in self.bert.named_parameters():
            if any(f"encoder.layer.{i}." in name for i in range(freeze_layers)):
                p.requires_grad = False
        self.regressor = nn.Sequential(
            nn.Linear(hidden, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        return self.regressor(out.pooler_output)

# 2) SentenceTransformer 版（与你训练 sf_words_regressor.pt 一致）
class STRegressor(nn.Module):
    def __init__(self, model_name="all-MiniLM-L6-v2", hidden_dim=128, device="cpu"):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.device = device
        self.encoder = SentenceTransformer(model_name, device=device)
        for p in self.encoder.parameters():
            p.requires_grad = False
        emb_dim = self.encoder.get_sentence_embedding_dimension()  # MiniLM-L6-v2 = 384
        self.regressor = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, texts):
        feats = self.encoder.tokenize(texts)
        feats = {k: v.to(self.device) for k, v in feats.items()}
        emb = self.encoder.forward(feats)['sentence_embedding']
        out = self.regressor(emb)
        return torch.relu(out)  # 词数非负（与训练脚本一致）


# ====== 公共评估逻辑 ======
@torch.no_grad()
def evaluate_model(model, loader, device, arch="bert", model_name="bert-base-uncased"):
    model.eval()
    preds, trues = [], []
    if arch == "bert":
        from transformers import BertTokenizer
        tok = BertTokenizer.from_pretrained(model_name)
        for texts, y in loader:
            enc = tok(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            y = y.to(device)
            p = model(**enc)
            preds.append(p.cpu())
            trues.append(y.cpu())
    else:
        for texts, y in loader:
            y = y.to(device)
            p = model(list(texts))
            preds.append(p.cpu())
            trues.append(y.cpu())
    y_pred = torch.cat(preds, 0).numpy()
    y_true = torch.cat(trues, 0).numpy()
    return y_true, y_pred

def print_channel_metrics(y_true, y_pred, name, k_list=(50,100)):
    # ratio
    mask = y_true > 0
    if mask.sum() > 0:
        ratio = y_pred[mask] / y_true[mask]
        print(f"[{name}] ratio (y_pred/y_true) on {mask.sum()} samples:")
        print(f"  mean={ratio.mean():.4f}  median={np.median(ratio):.4f}  p10={np.percentile(ratio,10):.4f}  p90={np.percentile(ratio,90):.4f}")
    else:
        print(f"[{name}] no positive y_true; skip ratio.")
    # Acc-k
    abs_err = np.abs(y_pred - y_true)
    for k in k_list:
        acc_k = (abs_err <= k).mean()
        print(f"[{name}] Acc-{k}: {acc_k:.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="val")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--arch", type=str, default="bert", choices=["bert","sbert"],
                    help="选择评估的模型架构：bert 或 sbert")
    ap.add_argument("--model_name", type=str, default=None,
                    help="bert 模式下：BERT 名称；sbert 模式下：SentenceTransformer 名称")
    args = ap.parse_args()

    device = args.device if ("cuda" in args.device and torch.cuda.is_available()) else "cpu"

    ds = PromptDataset(args.npz, split=args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # 构建相应架构并加载权重
    if args.arch == "bert":
        model_name = args.model_name or "bert-base-uncased"
        model = BertRegressor(model_name=model_name).to(device)
    else:
        model_name = args.model_name or "all-MiniLM-L6-v2"
        model = STRegressor(model_name=model_name, device=device).to(device)

        # 维度自检，给出更友好的报错（常见于 model_name 写错导致 384/768 不匹配）
        first_linear = model.regressor[0]
        state = torch.load(args.ckpt, map_location=device)
        # 只在 sbert 模式下做一下维度提示
        if "regressor.0.weight" in state:
            in_ckpt = state["regressor.0.weight"].shape[1]
            in_live = first_linear.weight.shape[1]
            if in_ckpt != in_live:
                raise RuntimeError(
                    f"[shape mismatch] regressor in_features: ckpt={in_ckpt}, current_model={in_live}. "
                    f"很可能是 --model_name 与训练时不一致（例如 ckpt 用 all-MiniLM-L6-v2=384，你现在用的是 768 维模型）。"
                )

    # 严格加载
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state, strict=True)

    # 评估
    y_true, y_pred = evaluate_model(model, loader, device, arch=args.arch, model_name=model_name)
    print_channel_metrics(y_true[:,0], y_pred[:,0], name="weak")
    print_channel_metrics(y_true[:,1], y_pred[:,1], name="strong")

if __name__ == "__main__":
    main()
