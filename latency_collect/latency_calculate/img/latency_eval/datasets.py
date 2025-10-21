# latency_eval/datasets.py
import random
from typing import Dict, List
from datasets import load_dataset

CHOICE_LETTERS = ["A", "B", "C", "D"]

def load_arc_easy(num_samples: int, seed: int = 42) -> List[Dict]:
    ds = load_dataset("ai2_arc", "ARC-Easy", split="train")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:num_samples]
    items = []
    for i in idxs:
        ex = ds[i]
        q = ex["question"]
        choices = ex["choices"]["text"]
        labels = ex["choices"]["label"]
        gold = ex["answerKey"]
        order = sorted(range(len(labels)), key=lambda k: labels[k])
        choices = [choices[j] for j in order]
        labels  = [labels[j] for j in order]
        items.append({
            "id": ex["id"],
            "question": q.strip(),
            "choices": choices,
            "labels": labels,
            "answer": gold.strip(),
        })
    return items

def load_gsm8k(num_samples: int, seed: int = 42) -> List[Dict]:
    ds = load_dataset("gsm8k", "main", split="train")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:num_samples]
    items = []
    for i in idxs:
        ex = ds[i]
        q = ex["question"].strip()
        a = ex["answer"].strip()
        items.append({
            "id": f"gsm8k-{i}",
            "question": q,
            "answer": a,
        })
    return items

def format_arc_prompt(q: Dict) -> str:
    lines = [f"Question: {q['question']}"]
    for i, c in enumerate(q["choices"]):
        label = CHOICE_LETTERS[i] if i < len(CHOICE_LETTERS) else f"Option-{i+1}"
        lines.append(f"{label}. {c}")
    lines.append(f"Answer with only the option letter ({'/'.join(q['labels'])}). Do not explain.")
    return "\n".join(lines)


def format_gsm8k_prompt(q: Dict) -> str:
    return f"Question: {q['question']}\nThinking in short,and the final content of your answer should be the formal like ###number."
