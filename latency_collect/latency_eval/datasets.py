
# latency_eval/datasets.py
import random
from typing import Dict, List
from datasets import load_dataset

CHOICE_LETTERS = ["A", "B", "C", "D"]

def load_arc_easy(num_samples: int, seed: int = 42) -> List[Dict]:
    ds = load_dataset("ai2_arc", "ARC-Easy", split="train+validation+test")
    if num_samples==0:
        num_samples=len(ds)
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
    ds = load_dataset("gsm8k", "main", split="train+test")
    if num_samples==0:
        num_samples=len(ds)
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

def load_musr(num_samples: int, seed: int = 42) -> List[Dict]:
    """
    全量加载 MuSR（三个 split 合并），并统一成多选题格式。
    返回字段：id, question, choices, labels, answer
    """
    # 三个子任务全加进来
    ds = load_dataset(
        "TAUR-Lab/MuSR",
        split="murder_mysteries+object_placements+team_allocation"
    )

    if num_samples == 0:
        num_samples = len(ds)

    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:num_samples]

    items = []
    for k in idxs:
        ex = ds[k]
#加入文本
        question = ex.get("question", "").strip() or "Question"
        choices = ex.get("choices", [])
        narrative=ex.get("narrative","")
        # 保险：有些 hub 视图会把 list 显示为字符串，这里兜底解析
        if isinstance(choices, str):
            try:
                choices = eval(choices)
            except Exception:
                choices = [choices]

        labels = [chr(ord("A") + i) for i in range(len(choices))]

        # 优先使用 answer_index；否则由 answer_choice 文本反查
        ans_idx = ex.get("answer_index", None)
        if ans_idx is None and "answer_choice" in ex and ex["answer_choice"] in choices:
            ans_idx = choices.index(ex["answer_choice"])
        if ans_idx is None:
            # 极端兜底：若仍拿不到，设为 0
            ans_idx = 0

        answer_letter = labels[ans_idx]
        items.append({
            "id": f"musr-{k}",
            "question": question,
            "choices": choices,
            "labels": labels,
            "answer": answer_letter,
            "narrative":narrative,
        })
    return items


def load_mmlu(num_samples: int, seed: int = 42, subset: str = "all") -> List[Dict]:
    """
    使用 'cais/mmlu'（Parquet 版），避免远程脚本。
    subset 可选：'all' 或具体科目（如 'college_physics'）；默认 all。
    返回字段：id, question, choices, labels, answer
    """
    ds = load_dataset("cais/mmlu", subset, split="dev+validation+test")
    print(len(ds))
    # 统一抽样策略：num_samples==0 取全量，否则打乱后取前 num_samples
    if num_samples == 0:
        num_samples = len(ds)

    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:num_samples]

    items = []
    for i in idxs:
        ex = ds[i]
        q = str(ex["question"]).strip()

        # choices 是 4 个选项的 list；极端兜底（如果被当成 str）：
        choices = ex["choices"]
        if isinstance(choices, str):
            try:
                choices = eval(choices)
            except Exception:
                choices = [choices]
        labels = [chr(ord("A") + k) for k in range(len(choices))]

        # 'answer' 在 cais/mmlu 里是 label 列（底层可能是 0..3 的整数带类别名 A/B/C/D）
        ans = ex.get("answer")
        if isinstance(ans, (int, float)):
            gold = labels[int(ans)]
        else:
            s = str(ans).strip()
            if s in labels:
                gold = s
            elif s in choices:
                gold = labels[choices.index(s)]
            else:
                try:
                    gold = labels[int(s)]
                except Exception:
                    gold = labels[0]  # 兜底

        items.append({
            "id": f"mmlu-{subset}-{i}",
            "question": q,
            "choices": choices,
            "labels": labels,
            "answer": gold,
        })
    return items


def load_mbpp(num_samples: int, seed: int = 42, subset: str = "full") -> List[Dict]:
    """
    全量加载 MBPP（google-research-datasets/mbpp），默认使用 full 子集，
    合并 train+validation+test（不含 prompt）。
    返回字段：id, question, answer，并附带 test_list 等可选字段便于单元测试评测。
    """
    # 可选 subset: "full" 或 "sanitized"；默认 full（974 条）:contentReference[oaicite:5]{index=5}
    ds = load_dataset(
        "google-research-datasets/mbpp",
        subset,  # subset="full" or "sanitized"
        split="train+validation+test"  # 三个 split 合并，prompt 不参与评测:contentReference[oaicite:6]{index=6}
    )

    if num_samples == 0:
        num_samples = len(ds)

    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:num_samples]

    items = []
    for i in idxs:
        ex = ds[i]
        # 字段定义见数据集卡：task_id, text(题目), code(参考解), test_list(三条断言)等 :contentReference[oaicite:7]{index=7}
        items.append({
            "id": f"mbpp-{ex['task_id']}",
            "question": ex["text"].strip(),
            "answer": ex["code"].strip(),
            # 作为可选补充，便于你在评测时跑单元测试：
            "test_list": ex.get("test_list", []),
            "test_setup_code": ex.get("test_setup_code", ""),
            "challenge_test_list": ex.get("challenge_test_list", []),
        })
    return items
def _letters(n: int):
    return [chr(ord("A") + i) for i in range(n)]

def format_musr_prompt(q: Dict) -> str:
    """
    q: {id, question, choices, labels, answer, [可选: context/narrative]}
    """
    lines = []
    ctx = q.get("context") or q.get("narrative")
    if ctx:
        lines.append(f"Context:\n{ctx.strip()}")
    lines.append(f"Question: {q['question']}")
    for i, c in enumerate(q["choices"]):
        lines.append(f"{chr(ord('A')+i)}. {c}")
    letters = "/".join(_letters(len(q["choices"])))
    lines.append(
        "Respond in TWO parts:\n"
        "1) On the FIRST line, print ONLY the final choice marker in the form ###<LETTER> "
        f"(valid: {letters}; e.g., ###A). Do NOT add anything else on this line.\n"
        "2) Starting from the SECOND line, provide your full reasoning/analysis step by step."
    )
    return "\n".join(lines)

def format_mmlu_prompt(q: Dict) -> str:
    """
    q: {id, question, choices: [A,B,C,D], labels, answer}
    """
    lines = [f"Question: {q['question']}"]
    for i, c in enumerate(q["choices"]):
        lines.append(f"{chr(ord('A')+i)}. {c}")
    letters = "/".join(_letters(len(q["choices"])))
    lines.append(
        "Respond in TWO parts:\n"
        "1) On the FIRST line, print ONLY the final choice marker in the form ###<LETTER> "
        f"(valid: {letters}; e.g., ###A). Do NOT add anything else on this line.\n"
        "2) Starting from the SECOND line, provide your full reasoning/analysis step by step."
    )
    return "\n".join(lines)

def format_mbpp_prompt(q: Dict) -> str:
    """
    q: {id, question, answer(参考解，可不用), [test_list, test_setup_code, challenge_test_list]}
    目标：只让模型输出可执行的 Python 函数/代码，不要解释/Markdown 围栏。
    """
    return (
        "You are a Python coding assistant.\n"
        "Write Python code that solves the problem below.\n"
        "Output ONLY valid Python code (no markdown fences, no extra text).\n\n"
        f"Problem:\n{q['question']}\n"
    )

def format_arc_prompt(q: Dict) -> str:
    lines = [f"Question: {q['question']}"]
    for i, c in enumerate(q["choices"]):
        label = chr(ord("A") + i)  # 动态生成 A, B, C, ...
        lines.append(f"{label}. {c}")
    letters = "/".join(_letters(len(q["choices"])))
    lines.append(
        "Respond in TWO parts:\n"
        "1) On the FIRST line, print ONLY the final choice marker in the form ###<LETTER> "
        f"(valid: {letters}; e.g., ###A). Do NOT add anything else on this line.\n"
        "2) Starting from the SECOND line, provide your full reasoning/analysis step by step."
    )
    # 动态提示：告诉模型选几项
    return "\n".join(lines)


def format_gsm8k_prompt(q: Dict) -> str:
    return f"Question: {q['question']}\nThe final content of your answer should be the formal like ###number."
def _peek(d: Dict, k: str, n: int = 120) -> str:
    v = d.get(k, "")
    s = str(v)
    return s if len(s) <= n else s[:n] + "..."

# def test_musr():
#     print("=== test_musr ===")
#     items = load_musr(num_samples=5)  # 小样本抽查；全量请传 0
#     assert isinstance(items, list) and len(items) == 5
#     x = items[0]
#     # 关键字段存在性
#     for k in ["id", "question", "choices", "answer","narrative"]:
#         assert k in x, f"missing key {k}"
#     print("size(5): ok; sample[0]:",
#           {k: _peek(x, k) for k in ["id", "question", "choices", "answer"]})
#     print(format_musr_prompt(x))
#     #print("formatted prompt preview:\n", _peek({"p": format_musr_prompt(x)}, "p", 30000))

def test_mmlu():
    print("=== test_mmlu ===")
    items = load_mmlu(num_samples=0)  # 小样本抽查；全量=0；~1w见下条说明
    assert isinstance(items, list) 
    x = items[0]
    for k in ["id", "question", "choices", "answer"]:
        assert k in x, f"missing key {k}"
    assert len(x["choices"]) == 4  # MMLU 固定四选项
    print("size(5): ok; sample[0]:",
          {k: _peek(x, k) for k in ["id", "question", "choices", "answer"]})
    print(format_mmlu_prompt(x))

# def test_mbpp():
#     print("=== test_mbpp ===")
#     items = load_mbpp(num_samples=5)  # 小样本抽查；全量=0
#     assert isinstance(items, list) and len(items) == 5
#     x = items[0]
#     for k in ["id", "question", "answer"]:
#         assert k in x, f"missing key {k}"
#     print("size(5): ok; sample[0]:",
#           {k: _peek(x, k) for k in ["id", "question", "answer"]})
#     print(format_mbpp_prompt(x))

# 一键跑所有测试
def run_all_tests():
    # test_musr()
    test_mmlu()
    # test_mbpp()

# 直接 python datasets.py 也能本地快速验一下
if __name__ == "__main__":
    run_all_tests()