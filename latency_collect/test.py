# check_arc_choices.py
from datasets import load_dataset

def main():
    ds = load_dataset("ai2_arc", "ARC-Easy", split="train+validation+test")
    max_choices = 0
    min_choices = 999
    counts = []
    for ex in ds:
        n = len(ex["choices"]["text"])
        counts.append(n)
        max_choices = max(max_choices, n)
        min_choices = min(min_choices, n)

    print(f"总样本数: {len(ds)}")
    print(f"最少选项数: {min_choices}")
    print(f"最多选项数: {max_choices}")
    print("选项数量分布统计：")
    from collections import Counter
    for k, v in sorted(Counter(counts).items()):
        print(f"{k} 个选项: {v} 条样本")

if __name__ == "__main__":
    main()
