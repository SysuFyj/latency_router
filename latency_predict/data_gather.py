#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
merge_npz.py
将一组“相同格式”的 .npz 合并为一个 .npz（沿第0维拼接）。
- 要求：所有输入 .npz 的键集合一致；同一键的数组除第0维外形状一致。
- 兼容：标量（0维）会自动升维为(1,)后拼接；dtype=object/可变长字符串会用object拼接。

用法示例：
  python merge_npz.py --out merged.npz data/part1.npz data/part2.npz
  python merge_npz.py --out merged.npz data/shards/*.npz
  python merge_npz.py --out merged.npz --glob "logs/*.npz"
  python merge_npz.py --out merged.npz --dir data/shards

"""

import argparse
import glob as globlib
import os
import sys
from typing import Dict, List
import numpy as np


def list_inputs(args) -> List[str]:
    paths = []
    if args.dir:
        paths.extend(sorted([os.path.join(args.dir, f)
                             for f in os.listdir(args.dir)
                             if f.endswith(".npz")]))
    if args.glob:
        paths.extend(sorted(globlib.glob(args.glob)))
    if args.inputs:
        paths.extend(args.inputs)
    # 去重并保序
    seen = set()
    uniq = []
    for p in paths:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def load_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as Z:
        return {k: Z[k] for k in Z.files}


def ensure_same_keys(dicts: List[Dict[str, np.ndarray]]) -> List[str]:
    key_sets = [set(d.keys()) for d in dicts]
    inter = set.intersection(*key_sets)
    union = set.union(*key_sets)
    if inter != union:
        # 有缺失/额外键
        raise ValueError(
            "所有 .npz 的键必须完全一致。\n"
            f"共同键：{sorted(list(inter))}\n"
            f"并集键：{sorted(list(union))}\n"
            "请检查哪些文件缺少或多出字段。"
        )
    return sorted(list(inter))


def check_shapes_compatible(arrs: List[np.ndarray], key: str):
    """
    除第0维外其余维度必须一致；0维标量会被允许。
    """
    # 将标量视作形状 (1,)
    shapes = [(() if a.shape == () else a.shape) for a in arrs]
    # 统一把标量升为(1,)
    norm_shapes = [((1,) if s == () else s) for s in shapes]
    # 取第一个参考形状
    ref = norm_shapes[0]
    # 若其他数组维度数不等于ref，且不只是第0维不同 -> 报错
    for i, s in enumerate(norm_shapes[1:], start=1):
        if len(s) != len(ref):
            raise ValueError(
                f"键 `{key}` 的第 {i} 个数组维度数不一致：{s} vs {ref}"
            )
        # 从第1维开始必须相同
        if s[1:] != ref[1:]:
            raise ValueError(
                f"键 `{key}` 的非拼接维（除第0维外）形状不一致：{s} vs {ref}"
            )
    return ref  # 返回参考形状（用于日志）


def to_concat_ready(a: np.ndarray) -> np.ndarray:
    """把标量升维为(1,)；其他保持。"""
    if a.shape == ():
        return np.asarray([a.item()], dtype=object if a.dtype == object else None)
    return a


def smart_concat(arrs: List[np.ndarray]) -> np.ndarray:
    """
    对同一键的一组数组进行“第0维”拼接。
    - 若出现 object/string 等异构类型，统一用 dtype=object 连接。
    - 若都是数值类型，直接 np.concatenate。
    """
    # 标量升维
    arrs = [to_concat_ready(a) for a in arrs]

    # 是否需要用 object 拼接
    need_object = any(a.dtype == object for a in arrs)
    # 还要考虑可变长字符串/不一致字符串dtype时的安全性
    if not need_object:
        # 若存在字符串但 dtype 不一致，也走 object
        is_str_like = [np.issubdtype(a.dtype, np.str_) or (getattr(a.dtype, "kind", "") in ("U", "S")) for a in arrs]
        if any(is_str_like) and len({a.dtype for a in arrs}) > 1:
            need_object = True

    if need_object:
        arrs_obj = [a.astype(object, copy=False) for a in arrs]
        return np.concatenate(arrs_obj, axis=0)

    # 普通数值/一致类型
    return np.concatenate(arrs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="输出 .npz 文件路径（建议以 .npz 结尾）")
    ap.add_argument("--dir", help="包含 .npz 的目录（会抓取该目录下所有 .npz）")
    ap.add_argument("--glob", help="glob 模式，如 'logs/*.npz'")
    ap.add_argument("inputs", nargs="*", help="显式列出的一批 .npz 路径")
    ap.add_argument("--no-compress", action="store_true", help="使用 np.savez（默认压缩：np.savez_compressed）")
    args = ap.parse_args()

    files = list_inputs(args)
    if not files:
        print("未找到任何输入 .npz。可用方式：\n"
              "  python merge_npz.py --out merged.npz data/a.npz data/b.npz\n"
              "  python merge_npz.py --out merged.npz --glob 'data/*.npz'\n"
              "  python merge_npz.py --out merged.npz --dir data/shards", file=sys.stderr)
        sys.exit(1)

    print(f"将合并 {len(files)} 个文件：")
    for p in files:
        print(" -", p)

    dicts = []
    for p in files:
        try:
            d = load_npz(p)
        except Exception as e:
            print(f"[错误] 读取 {p} 失败：{e}", file=sys.stderr)
            sys.exit(2)
        dicts.append(d)

    keys = ensure_same_keys(dicts)

    # 校验形状，并收集
    merged: Dict[str, np.ndarray] = {}
    for k in keys:
        arrs = [d[k] for d in dicts]
        ref_shape = check_shapes_compatible(arrs, key=k)  # 校验非拼接维一致
        out_arr = smart_concat(arrs)
        merged[k] = out_arr
        # 简要日志
        n_each = [ (a.shape[0] if a.shape != () else 1) for a in arrs ]
        total = sum(n_each)
        print(f"[{k}] 参考形状（除第0维）: {ref_shape[1:] if len(ref_shape)>1 else '()'} | "
              f"拼接前样本数={n_each} -> 合并后={total} | dtype={out_arr.dtype}")

    # 保存
    saver = np.savez if args.no_compress else np.savez_compressed
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    saver(args.out, **merged)
    print(f"✅ 已保存：{args.out}")


if __name__ == "__main__":
    main()
