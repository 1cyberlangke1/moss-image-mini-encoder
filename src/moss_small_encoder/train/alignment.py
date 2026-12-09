"""双卡 prompt 分片与无验证集批规划喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def partition_prompt_indices(
    prompt_count: int, rank: int, world_size: int
) -> np.ndarray:
    """把全部 prompt 按 rank 轮转切分，不额外制造 val/test 集合喵。"""
    if prompt_count < 0:
        raise ValueError("prompt_count 必须非负喵")
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} 不在 world_size={world_size} 范围内喵")
    return np.arange(rank, prompt_count, world_size, dtype=np.int64)


def plan_prompt_batches(
    lengths: Sequence[int],
    *,
    prompt_indices: Sequence[int] | np.ndarray | None = None,
    max_tokens: int,
    max_prompts: int,
    max_padded_tokens: int | None = None,
    max_attention_tokens: int | None = None,
) -> list[list[int]]:
    """保持 prompt 原顺序和完整性，按 token/条数预算切批喵。

    输入:
        lengths: 每条 prompt 的真实 token 数。
        prompt_indices: 要切批的下标子集；None 表示全部。
        max_tokens: 每批真实 token 上限。
        max_prompts: 每批条数上限。
        max_padded_tokens: 每批补齐后 `条数 × 最长` 的上限；None 表示不限制喵。
        max_attention_tokens: 每批 `条数 × 最长²` 的上限；None 表示不限制喵。
    输出:
        批列表，批内批间都保持输入顺序。
    预期:
        补齐上限挡住「一条超长 + 一堆超短」，注意力上限挡住序列长度平方膨胀；
        单条 prompt 自身超限时仍独占一批，不产生空批喵。
    """
    if max_tokens <= 0 or max_prompts <= 0:
        raise ValueError("max_tokens 和 max_prompts 都必须大于 0喵")
    if max_padded_tokens is not None and max_padded_tokens <= 0:
        raise ValueError("max_padded_tokens 必须大于 0喵")
    if max_attention_tokens is not None and max_attention_tokens <= 0:
        raise ValueError("max_attention_tokens 必须大于 0喵")
    indices = (
        np.arange(len(lengths), dtype=np.int64)
        if prompt_indices is None
        else np.asarray(prompt_indices, dtype=np.int64)
    )
    batches: list[list[int]] = []
    current: list[int] = []
    used = 0
    longest = 0
    for value in indices:
        index = int(value)
        if not 0 <= index < len(lengths):
            raise IndexError(f"prompt 下标 {index} 越界喵")
        length = int(lengths[index])
        if length <= 0:
            raise ValueError(f"prompt {index} 的 token 数必须为正喵")
        padded = (len(current) + 1) * max(longest, length)
        span = max(longest, length)
        attention = (len(current) + 1) * span * span
        crowded = bool(current) and (
            used + length > max_tokens
            or len(current) >= max_prompts
            or (max_padded_tokens is not None and padded > max_padded_tokens)
            or (
                max_attention_tokens is not None
                and attention > max_attention_tokens
            )
        )
        if crowded:
            batches.append(current)
            current = []
            used = 0
            longest = 0
        current.append(index)
        used += length
        longest = max(longest, length)
    if current:
        batches.append(current)
    return batches


def weighted_blocks(
    weights: Sequence[float], total: int
) -> list[tuple[int, int]]:
    """按权重把 total 个连续任务切成互不重叠的块，一个块给一个 rank喵。

    输入:
        weights: 每个 rank 的期望份额权重，非负，至少一个大于 0。
        total: 要分配的任务总数，按输入顺序编号 0..total-1。
    输出:
        长度 len(weights) 的 `(start, stop)` 列表，块首尾相接覆盖 0..total，
        同一组输入在任何 rank 上结果完全一致喵。
    预期:
        用最大余数法分配整数份额。每个 rank 只读自己那段连续区间，
        避免两个进程在同一个大文件上交替抢占同一份页缓存喵。
    """
    count = len(weights)
    if total <= 0 or count <= 0:
        return []
    table = [max(float(value), 0.0) for value in weights]
    if sum(table) <= 0.0:
        table = [1.0] * count
    unit = sum(table)
    exact = [total * value / unit for value in table]
    shares = [int(value) for value in exact]
    remainder = total - sum(shares)
    order = sorted(
        range(count),
        key=lambda index: (-(exact[index] - shares[index]), index),
    )
    for index in order[:remainder]:
        shares[index] += 1
    blocks: list[tuple[int, int]] = []
    cursor = 0
    for share in shares:
        blocks.append((cursor, cursor + share))
        cursor += share
    return blocks


def pair_prompt_indices(prompt_count: int) -> list[list[int]]:
    """按双卡每 rank 一条 prompt 配成全局对，奇数尾项重复自身喵。"""
    if prompt_count <= 0:
        raise ValueError("prompt_count 必须为正喵")
    pairs = []
    for start in range(0, prompt_count, 2):
        first = start
        second = start + 1 if start + 1 < prompt_count else first
        pairs.append([first, second])
    return pairs
