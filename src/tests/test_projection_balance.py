"""balance_batches 的契约测试：回归 rank1 在 all_gather 超时被杀那次事故喵。

事故：语料按长度降序，回合块按批数均分，长句批全落 rank0，rank1 提前干完，
在 `all_gather` 上等满 1800 秒被 torchrun 终止喵。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_projection import balance_batches  # noqa: E402


def _sorted_lengths(count: int) -> list[int]:
    """长度降序样本，模拟按长度排序的真实语料喵。"""
    return [3000 - 200 * index for index in range(count)]


def _batches(lengths: list[int], per: int) -> list[list[int]]:
    """把下标切成连续批，模拟 plan_prompt_batches 的产出喵。"""
    return [
        list(range(start, min(start + per, len(lengths))))
        for start in range(0, len(lengths), per)
    ]


def test_balance_batches_keeps_rank_loads_close():
    """两 rank 的批 token 总量比必须接近 1 喵。"""
    lengths = _sorted_lengths(20)
    batches = _batches(lengths, 2)
    buckets = balance_batches(batches, lengths, 2)
    loads = [sum(lengths[i] for batch in bucket for i in batch) for bucket in buckets]
    assert min(loads) > 0
    assert max(loads) / min(loads) < 1.3


def test_balance_batches_covers_every_batch_once():
    """每批必须且只能落一个 rank，批内下标原样保留喵。"""
    lengths = _sorted_lengths(9)
    batches = _batches(lengths, 2)
    buckets = balance_batches(batches, lengths, 3)
    flattened = [batch for bucket in buckets for batch in bucket]
    assert sorted(map(tuple, flattened)) == sorted(map(tuple, batches))


def test_balance_batches_single_rank_gets_everything():
    """单 rank 时全部批归它喵。"""
    lengths = _sorted_lengths(4)
    batches = _batches(lengths, 2)
    buckets = balance_batches(batches, lengths, 1)
    assert buckets == [batches]


@pytest.mark.parametrize("world_size", [0, -1])
def test_balance_batches_rejects_non_positive_world(world_size: int):
    """rank 数必须为正喵。"""
    lengths = _sorted_lengths(2)
    with pytest.raises(ValueError):
        balance_batches(_batches(lengths, 1), lengths, world_size)
