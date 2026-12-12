"""等距块采样的下标与教师读取映射测试喵。

样本只用于测量切片：块内必须连续、块间等距、总数不超过上限喵。
"""

from __future__ import annotations

import pytest

from scripts.train_projection import _iter_teacher_reads, sample_block_indices


def test_auto_stride_covers_whole_range_and_limit() -> None:
    """自动步长必须从 0 开始等距铺满全语料，并按上限截断喵。"""
    indices = sample_block_indices(1000, limit=100, block=8, stride=0)
    assert len(indices) == 100
    assert indices[:8] == list(range(8))
    assert indices[8:16] == list(range(80, 88))
    assert indices[-1] == 963
    assert len(set(indices)) == len(indices)


def test_explicit_stride_keeps_blocks_contiguous() -> None:
    """显式步长时块内连续、块间按步长跳喵。"""
    indices = sample_block_indices(100, limit=20, block=5, stride=30)
    assert indices == (
        list(range(0, 5))
        + list(range(30, 35))
        + list(range(60, 65))
        + list(range(90, 95))
    )


def test_without_limit_takes_contiguous_blocks() -> None:
    """不给上限时按块长连续铺满，不额外跳行喵。"""
    indices = sample_block_indices(10, limit=None, block=4, stride=0)
    assert indices == list(range(10))


@pytest.mark.parametrize(
    "block,stride",
    [(0, 0), (-1, 0), (8, 4), (4, -1)],
)
def test_rejects_invalid_block_or_stride(block: int, stride: int) -> None:
    """块长非正或步长小于块长时必须直接报错喵。"""
    with pytest.raises(ValueError):
        sample_block_indices(100, limit=10, block=block, stride=stride)


def test_teacher_reads_use_explicit_index_map() -> None:
    """给了全局下标映射时，读取必须用映射后的真实语料下标喵。"""
    seen: list[list[int]] = []

    class FakeCache:
        def read_prompts(self, indices, drop_first):
            seen.append([int(value) for value in indices])
            return [indices]

    rows = list(
        _iter_teacher_reads(
            FakeCache(),
            [[0, 2]],
            index_map=[10, 20, 30],
        )
    )
    assert seen == [[10, 30]]
    assert rows
