"""`weighted_blocks` 分活正确性测试喵。

输入: 权重列表与任务总数。
输出: 无（断言失败即测试失败）。
预期: 块首尾相接覆盖全部任务、份额与权重成正比、同输入结果恒定喵。
"""

from __future__ import annotations

import pytest

from moss_small_encoder.train.alignment import weighted_blocks


def test_blocks_cover_every_index_exactly_once() -> None:
    blocks = weighted_blocks([1.0, 1.0], 101)
    assert blocks[0][0] == 0
    assert blocks[-1][1] == 101
    for left, right in zip(blocks, blocks[1:]):
        assert left[1] == right[0]
    assert sum(stop - start for start, stop in blocks) == 101


def test_equal_weights_split_evenly() -> None:
    assert weighted_blocks([1.0, 1.0], 10) == [(0, 5), (5, 10)]


def test_speed_ratio_gives_proportional_share() -> None:
    assert weighted_blocks([6.0, 1.0], 14) == [(0, 12), (12, 14)]


def test_single_rank_takes_everything() -> None:
    assert weighted_blocks([3.5], 7) == [(0, 7)]


def test_zero_weight_rank_gets_empty_block() -> None:
    assert weighted_blocks([5.0, 0.0], 10) == [(0, 10), (10, 10)]


def test_all_zero_weights_fall_back_to_equal() -> None:
    assert weighted_blocks([0.0, 0.0], 4) == [(0, 2), (2, 4)]


def test_result_is_deterministic() -> None:
    first = weighted_blocks([2.0, 1.0, 1.0], 37)
    second = weighted_blocks([2.0, 1.0, 1.0], 37)
    assert first == second


@pytest.mark.parametrize("total", [0, -3])
def test_non_positive_total_returns_empty(total: int) -> None:
    assert weighted_blocks([1.0, 1.0], total) == []


def test_empty_weights_return_empty() -> None:
    assert weighted_blocks([], 9) == []
