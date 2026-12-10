"""按真实学生宽度拆批的测试喵。

输入: 构造好的假对齐（只提供 donor_ids）与预算。
输出: 无（断言失败即失败）。
预期: 超预算的批必须对半拆，直到每批 `条数 × 头数 × 宽度²` 不超预算；
      预算够大时原批不动；拆开后教师行区间必须仍能对上原始块喵。
"""

from __future__ import annotations

from scripts import train_projection


class _Alignment:
    """只带 donor_ids 的假对齐，够 `_pad_alignment_ids` 使用喵。"""

    def __init__(self, donor_length: int) -> None:
        """按给定长度造一串递增 id，内容不影响宽度喵。"""
        self.donor_ids = list(range(donor_length))


def _prepared(batch: list[int], teacher_length: int):
    """拼一个 `_iter_prepared_batches` 形状的六元组，后三项本函数不读喵。"""
    alignments = [_Alignment(teacher_length) for _ in batch]
    expected = [teacher_length] * len(batch)
    return batch, alignments, expected, None, None, None


def test_bounded_batches_split_until_within_budget() -> None:
    """4 条 4096 token 在 16 头下必须拆成 4 个单条批，顺序不变喵。"""
    budget = 16 * 4096 * 4096
    rows = list(
        train_projection._iter_bounded_batches(
            [_prepared([10, 11, 12, 13], 4096)], 0, 16, budget
        )
    )
    assert [row[0] for row in rows] == [[10], [11], [12], [13]]
    for batch, _alignments, _expected, ids, mask, lengths, _index, low, high in rows:
        span = int(ids.shape[1])
        assert len(batch) * 16 * span * span <= budget
        assert int(ids.shape[0]) == len(batch) == int(mask.shape[0])
        assert lengths == [4096]
        assert high - low == len(batch) * 4096


def test_bounded_batches_keeps_small_batch_intact() -> None:
    """预算充足时不得拆批，顺序与内容原样保留喵。"""
    rows = list(
        train_projection._iter_bounded_batches(
            [_prepared([0, 1, 2], 64)], 7, 16, 10**9
        )
    )
    assert len(rows) == 1
    assert rows[0][0] == [0, 1, 2]
    assert rows[0][3].shape == (3, 64)
    assert (rows[0][7], rows[0][8]) == (0, 192)


def test_bounded_batches_tracks_teacher_rows_across_split() -> None:
    """拆成两条后，教师行区间必须首尾相接且总和等于原块喵。"""
    rows = list(
        train_projection._iter_bounded_batches(
            [_prepared([4, 5], 4096)], 0, 16, 16 * 4096 * 4096
        )
    )
    assert [row[0] for row in rows] == [[4], [5]]
    assert [(row[7], row[8]) for row in rows] == [(0, 4096), (4096, 8192)]
    assert all(row[6] == 0 for row in rows)


def test_bounded_batches_indexes_each_source_batch() -> None:
    """每输入一批就换一个序号，第二个批的教师行从零重新开始喵。"""
    rows = list(
        train_projection._iter_bounded_batches(
            [_prepared([0], 32), _prepared([1], 32)], 0, 16, 10**9
        )
    )
    assert [row[6] for row in rows] == [0, 1]
    assert [(row[7], row[8]) for row in rows] == [(0, 32), (0, 32)]


def test_bounded_batches_logs_only_on_split() -> None:
    """拆分时才回调，且报出的元素数必须等于算式乘积喵。"""
    calls: list[tuple[int, int, int]] = []

    def record(size: int, width: int, elements: int) -> None:
        """把回调参数原样记下来喵。"""
        calls.append((size, width, elements))

    list(
        train_projection._iter_bounded_batches(
            [_prepared([0, 1], 4096)],
            0,
            16,
            16 * 4096 * 4096,
            log=record,
        )
    )
    assert calls == [(2, 4096, 2 * 16 * 4096 * 4096)]


def test_bounded_batches_keeps_single_oversized_prompt() -> None:
    """单条自身超预算时也必须保留，绝不丢样本喵。"""
    rows = list(
        train_projection._iter_bounded_batches([_prepared([5], 9000)], 0, 16, 1)
    )
    assert len(rows) == 1
    assert rows[0][0] == [5]
    assert (rows[0][7], rows[0][8]) == (0, 9000)


def test_attention_heads_reads_config_and_falls_back() -> None:
    """有 config 时读查询头数，没有时退回 32 这个保守值喵。"""

    class _Config:
        num_attention_heads = 16
        num_key_value_heads = 8

    class _Model:
        config = _Config()

    class _Student:
        model = _Model()

    class _Bare:
        pass

    assert train_projection.attention_heads(_Student()) == 16
    assert train_projection.attention_heads(_Bare()) == 32
