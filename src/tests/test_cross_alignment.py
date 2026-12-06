"""跨 tokenizer 对齐核心测试喵。"""

from __future__ import annotations

import pytest
import torch


class CharacterTarget:
    """逐字符 tokenizer 替身喵。"""

    def encode(self, text: str, add_special_tokens: bool = False):
        """返回逐字符 id 喵。"""
        assert add_special_tokens is False
        return [ord(char) for char in text]

    def decode(self, ids):
        """把 id 还原成字符喵。"""
        return "".join(chr(int(value)) for value in ids)

    def offsets(self, text: str):
        """返回逐字符区间喵。"""
        return [(index, index + 1) for index in range(len(text))]


class DoubleDonor(CharacterTarget):
    """每个字符拆成两个 token 的替身喵。"""

    def encode(self, text: str, add_special_tokens: bool = False):
        """返回双编码 ids 喵。"""
        assert add_special_tokens is False
        result = []
        for char in text:
            result.extend([ord(char) * 2, ord(char) * 2 + 1])
        return result

    def offsets(self, text: str):
        """让两个 sub-token 共享同一个字符区间喵。"""
        result = []
        for index in range(len(text)):
            result.extend([(index, index + 1), (index, index + 1)])
        return result


def test_forced_target_segmentation_maps_target_tail_indices() -> None:
    """目标三个 token 应映射到 donor 六个 token 的尾位置喵。"""
    from moss_small_encoder.train.cross_alignment import forced_target_encode

    result = forced_target_encode("abc", CharacterTarget(), DoubleDonor())
    assert result.target_ids == [97, 98, 99]
    assert result.target_last_indices == [1, 3, 5]
    assert len(result.donor_ids) == 6


def test_char_overlap_matrix_is_row_stochastic() -> None:
    """不同边界按字符重叠比例汇总，每行和为 1喵。"""
    from moss_small_encoder.train.cross_alignment import char_overlap_matrix

    matrix = char_overlap_matrix(
        [(0, 3), (3, 5)],
        [(0, 2), (2, 3), (3, 4), (4, 5)],
    )
    assert matrix.shape == (2, 4)
    assert torch.allclose(matrix.sum(1), torch.ones(2))
    assert matrix[0].tolist() == pytest.approx([2 / 3, 1 / 3, 0.0, 0.0])
    assert matrix[1].tolist() == pytest.approx([0.0, 0.0, 0.5, 0.5])


def test_resample_hidden_commutes_with_projection() -> None:
    """字符重采样与线性投影可交换喵。"""
    from moss_small_encoder.train.cross_alignment import (
        char_overlap_matrix,
        resample_hidden,
    )

    matrix = char_overlap_matrix(
        [(0, 2), (2, 4)],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
    )
    hidden = torch.randn(4, 6)
    weight = torch.randn(6, 5)
    assert torch.allclose(
        resample_hidden(hidden, matrix) @ weight,
        resample_hidden(hidden @ weight, matrix),
        atol=1e-6,
    )


def test_detect_alignment_chooses_same_token_or_forced_segmentation() -> None:
    """相同 ids 使用直接 token 对齐，不同 ids 一律走强制切分喵。"""
    from moss_small_encoder.train.cross_alignment import detect_alignment_mode

    assert (
        detect_alignment_mode(CharacterTarget(), CharacterTarget(), ["abc"], "auto")
        == "same_token"
    )
    assert (
        detect_alignment_mode(DoubleDonor(), CharacterTarget(), ["abc"], "auto")
        == "forced_target_seg"
    )
    assert (
        detect_alignment_mode(
            DoubleDonor(), CharacterTarget(), ["abc"], "char_overlap"
        )
        == "char_overlap"
    )


def test_build_alignment_and_resample_hidden_for_char_overlap() -> None:
    """字符模式应返回 donor ids、目标长度和重采样矩阵喵。"""
    from moss_small_encoder.train.cross_alignment import (
        align_hidden_sequence,
        build_alignment,
    )

    alignment = build_alignment(
        "abcd", DoubleDonor(), CharacterTarget(), "char_overlap"
    )
    assert len(alignment.donor_ids) == 8
    assert alignment.target_length == 4
    hidden = torch.arange(8 * 2, dtype=torch.float32).reshape(8, 2)
    aligned = align_hidden_sequence(hidden, alignment)
    assert aligned.shape == (4, 2)
    assert torch.allclose(
        aligned,
        alignment.overlap_matrix @ hidden,
    )


def test_forced_target_encode_cache_matches_uncached() -> None:
    """带缓存与不带缓存必须给出同一 donor 网格喵。"""
    from moss_small_encoder.train.cross_alignment import forced_target_encode

    plain = forced_target_encode("abc", CharacterTarget(), DoubleDonor())
    cache: dict[int, list[int]] = {}
    first = forced_target_encode(
        "abc", CharacterTarget(), DoubleDonor(), cache=cache
    )
    second = forced_target_encode(
        "abc", CharacterTarget(), DoubleDonor(), cache=cache
    )
    assert set(cache) == {97, 98, 99}
    for result in (first, second):
        assert result.donor_ids == plain.donor_ids
        assert result.target_last_indices == plain.target_last_indices


def test_forced_alignment_gathers_last_donor_subtoken() -> None:
    """强切分模式应按目标尾索引选取 donor 隐状态喵。"""
    from moss_small_encoder.train.cross_alignment import (
        align_hidden_sequence,
        build_alignment,
    )

    alignment = build_alignment(
        "abc", DoubleDonor(), CharacterTarget(), "forced_target_seg"
    )
    hidden = torch.arange(6 * 2, dtype=torch.float32).reshape(6, 2)
    aligned = align_hidden_sequence(hidden, alignment)
    assert aligned.tolist() == hidden[[1, 3, 5]].tolist()
