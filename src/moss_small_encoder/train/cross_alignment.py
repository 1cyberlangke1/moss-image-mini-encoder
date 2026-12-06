"""跨 tokenizer 对齐：forced target segmentation 与字符重叠重采样喵。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
from pathlib import Path

import torch

TARGET_TOKENIZER_REPO = "Qwen/Qwen3.5-9B"
TARGET_TOKENIZER_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def load_target_tokenizer(path: Path | None = None):
    """加载教师 tokenizer，本地文件优先，否则只取固定 revision 的 tokenizer.json喵。"""
    from tokenizers import Tokenizer

    if path is not None:
        return Tokenizer.from_file(str(path))
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        TARGET_TOKENIZER_REPO,
        "tokenizer.json",
        revision=TARGET_TOKENIZER_REVISION,
    )
    return Tokenizer.from_file(downloaded)


def load_donor_tokenizer(source: Path | str, tokenizer_file: Path | None = None):
    """加载学生 tokenizer，显式 tokenizer 文件优先喵。"""
    if tokenizer_file is not None:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(tokenizer_file))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source, use_fast=True)


def tokenizer_pad_id(tokenizer: Any) -> int:
    """返回适合右 padding 的 token id喵。"""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return int(eos_id)
    if hasattr(tokenizer, "token_to_id"):
        return int(tokenizer.token_to_id("<|endoftext|>") or 0)
    return 0


def _encode_ids(tokenizer: Any, text: str, add_special_tokens: bool = False) -> list[int]:
    """兼容 tokenizers.Tokenizer 与 HuggingFace tokenizer 的编码入口喵。"""
    try:
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        encoded = tokenizer.encode(text)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return [int(value) for value in encoded]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    """兼容常见 tokenizer 的 decode 调用喵。"""
    try:
        return str(tokenizer.decode([int(value) for value in ids]))
    except TypeError:
        return str(tokenizer.decode([int(value) for value in ids], skip_special_tokens=False))


def _encode_many(tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """一次性编码多个片段，缺批量接口时退回逐条编码喵。

    输入:
        tokenizer: `tokenizers.Tokenizer` 或 HuggingFace 预训练 tokenizer。
        texts: 待编码的文本片段，保持原顺序。
    输出:
        与 `texts` 等长的 id 列表；单个片段编码为空时返回空列表。
    预期:
        优先走 `encode_batch`，其次走 `tokenizer(list[str])`，最后逐条 `_encode_ids`。
        三条路都不加特殊 token，结果与逐条编码一致喵。
    """
    if not texts:
        return []
    encode_batch = getattr(tokenizer, "encode_batch", None)
    if callable(encode_batch):
        try:
            encodings = encode_batch(list(texts), add_special_tokens=False)
        except TypeError:
            encodings = encode_batch(list(texts))
        rows: list[list[int]] = []
        for encoded in encodings:
            values = encoded.ids if hasattr(encoded, "ids") else encoded
            rows.append([int(value) for value in values])
        return rows
    if callable(tokenizer):
        try:
            encoded = tokenizer(list(texts), add_special_tokens=False)
            batch_ids = encoded["input_ids"]
        except Exception:
            batch_ids = None
        if batch_ids is not None:
            rows = [[int(value) for value in row] for row in batch_ids]
            if len(rows) == len(texts):
                return rows
    return [_encode_ids(tokenizer, text) for text in texts]


def _offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    """取得无特殊 token 的字符区间，失败时返回空列表喵。"""
    offsets_method = getattr(tokenizer, "offsets", None)
    if callable(offsets_method):
        try:
            return [
                (int(start), int(end))
                for start, end in offsets_method(text)
            ]
        except Exception:
            pass
    if hasattr(tokenizer, "encode") and not callable(tokenizer):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        offsets = getattr(encoded, "offsets", None)
        if offsets is not None:
            return [(int(start), int(end)) for start, end in offsets]
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded.get("offset_mapping") if hasattr(encoded, "get") else None
        if offsets is not None:
            return [(int(start), int(end)) for start, end in offsets]
    except Exception:
        pass
    return []


@dataclass(frozen=True)
class ForcedSegmentation:
    """forced target segmentation 的输入与目标 token 尾索引喵。"""

    donor_ids: list[int]
    target_last_indices: list[int]
    target_ids: list[int]


@dataclass(frozen=True)
class PromptAlignment:
    """一条 prompt 的 donor 输入与目标 token 网格映射喵。"""

    mode: str
    donor_ids: list[int]
    target_length: int
    gather_indices: list[int] | None = None
    overlap_matrix: torch.Tensor | None = None


def build_alignment(
    text: str,
    donor_tokenizer: Any,
    target_tokenizer: Any,
    mode: str,
    forced_cache: dict[int, list[int]] | None = None,
) -> PromptAlignment:
    """按指定模式构造学生输入与 teacher 网格映射喵。

    输入:
        text: 已套模板的提示词。
        donor/target tokenizer: 学生与教师 tokenizer。
        mode: `same_token` / `forced_target_seg` / `char_overlap`。
        forced_cache: 可选的目标 token id → 学生子 token id 缓存，跨 prompt 复用喵。
    输出:
        `PromptAlignment`，含 donor ids 与目标网格映射。
    预期:
        `forced_target_seg` 传缓存时，重复 token 只编码一次喵。
    """
    target_ids = _encode_ids(target_tokenizer, text)
    if not target_ids:
        raise ValueError("目标 tokenizer 没有产生 token喵")
    if mode == "same_token":
        donor_ids = _encode_ids(donor_tokenizer, text)
        if donor_ids != target_ids:
            raise ValueError("显式 same_token 模式下双方 token ids 不一致喵")
        return PromptAlignment(
            mode=mode,
            donor_ids=donor_ids,
            target_length=len(target_ids),
            gather_indices=list(range(len(target_ids))),
        )
    if mode == "forced_target_seg":
        forced = forced_target_encode(
            text, target_tokenizer, donor_tokenizer, cache=forced_cache
        )
        return PromptAlignment(
            mode=mode,
            donor_ids=forced.donor_ids,
            target_length=len(forced.target_ids),
            gather_indices=forced.target_last_indices,
        )
    if mode == "char_overlap":
        donor_ids = _encode_ids(donor_tokenizer, text)
        target_offsets = _offsets(target_tokenizer, text)
        donor_offsets = _offsets(donor_tokenizer, text)
        if not target_offsets or not donor_offsets:
            raise ValueError("char_overlap 需要双方 tokenizer 提供 offsets喵")
        return PromptAlignment(
            mode=mode,
            donor_ids=donor_ids,
            target_length=len(target_offsets),
            overlap_matrix=char_overlap_matrix(target_offsets, donor_offsets),
        )
    raise ValueError(f"未知 alignment mode {mode!r}喵")


def align_hidden_sequence(
    hidden: torch.Tensor,
    alignment: PromptAlignment,
) -> torch.Tensor:
    """把 donor 隐状态重采样或 gather 到目标 token 数喵。"""
    if hidden.ndim != 2:
        raise ValueError(f"hidden 需要二维，实际 {tuple(hidden.shape)}喵")
    if hidden.shape[0] != len(alignment.donor_ids):
        raise ValueError(
            f"hidden 有 {hidden.shape[0]} token，alignment donor 有 "
            f"{len(alignment.donor_ids)} token喵"
        )
    if alignment.gather_indices is not None:
        indices = torch.tensor(
            alignment.gather_indices, dtype=torch.long, device=hidden.device
        )
        return hidden.index_select(0, indices)
    if alignment.overlap_matrix is not None:
        return resample_hidden(hidden, alignment.overlap_matrix)
    raise ValueError("alignment 中没有 gather_indices 或 overlap_matrix喵")


def forced_target_encode(
    text: str,
    target_tokenizer: Any,
    donor_tokenizer: Any,
    cache: dict[int, list[int]] | None = None,
) -> ForcedSegmentation:
    """目标 tokenizer 先切分，再逐片编码 donor，建立精确目标网格喵。

    输入:
        text: 原始文本。
        target_tokenizer: 教师 tokenizer，决定目标 token 网格。
        donor_tokenizer: 学生 tokenizer，逐片重新编码。
        cache: 可选的目标 token id → 学生子 token id 缓存；同一 token 只编码一次喵。
    输出:
        `ForcedSegmentation`，`target_last_indices` 是每个目标 token 在 donor 序列里的尾下标。
    预期:
        无缓存时用一次 `encode_batch` 处理全部分片；有缓存时只编码新 token，
        拼接结果与逐条编码完全一致喵。
    """
    if not text:
        raise ValueError("text 不能为空喵")
    target_ids = _encode_ids(target_tokenizer, text)
    if not target_ids:
        raise ValueError("目标 tokenizer 没有产生 token喵")
    fallback = _encode_ids(donor_tokenizer, " ") or [0]
    donor_ids: list[int] = []
    target_last_indices: list[int] = []
    if cache is None:
        pieces = [_decode_ids(target_tokenizer, [target_id]) for target_id in target_ids]
        for sub in _encode_many(donor_tokenizer, pieces):
            donor_ids.extend(sub or fallback)
            target_last_indices.append(len(donor_ids) - 1)
        return ForcedSegmentation(donor_ids, target_last_indices, target_ids)

    pending = list(
        dict.fromkeys(
            target_id for target_id in target_ids if target_id not in cache
        )
    )
    if pending:
        pieces = [_decode_ids(target_tokenizer, [target_id]) for target_id in pending]
        for target_id, sub in zip(pending, _encode_many(donor_tokenizer, pieces)):
            cache[target_id] = list(sub) if sub else list(fallback)
    for target_id in target_ids:
        donor_ids.extend(cache[target_id])
        target_last_indices.append(len(donor_ids) - 1)
    return ForcedSegmentation(donor_ids, target_last_indices, target_ids)


def char_overlap_matrix(
    target_offsets: Sequence[tuple[int, int]],
    donor_offsets: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """构造 `[T_target,T_donor]` 的逐行归一化字符重叠矩阵喵。"""
    target_length = len(target_offsets)
    donor_length = len(donor_offsets)
    if target_length == 0 or donor_length == 0:
        raise ValueError("target_offsets 和 donor_offsets 都不能为空喵")
    matrix = torch.zeros(target_length, donor_length, dtype=torch.float32)
    search_start = 0
    for row, (target_start, target_end) in enumerate(target_offsets):
        if target_end <= target_start:
            fallback = min(
                donor_length - 1,
                max(0, round(row * (donor_length - 1) / max(1, target_length - 1))),
            )
            matrix[row, fallback] = 1.0
            continue
        while search_start < donor_length and donor_offsets[search_start][1] <= target_start:
            search_start += 1
        total = 0.0
        donor_index = search_start
        while donor_index < donor_length and donor_offsets[donor_index][0] < target_end:
            donor_start, donor_end = donor_offsets[donor_index]
            if donor_end > donor_start:
                overlap = min(target_end, donor_end) - max(target_start, donor_start)
                if overlap > 0:
                    matrix[row, donor_index] = float(overlap)
                    total += float(overlap)
            donor_index += 1
        if total > 0:
            matrix[row] /= total
        else:
            matrix[row, min(donor_length - 1, search_start)] = 1.0
    return matrix


def resample_hidden(hidden: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """把 `[T_donor,D]` 隐状态按 `[T_target,T_donor]` 矩阵重采样喵。"""
    if hidden.ndim != 2 or matrix.ndim != 2:
        raise ValueError("hidden 和 matrix 都需要二维喵")
    if hidden.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"hidden token 数 {hidden.shape[0]} 与 matrix donor 维 {matrix.shape[1]} 不符喵"
        )
    return matrix.to(device=hidden.device, dtype=hidden.dtype) @ hidden


def detect_alignment_mode(
    donor_tokenizer: Any,
    target_tokenizer: Any,
    prompts: Sequence[str],
    forced_mode: str = "auto",
) -> str:
    """从编码一致性选择直接 token 对齐，否则强制切分喵。

    输入:
        donor/target tokenizer: 学生与教师 tokenizer。
        prompts: 至少一条探针文本。
        forced_mode: `auto` 或显式 alignment 模式。
    输出:
        `same_token` 或 `forced_target_seg`；显式模式原样返回。
    预期:
        `auto` 不再选 `char_overlap`，跨 tokenizer 一律走可缓存的强制切分喵。
    """
    if forced_mode != "auto":
        if forced_mode not in {"same_token", "forced_target_seg", "char_overlap"}:
            raise ValueError(f"未知 alignment mode {forced_mode!r}喵")
        return forced_mode
    probe = list(prompts[: min(5, len(prompts))])
    if probe and all(
        _encode_ids(donor_tokenizer, text) == _encode_ids(target_tokenizer, text)
        for text in probe
    ):
        return "same_token"
    return "forced_target_seg"
