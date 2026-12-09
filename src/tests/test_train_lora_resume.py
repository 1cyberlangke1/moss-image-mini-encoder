"""LoRA 全局切批、双卡均分与跨会话断点的单元测试喵。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.train_lora import (
    _batch_costs,
    _load_lora_state,
    _lora_state_identity,
    _pad_batches_to_multiple,
    _parse_args,
    _rows,
    _save_lora_state,
    _snake_split,
)


def _identity(student: str = "s") -> dict:
    """构造一份最小身份字典，字段形态与真实使用一致喵。"""
    args = _parse_args(
        ["--student", student, "--projection", "p", "--moss-model", "m"]
    )
    return _lora_state_identity(
        args,
        taps=(0, -2),
        alignment="forced_target_seg",
        world_size=2,
        corpus_fingerprint="abc",
    )


def test_batch_costs_sums_prompt_lengths() -> None:
    """批成本应等于批内各 prompt token 数之和喵。"""
    lengths = [11, 3, 7, 5]
    assert _batch_costs([[0, 1], [2], [3, 0]], lengths) == [14, 7, 16]


def test_batch_costs_rejects_out_of_range_index() -> None:
    """越界下标必须立刻报错，不能静默少算成本喵。"""
    with pytest.raises(IndexError):
        _batch_costs([[0, 4]], [11, 3, 7, 5])


def test_snake_split_gives_every_rank_same_count() -> None:
    """两卡每一步的微批数必须完全相等，否则 DDP allreduce 次数不一致喵。"""
    costs = [10, 9, 8, 7, 6, 5, 4, 3]
    shares = _snake_split(list(range(8)), costs, 2)
    assert [len(share) for share in shares] == [4, 4]
    assert sorted(shares[0] + shares[1]) == list(range(8))
    for share in shares:
        assert share == sorted(share)


def test_snake_split_balances_token_cost_better_than_halves() -> None:
    """成本递减的批次序列，蛇形分配后两卡差值应小于直接对半切喵。"""
    costs = [100, 90, 80, 70, 60, 50, 40, 30]
    shares = _snake_split(list(range(8)), costs, 2)
    snake_gap = abs(
        sum(costs[index] for index in shares[0])
        - sum(costs[index] for index in shares[1])
    )
    half_gap = abs(sum(costs[:4]) - sum(costs[4:]))
    assert snake_gap < half_gap


def test_snake_split_is_deterministic_across_ranks() -> None:
    """同样的输入在任何进程里都要得到同样的分配结果喵。"""
    costs = [5, 4, 3, 2, 1, 6]
    first = _snake_split(list(range(6)), costs, 2)
    second = _snake_split(list(range(6)), costs, 2)
    assert first == second


def test_snake_split_rejects_uneven_step() -> None:
    """一步内批次数不能被卡数整除时必须报错，不能悄悄少分喵。"""
    with pytest.raises(ValueError):
        _snake_split([0, 1, 2], [1, 1, 1], 2)


def test_pad_batches_to_multiple_duplicates_last_batch_only() -> None:
    """补齐只允许复制最后一批，且补齐后长度是 per_step 的整数倍喵。"""
    padded, duplicated = _pad_batches_to_multiple([[0], [1], [2]], 2)
    assert duplicated == 1
    assert padded == [[0], [1], [2], [2]]


def test_pad_batches_keeps_multiple_untouched() -> None:
    """本来就整除时不得改动批次表喵。"""
    batches = [[0], [1], [2], [3]]
    padded, duplicated = _pad_batches_to_multiple(batches, 2)
    assert duplicated == 0
    assert padded == batches


def test_rows_tail_returns_shortest_slice_offset(tmp_path: Path) -> None:
    """tail 截取必须返回正确的全局起始下标，长度从尾部取喵。"""
    path = tmp_path / "prompts.jsonl"
    rows = [{"id": f"p{index}", "n_tokens": 100 - index} for index in range(10)]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    taken, offset = _rows(path, 3, "tail")
    assert offset == 7
    assert [row["id"] for row in taken] == ["p7", "p8", "p9"]
    head, head_offset = _rows(path, 3, "head")
    assert head_offset == 0
    assert [row["id"] for row in head] == ["p0", "p1", "p2"]


def test_rows_rejects_non_positive_limit(tmp_path: Path) -> None:
    """limit 为 0 或负数时报错，避免把训练集读成空喵。"""
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"id": "a", "n_tokens": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        _rows(path, 0)
    with pytest.raises(ValueError):
        _rows(path, -3)


def test_lora_state_roundtrip_restores_steps(tmp_path: Path) -> None:
    """保存后同一身份能读回步数与断点路径喵。"""
    model = torch.nn.Linear(4, 3, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    identity = _identity()
    _save_lora_state(tmp_path, identity, 7, model, optimizer, scheduler)
    steps, checkpoint = _load_lora_state(tmp_path, identity)
    assert steps == 7
    assert checkpoint is not None and checkpoint.is_file()
    assert (tmp_path / "checkpoint-7.pt").is_file()
    assert json.loads((tmp_path / "rank-0.json").read_text(encoding="utf-8"))[
        "completed_steps"
    ] == 7


def test_lora_state_identity_mismatch_starts_from_zero(tmp_path: Path) -> None:
    """身份不一致时应返回 0 且不抛错，避免作业一启动就死喵。"""
    model = torch.nn.Linear(4, 3, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    _save_lora_state(tmp_path, _identity("other"), 9, model, optimizer, scheduler)
    steps, checkpoint = _load_lora_state(tmp_path, _identity("mine"))
    assert steps == 0
    assert checkpoint is None


def test_lora_state_keeps_only_latest_checkpoint(tmp_path: Path) -> None:
    """多次保存只保留最新断点，避免数据集版本越滚越大喵。"""
    model = torch.nn.Linear(4, 3, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    identity = _identity()
    _save_lora_state(tmp_path, identity, 3, model, optimizer, scheduler)
    _save_lora_state(tmp_path, identity, 6, model, optimizer, scheduler)
    names = sorted(path.name for path in tmp_path.glob("checkpoint-*"))
    assert names == ["checkpoint-6.pt", "checkpoint-6.safetensors"]


def test_lora_state_missing_training_file_raises(tmp_path: Path) -> None:
    """身份一致但优化器文件丢了必须报错，不能静默从零开始喵。"""
    model = torch.nn.Linear(4, 3, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    identity = _identity()
    _save_lora_state(tmp_path, identity, 5, model, optimizer, scheduler)
    (tmp_path / "checkpoint-5.pt").unlink()
    with pytest.raises(FileNotFoundError):
        _load_lora_state(tmp_path, identity)
