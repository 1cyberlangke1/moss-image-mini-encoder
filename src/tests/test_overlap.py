"""两段切分与单线程流水的纯逻辑测试喵。

这里不建真模型：切点计算、批顺序、进度回调都能用假函数在 CPU 上验完喵。
"""

from __future__ import annotations

import types

import pytest
import torch

from scripts.overlap import (
    build_stages,
    run_pipeline,
    run_synchronized,
    stage_boundary,
)


def test_stage_boundary_balances_two_segments() -> None:
    """切点应让较重那一段尽量轻喵。"""
    assert stage_boundary([2.0, 1.0, 1.0]) == 1
    assert stage_boundary([1.0, 1.0, 1.0]) == 1
    assert stage_boundary([1.0, 1.0, 5.0]) == 2

    for costs in ([3.0, 2.0, 4.0, 1.0], [1.0, 1.0, 1.0, 1.0, 9.0], [9.0, 1.0]):
        split = stage_boundary(costs)
        worst = max(sum(costs[:split]), sum(costs[split:]))
        others = [
            max(sum(costs[:index]), sum(costs[index:]))
            for index in range(1, len(costs))
        ]
        assert worst == min(others)


def test_stage_boundary_rejects_single_layer() -> None:
    """层数不足两段时抛 ValueError喵。"""
    with pytest.raises(ValueError):
        stage_boundary([1.0])


def test_run_pipeline_keeps_input_order_and_reports_progress() -> None:
    """输出顺序等于输入顺序，进度回调每批一次喵。"""
    calls: list[tuple[int, float]] = []
    outputs = run_pipeline(
        [1, 2, 3],
        stage0=lambda value: value * 2,
        stage1=lambda value: value + 1,
        progress=lambda done, elapsed: calls.append((done, elapsed)),
    )
    assert outputs == [3, 5, 7]
    assert [done for done, _ in calls] == [1, 2, 3]


def test_run_synchronized_returns_cpu_tensors_in_order() -> None:
    """逐批同步路径把每批结果转成 CPU 张量并按输入顺序返回喵。"""
    outputs = run_synchronized(
        [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
        stage0=lambda value: value * 10,
        stage1=lambda value: value + 1,
    )
    assert all(output.device.type == "cpu" for output in outputs)
    assert [output.tolist() for output in outputs] == [[11.0, 21.0], [31.0, 41.0]]


def test_build_stages_rejects_out_of_range_split() -> None:
    """切点越界时应在搬权重之前就报错喵。"""
    model = types.SimpleNamespace(layers=[object()])
    with pytest.raises(ValueError):
        build_stages(model, 1, "cpu", "cpu")
