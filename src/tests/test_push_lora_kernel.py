"""LoRA Kernel 推送脚本的参数契约喵。

覆盖:
- `--state-dataset` 透传成跨会话断点参数；
- `--projection` 指向调用方给的适配器；
- 扫描计划只改批预算、逐档对应条数上限；
- 模板里带 runtime 环境重跑逻辑喵。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from push_lora_kernel import (
    RUNNER_TEMPLATE,
    _dataset_sources,
    _parse_args,
    _sweep_plan,
    _train_args,
)


def _base(extra: list[str] | None = None) -> list[str]:
    """构造必填参数列表喵。"""
    argv = [
        "--student", "Qwen/Qwen3.5-0.8B",
        "--taps", "0,-2,-4,-6,-8,-12",
        "--d-in", "6144",
        "--d-out", "4096",
    ]
    return argv + list(extra or [])


def test_train_args_carry_state_dataset_and_projection():
    args = _parse_args(
        _base(
            [
                "--projection", "/kaggle/input/models/alice/proj/1/projection.safetensors",
                "--state-dataset", "alice/lora-state",
                "--state-upload-every", "4",
                "--max-steps", "1200",
            ]
        )
    )
    argv = _train_args(args)
    assert argv[argv.index("--state-dataset") + 1] == "alice/lora-state"
    assert argv[argv.index("--state-upload-every") + 1] == "4"
    assert argv[argv.index("--max-steps") + 1] == "1200"


def test_train_args_omit_state_dataset_when_absent():
    argv = _train_args(_parse_args(_base()))
    assert "--state-dataset" not in argv
    assert "--max-steps" not in argv


def test_parse_args_rejects_non_positive_dims():
    with pytest.raises(SystemExit):
        _parse_args(
            ["--student", "x", "--taps", "0", "--d-in", "0", "--d-out", "4096"]
        )


def test_sweep_plan_pairs_batch_tokens_with_prompt_caps():
    args = _parse_args(
        _base(
            [
                "--sweep-batch-tokens", "2048,4096,8192",
                "--sweep-max-prompts", "64,128,192",
                "--sweep-steps", "6",
                "--grad-accum", "1",
            ]
        )
    )
    plan = _sweep_plan(args)
    assert [item["batch_tokens"] for item in plan] == [2048, 4096, 8192]
    assert [item["max_batch_prompts"] for item in plan] == [64, 128, 192]
    assert {item["max_steps"] for item in plan} == {6}
    assert {item["grad_accum"] for item in plan} == {1}


def test_sweep_plan_empty_without_sweep_flag():
    assert _sweep_plan(_parse_args(_base())) == []


def test_dataset_sources_append_extra_datasets():
    """额外数据集必须挂在固定三件套之后，否则投影根本进不到 Kernel喵。"""
    sources = _dataset_sources("alice", ["alice/qwen08-proj-full-out"])
    assert sources[0] == "alice/moss-corpus"
    assert sources[-1] == "alice/qwen08-proj-full-out"
    assert len(sources) == 16


def test_dataset_sources_dedupe_repeated_extra():
    """重复挂同一个数据集会被 Kaggle 拒，必须先去重喵。"""
    sources = _dataset_sources("alice", ["alice/moss-corpus", "alice/extra"])
    assert sources.count("alice/moss-corpus") == 1
    assert sources.count("alice/extra") == 1
    assert len(sources) == 16


def test_dataset_sources_attach_state_dataset():
    """断点集必须挂进 `dataset_sources` 才有写权限，否则 Kernel 内上传 401喵。"""
    sources = _dataset_sources("alice", [], state="alice/lora-state")
    assert "alice/lora-state" in sources
    assert sources[-1] == "alice/lora-state"
    assert len(sources) == 16


def test_dataset_sources_attach_runtime_dataset():
    """环境数据集同样要挂进 sources，顺序在断点集之后喵。"""
    sources = _dataset_sources(
        "alice", [], state="alice/lora-state", runtime="alice/runtime-set"
    )
    assert sources[-2:] == ["alice/lora-state", "alice/runtime-set"]


def test_runner_template_bootstraps_runtime_environment():
    assert "RUNTIME_DATASET = {runtime_dataset!r}" in RUNNER_TEMPLATE
    assert "MOSS_RUNTIME_READY" in RUNNER_TEMPLATE
    assert "def _bootstrap_runtime()" in RUNNER_TEMPLATE
    assert "prepare_runtime(destination=" in RUNNER_TEMPLATE
