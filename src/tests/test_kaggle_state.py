"""断点集上传的容错契约喵。

覆盖:
- 上传失败只告警、返回 False，绝不把训练进程打死；
- 上传成功返回 True 并打印一行日志喵。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from moss_small_encoder.train.kaggle_state import (
    download_state_dataset,
    upload_state_dataset,
)


def _fake_kagglehub(monkeypatch: pytest.MonkeyPatch, upload) -> None:
    """把 `kagglehub` 换成只有 `dataset_upload` 的假模块喵。

    输入:
        monkeypatch: pytest 的替换夹具。
        upload: 假的 `dataset_upload` 实现。
    输出:
        无；`import kagglehub` 之后拿到的就是假模块喵。
    预期:
        真 `kagglehub` 会走网络，任何单测都不该碰喵。
    """
    module = types.ModuleType("kagglehub")
    module.dataset_upload = upload  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kagglehub", module)


def test_upload_state_dataset_swallows_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """401 这类镜像失败只能告警，返回 False喵。"""

    def boom(*args, **kwargs):
        raise RuntimeError("401 Client Error: Unauthorized")

    _fake_kagglehub(monkeypatch, boom)
    assert upload_state_dataset("alice/state", tmp_path, "step 3424", label="lora") is False


def test_upload_state_dataset_returns_true_on_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """正常上传返回 True喵。"""
    calls: list[tuple[str, str, str]] = []

    def ok(handle, path, version_notes=""):
        calls.append((handle, path, version_notes))

    _fake_kagglehub(monkeypatch, ok)
    assert upload_state_dataset("alice/state", tmp_path, "step 200", label="lora") is True
    assert calls == [("alice/state", str(tmp_path), "step 200")]


def test_download_state_dataset_prefers_datasets_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """新版挂载在 `input/datasets/<owner>/<slug>`，必须优先从挂载复制喵。"""

    def forbid(*args, **kwargs):
        raise AssertionError("有挂载时不该走 kagglehub 下载喵")

    _fake_kagglehub(monkeypatch, forbid)
    input_root = tmp_path / "input"
    mounted = input_root / "datasets" / "alice" / "state"
    mounted.mkdir(parents=True)
    (mounted / "rank-0.json").write_text("{}", encoding="utf-8")
    (mounted / "checkpoint-3424.safetensors").write_bytes(b"x" * 8)
    state_dir = tmp_path / "state"
    download_state_dataset(
        "alice/state", state_dir, input_root=input_root, label="lora"
    )
    assert (state_dir / "rank-0.json").is_file()
    assert (state_dir / "checkpoint-3424.safetensors").stat().st_size == 8


def test_download_state_dataset_keeps_legacy_flat_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """老挂载 `input/<slug>` 仍要兼容，别把历史断点弄丢喵。"""

    def forbid(*args, **kwargs):
        raise AssertionError("有挂载时不该走 kagglehub 下载喵")

    _fake_kagglehub(monkeypatch, forbid)
    input_root = tmp_path / "input"
    flat = input_root / "state"
    flat.mkdir(parents=True)
    (flat / "rank-0.json").write_text("{}", encoding="utf-8")
    state_dir = tmp_path / "state"
    download_state_dataset("alice/state", state_dir, input_root=input_root, label="lora")
    assert (state_dir / "rank-0.json").is_file()
