"""`_publish_runtime_via_api` 的 HTTPError 重试契约测试喵。

事故：模块顶层没有导入 `HTTPError`（只在 `_publish_model` 函数内局部导入），
轮询 Dataset ready 时任何一次 HTTP 4xx/5xx 都会在 `except HTTPError` 处
抛 `NameError`，把「403/404 视为瞬态、其余重抛」的重试逻辑打死喵。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from requests.exceptions import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import kaggle_teacher_cache  # noqa: E402


class _FakeApi:
    """签名与真 KaggleApi 完全一致的假 api，骗过 `_runtime_api_preflight` 喵。"""

    def dataset_create_version(
        self,
        folder,
        version_notes,
        quiet,
        convert_to_csv,
        delete_old_versions=False,
        dir_mode="skip",
        ignore_patterns=(),
    ):
        return types.SimpleNamespace(error="", ref="1")

    def kernels_output(self, kernel, path, file_pattern, force, quiet, page_token, page_size):
        raise AssertionError("preflight 不应调用 kernels_output 喵")

    def dataset_status(self, dataset, format):
        raise AssertionError("preflight 不应调用 dataset_status 喵")

    def dataset_list_files(self, dataset, page_token, page_size):
        raise AssertionError("preflight 不应调用 dataset_list_files 喵")


class _FlakyStatus:
    """第一次调用返回 ready（喂给 preflight），之后按码抛 HTTPError 喵。"""

    def __init__(self, code: int) -> None:
        self.code = code
        self.calls = 0

    def __call__(self, api, handle: str) -> dict:
        self.calls += 1
        if self.calls == 1:
            return {"status": "ready", "current_version_number": 1}
        raise HTTPError(
            f"HTTP {self.code}",
            response=types.SimpleNamespace(status_code=self.code),
        )


def _make_archive(tmp_path: Path) -> Path:
    """上传目录里只允许有 archive 本身，其余文件会被函数拒绝喵。"""
    directory = tmp_path / "upload"
    directory.mkdir()
    archive = directory / "runtime.bin"
    archive.write_bytes(b"payload")
    return archive


def test_http_404_is_transient_and_times_out(tmp_path, monkeypatch):
    """404 视为瞬态：被吞掉后走到 deadline，抛 TimeoutError 而不是 NameError 喵。"""

    flaky = _FlakyStatus(404)
    monkeypatch.setattr(kaggle_teacher_cache, "_runtime_api_status", flaky)
    with pytest.raises(TimeoutError):
        kaggle_teacher_cache._publish_runtime_via_api(
            _FakeApi(),
            "user/runtime-dataset",
            _make_archive(tmp_path),
            "v-test",
            ready_timeout_seconds=0,
            poll_seconds=1,
        )
    assert flaky.calls >= 2, "404 后必须重试而不是放弃喵"


def test_http_500_is_reraised(tmp_path, monkeypatch):
    """非瞬态码必须原样重抛 HTTPError，同样不能变成 NameError 喵。"""

    monkeypatch.setattr(kaggle_teacher_cache, "_runtime_api_status", _FlakyStatus(500))
    with pytest.raises(HTTPError):
        kaggle_teacher_cache._publish_runtime_via_api(
            _FakeApi(),
            "user/runtime-dataset",
            _make_archive(tmp_path),
            "v-test",
            ready_timeout_seconds=5,
            poll_seconds=1,
        )
