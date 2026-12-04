"""验证 Kaggle API Runtime 恢复与发布门禁喵。"""

from __future__ import annotations

import json
import io
import tarfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest


def _write_runtime_bundle(path: Path, executable: bool = True) -> None:
    """写出含 manifest 和 ptxas 的最小 Runtime bundle 喵。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        raw.write(b"MOSS-RUNTIME-TAR-1\n")
        with tarfile.open(fileobj=raw, mode="w") as archive:
            manifest = tarfile.TarInfo("manifest.json")
            manifest_data = b"{}\n"
            manifest.size = len(manifest_data)
            manifest.mode = 0o644
            archive.addfile(manifest, io.BytesIO(manifest_data))
            ptxas = tarfile.TarInfo("triton/backends/nvidia/bin/ptxas")
            ptxas_data = b"ptxas\n"
            ptxas.size = len(ptxas_data)
            ptxas.mode = 0o755 if executable else 0o644
            archive.addfile(ptxas, io.BytesIO(ptxas_data))


def test_download_uses_single_exact_artifact_query(
    tmp_path: Path,
) -> None:
    """精确路径必须单次返回唯一完整归档喵。"""
    from scripts.kaggle_teacher_cache import _download_runtime_via_api

    complete = tmp_path / "runtime-artifact" / "runtime.bin"
    _write_runtime_bundle(complete)
    minimum_bytes = complete.stat().st_size
    calls: list[dict] = []

    class FakeApi:
        """返回精确路径中的完整文件喵。"""

        def kernels_output(
            self,
            _builder: str,
            _path: str,
            file_pattern=None,
            force=False,
            quiet=True,
            page_token=None,
            page_size=20,
        ):
            """记录参数并返回唯一完整文件喵。"""
            calls.append(
                {
                    "file_pattern": file_pattern,
                    "force": force,
                    "quiet": quiet,
                    "page_token": page_token,
                    "page_size": page_size,
                }
            )
            return [str(complete)], ""

    result = _download_runtime_via_api(
        FakeApi(),
        "caller/builder/4",
        tmp_path / "download",
        minimum_bytes,
    )
    assert result == complete
    assert calls == [
        {
            "file_pattern": "runtime-artifact/runtime.bin",
            "force": False,
            "quiet": False,
            "page_token": None,
            "page_size": 20,
        }
    ]


def test_publish_dataset_version_requires_ready_and_exact_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上传后必须等待 ready，并核对 Dataset 中 runtime.bin 字节数喵。"""
    from scripts import kaggle_teacher_cache

    archive = tmp_path / "upload" / "runtime.bin"
    _write_runtime_bundle(archive)
    statuses = iter(
        [
            json.dumps({"status": "ready", "current_version_number": 1}),
            json.dumps(
                {"status": "processing", "current_version_number": 1}
            ),
            json.dumps({"status": "ready", "current_version_number": 2}),
        ]
    )
    versions: list[dict] = []

    class FakeApi:
        """模拟已有 Dataset 的新版本上传喵。"""

        def dataset_status(self, dataset: str, format: str):
            """返回 processing 后 ready 状态喵。"""
            assert dataset == "caller/runtime"
            assert format == "json"
            return next(statuses)

        def dataset_create_version(
            self,
            folder: str,
            version_notes: str,
            quiet: bool = False,
            convert_to_csv: bool = True,
            delete_old_versions: bool = False,
            dir_mode: str = "skip",
            ignore_patterns=None,
        ):
            """记录上传目录和参数喵。"""
            versions.append(
                {
                    "directory": folder,
                    "version_notes": version_notes,
                    "quiet": quiet,
                    "convert_to_csv": convert_to_csv,
                    "delete_old_versions": delete_old_versions,
                    "dir_mode": dir_mode,
                    "ignore_patterns": ignore_patterns,
                }
            )
            return SimpleNamespace(error="", ref="caller/runtime/2")

        def dataset_list_files(
            self,
            dataset: str,
            page_token=None,
            page_size: int = 20,
        ):
            """返回与本地归档大小完全一致的文件记录喵。"""
            assert dataset == "caller/runtime"
            assert page_size == 200
            return SimpleNamespace(
                error_message="",
                dataset_files=[
                    SimpleNamespace(
                        name="runtime.bin",
                        total_bytes=archive.stat().st_size,
                    )
                ]
            )

        def kernels_output(
            self,
            kernel: str,
            path: str,
            file_pattern=None,
            force=False,
            quiet=True,
            page_token=None,
            page_size=20,
        ):
            """预检只需要完整签名，发布测试不下载输出喵。"""
            raise AssertionError("发布测试不应下载 builder 输出")

    monkeypatch.setattr(kaggle_teacher_cache.time, "sleep", lambda _seconds: None)
    result = kaggle_teacher_cache._publish_runtime_via_api(
        FakeApi(),
        "caller/runtime",
        archive,
        "runtime-test",
    )
    assert result == {
        "handle": "caller/runtime",
        "status": "ready",
        "version": 2,
        "bytes": archive.stat().st_size,
    }
    assert versions[0]["directory"] == str(archive.parent)
    assert versions[0]["dir_mode"] == "skip"
    assert versions[0]["ignore_patterns"] == ["dataset-metadata.json"]


def test_publish_dataset_version_rejects_size_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset ready 但文件大小不符时不能报告成功喵。"""
    from scripts import kaggle_teacher_cache

    archive = tmp_path / "upload" / "runtime.bin"
    _write_runtime_bundle(archive)

    class FakeApi:
        """始终报告 ready 但文件大小错误喵。"""

        def __init__(self) -> None:
            """准备预检与上传后的两次状态响应喵。"""
            self.statuses = iter(
                [
                    json.dumps(
                        {"status": "ready", "current_version_number": 1}
                    ),
                    json.dumps(
                        {"status": "ready", "current_version_number": 2}
                    ),
                ]
            )

        def dataset_status(self, dataset: str, format: str):
            """返回 ready 状态喵。"""
            assert dataset == "caller/runtime"
            assert format == "json"
            return next(self.statuses)

        def dataset_create_version(
            self,
            folder: str,
            version_notes: str,
            quiet: bool = False,
            convert_to_csv: bool = True,
            delete_old_versions: bool = False,
            dir_mode: str = "skip",
            ignore_patterns=None,
        ):
            """返回成功的上传响应喵。"""
            assert folder
            assert version_notes
            assert quiet is False
            assert convert_to_csv is False
            assert delete_old_versions is False
            assert dir_mode == "skip"
            assert ignore_patterns == ["dataset-metadata.json"]
            return SimpleNamespace(error="", ref="caller/runtime/2")

        def dataset_list_files(
            self,
            dataset: str,
            page_token=None,
            page_size: int = 20,
        ):
            """返回错误字节数喵。"""
            assert dataset == "caller/runtime"
            assert page_size == 200
            return SimpleNamespace(
                error_message="",
                dataset_files=[
                    SimpleNamespace(name="runtime.bin", total_bytes=1)
                ]
            )

        def kernels_output(
            self,
            kernel: str,
            path: str,
            file_pattern=None,
            force=False,
            quiet=True,
            page_token=None,
            page_size=20,
        ):
            """预检只需要完整签名，发布测试不下载输出喵。"""
            raise AssertionError("发布测试不应下载 builder 输出")

    monkeypatch.setattr(kaggle_teacher_cache.time, "sleep", lambda _seconds: None)
    with pytest.raises(TimeoutError, match="未在时限内 ready"):
        kaggle_teacher_cache._publish_runtime_via_api(
            FakeApi(),
            "caller/runtime",
            archive,
            "runtime-test",
            ready_timeout_seconds=0,
        )


def test_runtime_publish_worker_uses_clean_api_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """主进程安装固定 API 后，必须清空 PYTHONPATH 再启动 worker喵。"""
    from scripts import kaggle_teacher_cache

    calls: list[tuple[list[str], dict]] = []

    def fake_run(command: list[str], **kwargs):
        """记录安装和 worker 子进程参数喵。"""
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(kaggle_teacher_cache.subprocess, "run", fake_run)
    result = kaggle_teacher_cache._publish_runtime_from_kernel(
        "caller",
        "caller/builder/4",
        tmp_path / "download",
    )

    assert result == "caller/moss-teacher-gpu-runtime-bf16"
    assert len(calls) == 2
    install_command, install_kwargs = calls[0]
    assert install_command[-1] == "kaggle==2.2.5"
    assert install_kwargs["check"] is True
    worker_command, worker_kwargs = calls[1]
    assert "--runtime-api-worker" in worker_command
    assert worker_command[worker_command.index("--builder") + 1] == (
        "caller/builder/4"
    )
    assert worker_kwargs["check"] is True
    assert worker_kwargs["env"]["PYTHONPATH"] == ""
    assert Path(worker_kwargs["cwd"]) == tmp_path / "download"


def test_staged_cache_builder_keeps_runtime_api_worker_self_contained(
    tmp_path: Path,
) -> None:
    """CPU Kernel 的唯一脚本必须包含内部 API worker 入口喵。"""
    from scripts.kaggle_teacher_cache import kernel_metadata, stage_kernel

    source = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_teacher_cache.py"
    stage_kernel(
        tmp_path,
        source,
        kernel_metadata("caller"),
        {"account": "caller"},
    )
    staged = (tmp_path / "kaggle_teacher_cache.py").read_text(encoding="utf-8")
    assert "--runtime-api-worker" in staged
    assert "_download_runtime_via_api" in staged


def test_publish_mode_does_not_mount_builder_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API 发布模式不得把 9GB builder 输出放进 kernel_sources喵。"""
    from scripts import kaggle_teacher_cache
    import importlib

    class FakeApi:
        """只提供 dry-run 所需的认证和用户名喵。"""

        CONFIG_NAME_USER = "username"

        def authenticate(self) -> None:
            """跳过真实认证喵。"""

        def get_config_value(self, _name: str) -> str:
            """返回固定账号名喵。"""
            return "caller"

    kaggle_api_module = importlib.import_module(
        "kaggle.api.kaggle_api_extended"
    )
    monkeypatch.setattr(kaggle_api_module, "KaggleApi", FakeApi)
    output = io.StringIO()
    with redirect_stdout(output):
        assert kaggle_teacher_cache.launch(
            dry_run=True,
            publish_runtime_archive_kernel="caller/builder/4",
            reuse_model=True,
        ) == 0
    metadata = json.loads(output.getvalue())
    assert metadata["kernel_sources"] == []
