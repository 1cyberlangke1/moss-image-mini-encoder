"""runtime.bin 环境包模块的契约测试喵。

覆盖:
- 定位唯一 bundle，缺失或多个都报错；
- 解包恢复目录、文件与执行位，并写完成标记；
- 已解包时复用，不删用户后续写入的文件；
- 拒绝 `..` 跳转与符号链接成员；
- 环境变量前置 PYTHONPATH、拼 LD_LIBRARY_PATH、保留既有值；
- 子进程退出码原样返回喵。
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

from moss_small_encoder.train.runtime_bundle import (
    READY_ENV_KEY,
    RUNTIME_BUNDLE_MAGIC,
    RUNTIME_BUNDLE_NAME,
    extract_runtime_bundle,
    find_runtime_bundle,
    manifest_versions,
    prepare_runtime,
    run_in_runtime,
    runtime_environment,
)


def _write_bundle(path: Path, members: list[tuple[str, bytes, int]]) -> Path:
    """按 magic + tar 流格式写一个假 bundle喵。

    输入: 目标路径与 `(成员名, 内容, 权限位)` 列表。
    输出: 写好的 bundle 路径。
    预期: 只构造测试用最小结构，不依赖真实 9.97GB 文件喵。
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w|") as archive:
        for name, data, mode in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            archive.addfile(info, io.BytesIO(data))
    path.write_bytes(RUNTIME_BUNDLE_MAGIC + buffer.getvalue())
    return path


def _minimal_members() -> list[tuple[str, bytes, int]]:
    """返回一份含 manifest、库文件与可执行文件的最小成员表喵。"""
    return [
        ("manifest.json", json.dumps({"probe": {"torch": "2.14.0"}}).encode(), 0o644),
        ("torch/lib/libtorch.so", b"fake-lib", 0o644),
        ("bin/ptxas", b"#!/bin/sh\n", 0o755),
    ]


def test_find_runtime_bundle_single(tmp_path: Path):
    target = tmp_path / "datasets" / "runtime" / RUNTIME_BUNDLE_NAME
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    assert find_runtime_bundle(tmp_path) == target


def test_find_runtime_bundle_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        find_runtime_bundle(tmp_path)


def test_find_runtime_bundle_multiple(tmp_path: Path):
    for index in range(2):
        target = tmp_path / f"d{index}" / RUNTIME_BUNDLE_NAME
        target.parent.mkdir(parents=True)
        target.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        find_runtime_bundle(tmp_path)


def test_extract_restores_files_and_exec_bit(tmp_path: Path):
    bundle = _write_bundle(tmp_path / RUNTIME_BUNDLE_NAME, _minimal_members())
    destination = tmp_path / "out"
    runtime = extract_runtime_bundle(bundle, destination)
    assert runtime == destination
    assert (destination / "torch" / "lib" / "libtorch.so").read_bytes() == b"fake-lib"
    if os.name != "nt":
        # Windows 没有 POSIX 执行位，只在类 Unix 上校验喵
        assert (destination / "bin" / "ptxas").stat().st_mode & 0o111
    assert (destination / ".extract-complete").is_file()
    assert manifest_versions(destination)["probe"]["torch"] == "2.14.0"


def test_extract_reuses_existing_directory(tmp_path: Path):
    bundle = _write_bundle(tmp_path / RUNTIME_BUNDLE_NAME, _minimal_members())
    destination = tmp_path / "out"
    extract_runtime_bundle(bundle, destination)
    marker = destination / "user-file.txt"
    marker.write_text("keep", encoding="utf-8")
    extract_runtime_bundle(bundle, destination)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_extract_rejects_parent_traversal(tmp_path: Path):
    bundle = _write_bundle(
        tmp_path / RUNTIME_BUNDLE_NAME, [("../evil.txt", b"x", 0o644)]
    )
    with pytest.raises(ValueError):
        extract_runtime_bundle(bundle, tmp_path / "out")


def test_extract_rejects_symlink_member(tmp_path: Path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w|") as archive:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        archive.addfile(info)
    bundle = tmp_path / RUNTIME_BUNDLE_NAME
    bundle.write_bytes(RUNTIME_BUNDLE_MAGIC + buffer.getvalue())
    with pytest.raises(RuntimeError):
        extract_runtime_bundle(bundle, tmp_path / "out")


def test_extract_rejects_wrong_magic(tmp_path: Path):
    bundle = tmp_path / RUNTIME_BUNDLE_NAME
    bundle.write_bytes(b"NOT-THE-MAGIC\n")
    with pytest.raises(RuntimeError):
        extract_runtime_bundle(bundle, tmp_path / "out")


def test_runtime_environment_prepends_paths(tmp_path: Path):
    runtime = tmp_path / "rt"
    for relative in (
        "torch/lib",
        "triton/backends/nvidia/lib",
        "nvidia/cuda_runtime/lib",
    ):
        (runtime / relative).mkdir(parents=True)
    environment = runtime_environment(
        runtime,
        base={"PYTHONPATH": "/prior", "LD_LIBRARY_PATH": "/prior-ld"},
    )
    parts = environment["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(runtime)
    assert parts[-1] == "/prior"
    libraries = environment["LD_LIBRARY_PATH"].split(os.pathsep)
    assert Path(libraries[0]) == runtime / "triton" / "backends" / "nvidia" / "lib"
    assert Path(libraries[1]) == runtime / "torch" / "lib"
    assert any(Path(path) == runtime / "nvidia" / "cuda_runtime" / "lib" for path in libraries)
    assert libraries[-1] == "/prior-ld"
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert READY_ENV_KEY not in environment


def test_runtime_environment_does_not_mutate_base(tmp_path: Path):
    base = {"PYTHONPATH": "/prior"}
    runtime_environment(tmp_path, base=base)
    assert base == {"PYTHONPATH": "/prior"}


def test_prepare_runtime_returns_env(tmp_path: Path):
    root = tmp_path / "input"
    bundle = root / "ds" / RUNTIME_BUNDLE_NAME
    bundle.parent.mkdir(parents=True)
    _write_bundle(bundle, _minimal_members())
    runtime, environment = prepare_runtime(root, tmp_path / "rt")
    assert (runtime / "manifest.json").is_file()
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == str(runtime)


def test_run_in_runtime_returns_exit_code(tmp_path: Path):
    code = run_in_runtime(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        environment=dict(
            PYTHONPATH=str(tmp_path),
            PATH="",
        ),
    )
    assert code == 3
