"""Kaggle runtime.bin 环境包：定位、解包与子进程环境构造喵。

`runtime.bin` 的格式是「固定 magic 头部 + 顺序 tar 流」，tar 根就是一份完整
site-packages 树（含 manifest.json 记录 torch / transformers / vllm 等版本）。
这些依赖必须整体使用：训练脚本要跑在这份 torch 上，才拿得到
`causal_conv1d` 与 `flash-linear-attention` 的融合 kernel喵。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

RUNTIME_BUNDLE_NAME = "runtime.bin"
RUNTIME_BUNDLE_MAGIC = b"MOSS-RUNTIME-TAR-1\n"
DEFAULT_DESTINATION = Path("/kaggle/tmp/moss-runtime")
READY_ENV_KEY = "MOSS_RUNTIME_READY"


def find_runtime_bundle(root: str | Path = "/kaggle/input") -> Path:
    """在挂载根目录下定位唯一的 `runtime.bin`喵。

    输入:
        root: 挂载根目录，通常是 `/kaggle/input`。
    输出:
        唯一的 `runtime.bin` 路径。
    预期:
        一个都没有时抛 `FileNotFoundError`，多于一个时抛 `RuntimeError`；
        绝不在多个候选里挑一个继续跑喵。
    """
    matches = sorted(Path(root).rglob(RUNTIME_BUNDLE_NAME))
    if not matches:
        raise FileNotFoundError(f"{root} 下没有 {RUNTIME_BUNDLE_NAME}喵")
    if len(matches) > 1:
        raise RuntimeError(
            f"{root} 下有 {len(matches)} 个 {RUNTIME_BUNDLE_NAME}，无法确定用哪份喵"
        )
    return matches[0]


def extract_runtime_bundle(
    bundle: str | Path,
    destination: str | Path | None = None,
    *,
    report_seconds: float = 10.0,
) -> Path:
    """把 `runtime.bin` 的 tar 流解开成本地 site-packages 目录喵。

    输入:
        bundle: `runtime.bin` 路径。
        destination: 解包目标目录；默认 `/kaggle/tmp/moss-runtime`。
        report_seconds: 进度输出的最大间隔秒数。
    输出:
        含 `manifest.json` 的解包目录。
    预期:
        只顺序读一遍流；拒绝绝对路径、`..` 跳转、符号链接、硬链接与非普通文件；
        执行位按 tar 成员恢复；完成标记存在时直接复用，不重复解包喵。
    """
    bundle = Path(bundle)
    destination = Path(destination or DEFAULT_DESTINATION)
    complete = destination / ".extract-complete"
    if complete.is_file() and (destination / "manifest.json").is_file():
        print(f"[runtime] 复用已解包环境 {destination}喵", flush=True)
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    last_report = started
    files = 0
    written = 0
    with bundle.open("rb") as raw:
        magic = raw.read(len(RUNTIME_BUNDLE_MAGIC))
        if magic != RUNTIME_BUNDLE_MAGIC:
            raise RuntimeError(f"{bundle} 缺少 runtime.bin 固定头部喵")
        print(f"[runtime] 解包 {bundle} -> {destination}喵", flush=True)
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (
                    not member.name
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or "\\" in member.name
                ):
                    raise ValueError(f"runtime.bin 含非法成员路径 {member.name!r}喵")
                target = destination / relative
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if member.issym() or member.islnk():
                    raise RuntimeError(f"runtime.bin 含链接成员 {member.name}喵")
                if not member.isfile():
                    raise RuntimeError(
                        f"runtime.bin 含非普通文件成员 {member.name}喵"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"读不到成员 {member.name}喵")
                with source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                written += target.stat().st_size
                if member.mode & 0o111:
                    target.chmod(member.mode & 0o777)
                files += 1
                now = time.monotonic()
                if now - last_report >= report_seconds:
                    last_report = now
                    print(
                        f"[runtime] 已解 {files} 个文件 / {written / 2**30:.2f}GiB喵",
                        flush=True,
                    )
    if not (destination / "manifest.json").is_file():
        raise RuntimeError("runtime.bin 解包后缺少 manifest.json喵")
    complete.write_text(str(time.time()), encoding="utf-8")
    print(
        f"[runtime] 解包完成 {files} 个文件 / {written / 2**30:.2f}GiB / "
        f"{time.monotonic() - started:.1f}s喵",
        flush=True,
    )
    return destination


def runtime_environment(
    runtime_dir: str | Path,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """构造让子进程从解包目录加载依赖的环境变量喵。

    输入:
        runtime_dir: `extract_runtime_bundle` 返回的目录。
        base: 基础环境；默认取当前 `os.environ`。
    输出:
        新的环境字典：`PYTHONPATH` 前置解包目录，`LD_LIBRARY_PATH` 追加
        triton / torch / nvidia 的动态库目录，并关闭用户 site-packages。
    预期:
        原 `PYTHONPATH` 与 `LD_LIBRARY_PATH` 保留在后，不覆盖调用方设置喵。
    """
    runtime_dir = Path(runtime_dir)
    environment = dict(os.environ if base is None else base)
    prior_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(runtime_dir)
        if not prior_pythonpath
        else str(runtime_dir) + os.pathsep + prior_pythonpath
    )
    libraries: list[str] = []
    triton_lib = runtime_dir / "triton" / "backends" / "nvidia" / "lib"
    if triton_lib.is_dir():
        libraries.append(str(triton_lib))
    torch_lib = runtime_dir / "torch" / "lib"
    if torch_lib.is_dir():
        libraries.append(str(torch_lib))
    libraries.extend(
        str(path)
        for path in sorted((runtime_dir / "nvidia").glob("*/lib"))
        if path.is_dir()
    )
    prior_ld = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        libraries + ([prior_ld] if prior_ld else [])
    )
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def prepare_runtime(
    root: str | Path = "/kaggle/input",
    destination: str | Path | None = None,
) -> tuple[Path, dict[str, str]]:
    """一步完成定位、解包与环境构造喵。

    输入:
        root: 挂载根目录。
        destination: 解包目标目录。
    输出:
        `(解包目录, 环境字典)`。
    预期:
        供 Kernel 入口在导入 torch 之前调用，之后用 `run_in_runtime` 起子进程喵。
    """
    bundle = find_runtime_bundle(root)
    runtime_dir = extract_runtime_bundle(bundle, destination)
    return runtime_dir, runtime_environment(runtime_dir)


def manifest_versions(runtime_dir: str | Path) -> dict:
    """读取解包目录里 manifest 记录的版本与探针信息喵。

    输入: `extract_runtime_bundle` 返回的目录。
    输出: manifest 字典；缺文件时抛 `FileNotFoundError`。
    预期: 只做读取，用来在日志里打印实际生效的 torch/transformers 版本喵。
    """
    manifest = Path(runtime_dir) / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} 不存在喵")
    return json.loads(manifest.read_text(encoding="utf-8"))


def run_in_runtime(
    command: Sequence[str],
    environment: Mapping[str, str],
    cwd: str | Path | None = None,
) -> int:
    """在给定环境里跑子进程喵。

    输入:
        command: 子进程命令，逐项字符串。
        environment: `runtime_environment` 构造的环境。
        cwd: 工作目录；None 表示继承。
    输出: 子进程退出码。
    预期:
        只透传环境，不改命令；torch 必须在这层解释器里第一次加载喵。
    """
    argv = [str(item) for item in command]
    print("[runtime] $", " ".join(argv), flush=True)
    return subprocess.run(
        argv,
        env=dict(environment),
        cwd=None if cwd is None else str(cwd),
        check=False,
    ).returncode
