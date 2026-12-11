"""构建自有 Kaggle 教师运行时与模型缓存 Dataset喵。

输入: Kaggle CPU Kernel、固定 revision 的 Qwen/Qwen3.5-9B、PyPI喵。
输出: 账号下两个私有 Dataset，分别保存完整 Python 运行时与模型快照喵。
预期: 只在缓存过期时联网构建一次；GPU 教师运行时禁止下载依赖或权重喵。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Sequence

from requests.exceptions import HTTPError

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
RUNTIME_CACHE_SLUG = "moss-teacher-gpu-runtime-bf16"
MODEL_SLUG = "qwen3-5-9b-bf16"
MODEL_FRAMEWORK = "Transformers"
MODEL_INSTANCE = "default"
BUILDER_SLUG = "moss-teacher-cache-builder"
RUNTIME_FORMAT = "potatoforge_teacher_runtime_cache_v1"
MODEL_CACHE_FORMAT = "potatoforge_teacher_model_cache_v1"
KAGGLE_API_VERSION = "2.2.5"
GPU_RUNTIME_PTXAS = "triton/backends/nvidia/bin/ptxas"
RUNTIME_BUNDLE_NAME = "runtime.bin"
RUNTIME_BUNDLE_MAGIC = b"MOSS-RUNTIME-TAR-1\n"
# 教师特征约 164.166 GiB；把 runtime 限制在 22 GiB 后，
# 与 45.9 MB 语料合计仍低于 200 GB，给分片元数据留出余量喵。
MAX_RUNTIME_BYTES = 22 * 1024**3
PACKAGES = (
    "torch==2.14.0",
    "torchvision==0.29.0",
    "transformers==5.21.0",
    "accelerate==1.15.0",
    "huggingface-hub==2.3.0",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "vllm==0.34.0",
    "flash-linear-attention==0.6.0",
    "fla-core==0.6.0",
    "einops>=0.8",
)
CUDA_TOOLCHAIN_PACKAGES = (
    "nvidia-cuda-nvcc==13.0.88",
    "nvidia-nvvm==13.0.88",
    "nvidia-cuda-crt==13.0.88",
    "nvidia-cuda-cccl==13.0.85",
    "nvidia-cuda-runtime==13.0.96",
    # 小型 nvcc 分发不包含 cuobjdump，单独固定一个只读检查器喵。
    "nvidia-cuda-cuobjdump==13.2.51",
)
CUDA_EXTENSION_PACKAGES = ("causal-conv1d==1.7.0",)

RUNTIME_CONFIG_JSON = "{}"


def _sha256(path: Path) -> str:
    """流式计算文件 SHA256，避免一次性读入大文件喵。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_bytes(directory: Path) -> int:
    """统计目录普通文件总字节数喵。"""
    return sum(
        path.stat().st_size
        for path in Path(directory).rglob("*")
        if path.is_file()
    )


def runtime_install_command(site_packages: Path) -> list[str]:
    """返回完整、自洽的 GPU 运行时安装命令喵。"""
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--progress-bar",
        "off",
        "--no-cache-dir",
        "--target",
        str(site_packages),
        *PACKAGES,
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu130",
    ]


def runtime_toolchain_install_command(site_packages: Path) -> list[str]:
    """返回把 runtime CUDA 工具链固定到 13.0 的安装命令喵。

    输入: pip `--target` 目录喵。
    输出: 覆盖 nvcc、NVVM、CRT、CCCL 和运行时头文件的参数喵。
    预期: 与 torch 2.14+cu130 使用同一 CUDA 13.0 ABI喵。
    """
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--progress-bar",
        "off",
        "--no-cache-dir",
        "--no-deps",
        "--upgrade",
        "--target",
        str(site_packages),
        *CUDA_TOOLCHAIN_PACKAGES,
    ]


def runtime_extension_download_command(download_directory: Path) -> list[str]:
    """返回下载 causal-conv1d 源码分发的命令喵。

    输入: 保存 sdist 的目录喵。
    输出: pip download 参数，固定版本且禁止二进制替代喵。
    预期: setup.py 可在构建前被改写，避免上游硬编码多架构喵。
    """
    return [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--no-deps",
        "--no-cache-dir",
        "--no-build-isolation",
        "--no-binary=:all:",
        "--dest",
        str(download_directory),
        *CUDA_EXTENSION_PACKAGES,
    ]


def patch_causal_conv1d_setup(setup_source: str) -> str:
    """把 causal-conv1d 固定架构块改成仅编译 T4 的 SM75喵。

    输入: causal-conv1d 1.7.0 的 setup.py 文本喵。
    输出: 删除 SM80 到 SM121 追加块后的文本喵。
    预期: 只留下 ``arch=compute_75,code=sm_75``，其余架构直接失败喵。
    """
    lines = setup_source.splitlines(keepends=True)
    architecture_75 = 'cc_flag.append("arch=compute_75,code=sm_75")'
    architecture_121 = 'cc_flag.append("arch=compute_121,code=sm_121")'
    starts = [index for index, line in enumerate(lines) if architecture_75 in line]
    ends = [index for index, line in enumerate(lines) if architecture_121 in line]
    if len(starts) != 1 or len(ends) != 1:
        raise RuntimeError("causal_conv1d setup.py 的架构块结构不匹配喵")
    start = starts[0]
    end = ends[0]
    if end <= start:
        raise RuntimeError("causal_conv1d setup.py 的架构顺序不正确喵")
    patched = "".join(lines[: start + 1] + lines[end + 1 :])
    architectures = set(
        re.findall(r"arch=compute_(\d+),code=sm_(\d+)", patched)
    )
    if architectures != {("75", "75")}:
        raise RuntimeError(
            f"causal_conv1d 架构补丁结果不正确：{sorted(architectures)}喵"
        )
    return patched


def prepare_causal_conv1d_source(
    work_root: Path,
    environment: dict[str, str],
) -> Path:
    """下载并改写 causal-conv1d sdist，返回可安装的源码目录喵。

    输入:
        work_root: 构建会话临时目录喵。
        environment: 指向 runtime Torch 与 CUDA 工具链的子进程环境喵。
    输出: 只保留 SM75 gencode 的源码根目录喵。
    预期: 固定到 `causal-conv1d==1.7.0`，结构变化或架构残留都会失败喵。
    """
    work_root = Path(work_root)
    download_directory = work_root / "causal-conv1d-download"
    source_directory = work_root / "causal-conv1d-source"
    for directory in (download_directory, source_directory):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    subprocess.run(
        runtime_extension_download_command(download_directory),
        check=True,
        env=environment,
    )
    archives = sorted(download_directory.glob("causal_conv1d-1.7.0.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(
            f"预期一个 causal_conv1d 1.7.0 sdist，实际 {len(archives)} 个喵"
        )
    with tarfile.open(archives[0], mode="r:gz") as archive:
        source_root = source_directory.resolve()
        for member in archive.getmembers():
            target = (source_directory / member.name).resolve()
            if not target.is_relative_to(source_root):
                raise RuntimeError(f"sdist 包含越界路径：{member.name}喵")
        archive.extractall(source_directory)
    setups = sorted(source_directory.glob("causal_conv1d-1.7.0/setup.py"))
    if len(setups) != 1:
        raise RuntimeError(
            f"预期一个 causal_conv1d setup.py，实际 {len(setups)} 个喵"
        )
    setup_path = setups[0]
    setup_path.write_text(
        patch_causal_conv1d_setup(setup_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    return setup_path.parent


def runtime_extension_install_command(
    site_packages: Path,
    source_directory: Path | None = None,
) -> list[str]:
    """返回使用 runtime 内 Torch/CUDA 构建 CUDA 扩展的命令喵。

    输入: pip `--target` 目录和可选的已补丁源码目录喵。
    输出: 禁止隔离和依赖改写的 causal-conv1d 安装参数喵。
    预期: 构建器通过 PYTHONPATH 与 CUDA_HOME 使用 runtime 自己的
          torch 2.14、CUDA 13.0 和 nvcc，避免混入宿主机的 PyTorch喵。
    """
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-vvv",
        "--progress-bar",
        "off",
        "--no-cache-dir",
        "--no-build-isolation",
        "--no-deps",
        "--target",
        str(site_packages),
        *(
            (str(source_directory),)
            if source_directory is not None
            else CUDA_EXTENSION_PACKAGES
        ),
    ]


def validate_causal_conv1d_architectures(
    site_packages: Path,
    cuda_toolchain_directory: Path,
) -> tuple[str, ...]:
    """检查编译后的 causal_conv1d_cuda 只含 SM75 设备代码喵。

    输入:
        site_packages: 已安装扩展的 runtime 目录喵。
        cuda_toolchain_directory: 含 cuobjdump 的固定 CUDA 工具链喵。
    输出: 解码出的 CUDA 架构编号喵。
    预期: 扩展缺失、工具缺失或出现 75 以外架构时立即失败喵。
    """
    extensions = sorted(Path(site_packages).glob("causal_conv1d_cuda*.so"))
    if len(extensions) != 1:
        raise RuntimeError(
            f"预期一个 causal_conv1d_cuda 扩展，实际 {len(extensions)} 个喵"
        )
    cuobjdump = (
        Path(cuda_toolchain_directory)
        / "nvidia"
        / "cu13"
        / "bin"
        / "cuobjdump"
    )
    if not cuobjdump.is_file():
        raise FileNotFoundError(f"CUDA 工具链缺少 cuobjdump：{cuobjdump}喵")
    result = subprocess.run(
        [str(cuobjdump), "--list-elf", str(extensions[0])],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode != 0:
        raise RuntimeError(
            f"cuobjdump 检查 causal_conv1d 失败：{output[-2000:]}喵"
        )
    architectures = tuple(
        sorted(set(re.findall(r"\b(?:sm|compute)_(\d+)\b", output)))
    )
    if architectures != ("75",):
        raise RuntimeError(
            f"causal_conv1d 扩展架构={architectures}，预期仅 ('75',)喵"
        )
    return architectures


def runtime_extension_environment(
    site_packages: Path,
    cuda_toolchain_directory: Path | None = None,
) -> dict[str, str]:
    """返回 CUDA 扩展编译环境，固定使用目标 runtime 里的工具链喵。

    输入:
        site_packages: 已安装 torch 与 NVIDIA 运行库的 runtime 目录喵。
        cuda_toolchain_directory: 独立安装 CUDA 13.0 编译器的目录喵。
    输出: 设置 PYTHONPATH、CUDA_HOME、PATH 和动态库路径的环境变量副本喵。
    预期: 编译器目录覆盖 nvcc 与头文件，动态库优先从 runtime 加载，
          避免工具链安装改写 CuDNN 等运行依赖，并面向 T4 的 SM75 编译喵。
    """
    site_packages = Path(site_packages)
    toolchain_directory = (
        site_packages
        if cuda_toolchain_directory is None
        else Path(cuda_toolchain_directory)
    )
    cuda_home = toolchain_directory / "nvidia" / "cu13"
    nvcc = cuda_home / "bin" / "nvcc"
    if not nvcc.is_file():
        raise FileNotFoundError(
            f"runtime 缺少 CUDA 13 编译器：{nvcc}喵"
        )
    for executable_directory in (
        cuda_home / "bin",
        cuda_home / "nvvm" / "bin",
    ):
        if not executable_directory.is_dir():
            continue
        for executable in executable_directory.iterdir():
            if executable.is_file():
                executable.chmod(executable.stat().st_mode | 0o111)
    cuda_library_directory = cuda_home / "lib"
    versioned_cudart = cuda_library_directory / "libcudart.so.13"
    linker_cudart = cuda_library_directory / "libcudart.so"
    if (
        versioned_cudart.is_file()
        and not linker_cudart.exists()
    ):
        linker_cudart.symlink_to(versioned_cudart.name)
    environment = os.environ.copy()
    prior_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(site_packages)
        if not prior_pythonpath
        else str(site_packages) + os.pathsep + prior_pythonpath
    )
    environment["CUDA_HOME"] = str(cuda_home)
    environment["PATH"] = (
        str(cuda_home / "bin") + os.pathsep + environment.get("PATH", "")
    )
    toolchain_library_paths = [
        str(path)
        for path in sorted((toolchain_directory / "nvidia").glob("*/lib"))
        if path.is_dir()
    ]
    runtime_library_paths = [
        str(path)
        for path in sorted((site_packages / "nvidia").glob("*/lib"))
        if path.is_dir()
    ]
    torch_lib = site_packages / "torch" / "lib"
    library_paths = [
        *([str(torch_lib)] if torch_lib.is_dir() else []),
        *toolchain_library_paths,
        *runtime_library_paths,
    ]
    prior_library_path = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        library_paths
        + ([prior_library_path] if prior_library_path else [])
    )
    environment["MAX_JOBS"] = "4"
    environment["TORCH_CUDA_ARCH_LIST"] = "7.5"
    return environment


def _runtime_probe_source() -> str:
    """返回独立进程运行时指纹探针源码喵。"""
    return r"""
import importlib.metadata
import json
import torch
import torchvision
import causal_conv1d
import causal_conv1d_cuda
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

def _distribution_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

print("RUNTIME_BOOTSTRAP=" + json.dumps({
    name: _distribution_version(name)
    for name in ("torch", "torchvision", "transformers", "torchcodec")
}, sort_keys=True))

import vllm
from vllm import LLM, PoolingParams
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

print("RUNTIME_PROBE=" + json.dumps({
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "vllm": importlib.metadata.version("vllm"),
    "transformers": importlib.metadata.version("transformers"),
    "causal_conv1d": importlib.metadata.version("causal_conv1d"),
    "causal_conv1d_cuda": causal_conv1d_cuda.__file__,
    "causal_conv1d_fn": causal_conv1d_fn.__name__,
    "causal_conv1d_update": causal_conv1d_update.__name__,
    "cuda": torch.version.cuda,
    "qwen_text_model": Qwen3_5TextModel.__name__,
    "vllm_llm": LLM.__name__,
    "vllm_pooling_params": PoolingParams.__name__,
}, sort_keys=True))
"""


def validate_model_snapshot(directory: Path) -> dict:
    """校验模型 revision 所需的配置、分片清单与 tokenizer 指纹喵。"""
    config_path = directory / "config.json"
    tokenizer_path = directory / "tokenizer.json"
    index_path = directory / "model.safetensors.index.json"
    for path in (config_path, tokenizer_path, index_path):
        if not path.is_file():
            raise FileNotFoundError(f"模型快照缺少 {path.name}喵")
    tokenizer_hash = _sha256(tokenizer_path)
    if tokenizer_hash != TOKENIZER_SHA256:
        raise RuntimeError(
            f"tokenizer.json SHA256={tokenizer_hash}，"
            f"预期 {TOKENIZER_SHA256}喵"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_5":
        raise RuntimeError(f"模型 config type 不正确：{config.get('model_type')}喵")
    text_config = config.get("text_config") or {}
    if text_config.get("dtype") != "bfloat16":
        raise RuntimeError("模型 config 的 text_config.dtype 不是 bfloat16喵")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set((index.get("weight_map") or {}).values()))
    if not shards:
        raise RuntimeError("模型 index 没有权重分片喵")
    missing = [name for name in shards if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"模型快照缺少权重分片 {missing}喵")
    return {
        "format": MODEL_CACHE_FORMAT,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "tokenizer_sha256": tokenizer_hash,
        "shards": shards,
        "bytes": sum((directory / name).stat().st_size for name in shards),
    }


def build_runtime(directory: Path) -> dict:
    """安装并验证完整 GPU 运行时，返回可提交指纹喵。"""
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    print("[cache] 开始安装完整 GPU 运行时喵", flush=True)
    subprocess.run(runtime_install_command(directory), check=True)
    toolchain_directory = directory.with_name(
        directory.name + "-cuda-toolchain"
    )
    if toolchain_directory.exists():
        shutil.rmtree(toolchain_directory)
    toolchain_directory.mkdir(parents=True)
    print("[cache] 固定 CUDA 13.0 编译工具链喵", flush=True)
    subprocess.run(
        runtime_toolchain_install_command(toolchain_directory),
        check=True,
    )
    extension_environment = runtime_extension_environment(
        directory,
        toolchain_directory,
    )
    toolchain_nvcc = (
        toolchain_directory / "nvidia" / "cu13" / "bin" / "nvcc"
    )
    subprocess.run(
        [str(toolchain_nvcc), "--version"],
        check=True,
        env=extension_environment,
    )
    extension_source = prepare_causal_conv1d_source(
        directory.with_name(directory.name + "-extension-source"),
        extension_environment,
    )
    print("[cache] causal_conv1d 架构补丁：仅 sm_75喵", flush=True)
    print("[cache] 开始构建 causal_conv1d CUDA 扩展喵", flush=True)
    subprocess.run(
        runtime_extension_install_command(directory, extension_source),
        check=True,
        env=extension_environment,
    )
    architectures = validate_causal_conv1d_architectures(
        directory,
        toolchain_directory,
    )
    print(
        f"[cache] causal_conv1d 扩展架构={architectures}喵",
        flush=True,
    )
    probe = _probe_runtime(directory)
    if (
        probe["vllm"] != "0.34.0"
        or probe["torch"].split("+", 1)[0] != "2.14.0"
        or probe["torchvision"].split("+", 1)[0] != "0.29.0"
        or probe["causal_conv1d"] != "1.7.0"
    ):
        raise RuntimeError(f"运行时版本指纹不一致：{probe}喵")
    return {
        "format": RUNTIME_FORMAT,
        "packages": (
            *PACKAGES,
            *CUDA_TOOLCHAIN_PACKAGES,
            *CUDA_EXTENSION_PACKAGES,
        ),
        "probe": probe,
    }


def build_model(directory: Path) -> dict:
    """下载固定 revision 模型并验证 BF16 快照喵。"""
    from huggingface_hub import snapshot_download

    if directory.exists():
        shutil.rmtree(directory)
    print("[cache] 开始下载固定 revision 教师模型喵", flush=True)
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=directory,
    )
    cache_metadata = directory / ".cache"
    if cache_metadata.exists():
        shutil.rmtree(cache_metadata)
    return validate_model_snapshot(directory)


LEGACY_UNSAFE_ARCHIVE_NAME = re.compile(r"[^A-Za-z0-9._/-]+")


def validate_archive_member_name(name: str) -> str:
    """校验 ZIP 内部相对成员名并原样返回喵。

    输入:
        name: zip 内使用 POSIX 分隔符的成员名喵。
    输出:
        未修改的成员名喵。
    预期:
        空名、绝对路径、反斜杠和父目录跳转直接报错喵。
    """
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
    ):
        raise ValueError(f"runtime 归档包含非法成员名：{name!r}喵")
    return name


def legacy_archive_member_name(name: str) -> str:
    """计算旧版错误清洗后的成员名，仅用于修复既有 archive喵。"""
    safe = LEGACY_UNSAFE_ARCHIVE_NAME.sub("_", name)
    if not safe or any(not part for part in safe.split("/")):
        raise ValueError(f"runtime 归档成员名无法安全化：{name!r}喵")
    return safe


def materialize_runtime_symlinks(runtime_directory: Path) -> int:
    """把 runtime 内部文件符号链接展开为普通文件喵。

    输入: 已安装的 runtime 根目录喵。
    输出: 被展开的链接数量喵。
    预期: 只接受最终指向本目录普通文件的链接；悬空或越界链接直接失败喵。
    """
    runtime_directory = Path(runtime_directory)
    root = runtime_directory.resolve()
    materialized = 0
    for path in sorted(runtime_directory.rglob("*")):
        if not path.is_symlink():
            continue
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f"runtime 符号链接越界：{path} -> {resolved}喵")
        if not resolved.is_file():
            raise ValueError(f"runtime 符号链接目标不是普通文件：{path}喵")
        temporary = path.with_name(path.name + ".materialized")
        shutil.copy2(resolved, temporary)
        path.unlink()
        temporary.replace(path)
        materialized += 1
    if materialized:
        print(
            f"[cache] runtime 符号链接已展开为普通文件：{materialized} 个喵",
            flush=True,
        )
    return materialized


def build_runtime_archive(
    runtime_directory: Path,
    publish_directory: Path,
) -> Path:
    """把完整 runtime 目录压成唯一且名称安全的 runtime.zip喵。

    输入:
        runtime_directory: ``pip --target`` 安装后的完整 Python 运行时喵。
        publish_directory: 仅含归档与 Dataset 元数据的上传目录喵。
    输出:
        新建的 ``runtime.zip`` 路径喵。
    预期:
        归档成员名与 runtime 目录完全一致，空目录和符号链接不会生成条目喵。
    """
    runtime_directory = Path(runtime_directory)
    publish_directory = Path(publish_directory)
    materialize_runtime_symlinks(runtime_directory)
    if publish_directory.exists():
        shutil.rmtree(publish_directory)
    publish_directory.mkdir(parents=True)
    archive = publish_directory / "runtime.zip"
    paths = [
        path
        for path in sorted(runtime_directory.rglob("*"))
        if path.is_file()
    ]
    total_files = len(paths)
    started = time.monotonic()
    last_report = started
    with zipfile.ZipFile(
        archive,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as output:
        for index, path in enumerate(paths, start=1):
            if path.is_symlink():
                raise ValueError(f"runtime 不允许符号链接：{path}喵")
            name = path.relative_to(runtime_directory).as_posix()
            output.write(
                path,
                arcname=validate_archive_member_name(name),
            )
            now = time.monotonic()
            if now - last_report >= 10:
                print(
                    f"[cache] runtime 归档进度：{index}/{total_files} 文件，"
                    f"{archive.stat().st_size / 1024**3:.2f} GiB喵",
                    flush=True,
                )
                last_report = now
    print(
        f"[cache] runtime 归档写出完毕：{total_files} 文件，"
        f"{archive.stat().st_size / 1024**3:.2f} GiB，"
        f"{time.monotonic() - started:.1f}s喵",
        flush=True,
    )
    return archive


def build_runtime_bundle(
    runtime_directory: Path,
    publish_directory: Path,
) -> Path:
    """把完整 runtime 目录写成固定头部加 tar 流的单文件 runtime.bin喵。

    输入:
        runtime_directory: ``pip --target`` 安装后的完整 Python 运行时喵。
        publish_directory: 仅含 runtime.bin 与 Dataset 元数据的上传目录喵。
    输出:
        新建的 ``runtime.bin`` 路径喵。
    预期:
        头部之后是未压缩 tar 流，成员路径与权限位原样保留；Kaggle 只看到外层
        安全文件名，不改名、不排除、不删除任何内部成员喵。
    """
    runtime_directory = Path(runtime_directory)
    publish_directory = Path(publish_directory)
    materialize_runtime_symlinks(runtime_directory)
    if publish_directory.exists():
        shutil.rmtree(publish_directory)
    publish_directory.mkdir(parents=True)
    bundle = publish_directory / RUNTIME_BUNDLE_NAME
    paths = [
        path for path in sorted(runtime_directory.rglob("*")) if path.is_file()
    ]
    total_files = len(paths)
    started = time.monotonic()
    last_report = started
    with bundle.open("wb") as raw:
        raw.write(RUNTIME_BUNDLE_MAGIC)
        with tarfile.open(
            fileobj=raw,
            mode="w",
            format=tarfile.PAX_FORMAT,
        ) as archive:
            for index, path in enumerate(paths, start=1):
                if path.is_symlink():
                    raise ValueError(f"runtime 不允许符号链接：{path}喵")
                name = path.relative_to(runtime_directory).as_posix()
                validate_archive_member_name(name)
                info = archive.gettarinfo(str(path), arcname=name)
                # 固定属主信息，避免构建机 UID 进入归档影响复现喵。
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
                now = time.monotonic()
                if now - last_report >= 10:
                    print(
                        f"[cache] runtime 打包进度：{index}/{total_files} 文件，"
                        f"{bundle.stat().st_size / 1024**3:.2f} GiB喵",
                        flush=True,
                    )
                    last_report = now
    print(
        f"[cache] runtime 打包写出完毕：{total_files} 文件，"
        f"{bundle.stat().st_size / 1024**3:.2f} GiB，"
        f"{time.monotonic() - started:.1f}s喵",
        flush=True,
    )
    return bundle


def verify_runtime_bundle(
    bundle: Path,
    runtime_directory: Path | None = None,
) -> dict:
    """校验 runtime.bin 的头部、tar 流、清单和 ptxas 执行位喵。

    输入:
        bundle: 待校验的 ``runtime.bin``喵。
        runtime_directory: 可选本地 runtime 目录，用于逐成员集合比对喵。
    输出:
        ``{"bytes": 外层字节数, "files": 成员数, "members_bytes": 数据字节数}``喵。
    预期:
        头部不符、成员名非法、缺少 manifest.json、ptxas 无执行位、
        成员集合与本地目录不一致时立即抛错喵。
    """
    bundle = Path(bundle)
    names: set[str] = set()
    members_bytes = 0
    has_manifest = False
    ptxas_executable = False
    with bundle.open("rb") as raw:
        if raw.read(len(RUNTIME_BUNDLE_MAGIC)) != RUNTIME_BUNDLE_MAGIC:
            raise RuntimeError(f"{bundle} 缺少 runtime.bin 固定头部喵")
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for member in archive:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise RuntimeError(
                        f"runtime.bin 含非普通文件成员：{member.name}喵"
                    )
                validate_archive_member_name(member.name)
                if member.name in names:
                    raise RuntimeError(
                        f"runtime.bin 含重复成员：{member.name}喵"
                    )
                names.add(member.name)
                members_bytes += member.size
                if member.name == "manifest.json":
                    has_manifest = True
                if member.name == GPU_RUNTIME_PTXAS:
                    ptxas_executable = (member.mode & 0o100) != 0
    if not has_manifest:
        raise RuntimeError(f"{bundle} 缺少 manifest.json喵")
    # Windows 无法在文件系统里表达 Unix 执行位；真实构建机是 Kaggle Linux喵。
    if not ptxas_executable and os.name != "nt":
        raise RuntimeError(
            f"{bundle} 的 {GPU_RUNTIME_PTXAS} 缺少所有者执行位喵"
        )
    if runtime_directory is not None:
        runtime_directory = Path(runtime_directory)
        expected = {
            path.relative_to(runtime_directory).as_posix()
            for path in runtime_directory.rglob("*")
            if path.is_file()
        }
        missing = sorted(expected - names)
        unexpected = sorted(names - expected)
        if missing or unexpected:
            raise RuntimeError(
                f"runtime.bin 成员不一致：缺 {missing[:5]}，"
                f"多 {unexpected[:5]}喵"
            )
    return {
        "bytes": bundle.stat().st_size,
        "files": len(names),
        "members_bytes": members_bytes,
    }


def extract_runtime_archive(
    archive: Path,
    destination: Path,
    *,
    report_seconds: float = 15.0,
) -> Path:
    """顺序解压既有 runtime archive，用于修复旧版路径喵。

    输入:
        archive: 单个 runtime.zip喵。
        destination: 新的空解压目录喵。
        report_seconds: 解压进度输出的最大间隔喵。
    输出:
        解压完成的目标目录喵。
    预期:
        拒绝绝对路径和父目录跳转，并按普通文件顺序写入本地盘喵。
    """
    archive = Path(archive)
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    copied = 0
    files = 0
    last_report = started
    with zipfile.ZipFile(archive) as payload:
        members = payload.infolist()
        ptxas = next(
            (member for member in members if member.filename == GPU_RUNTIME_PTXAS),
            None,
        )
        if ptxas is None:
            raise RuntimeError(
                f"旧 runtime archive 缺少 {GPU_RUNTIME_PTXAS}喵"
            )
        if ((ptxas.external_attr >> 16) & 0o100) == 0:
            raise RuntimeError(
                f"旧 runtime archive 的 {GPU_RUNTIME_PTXAS} "
                "缺少 Unix 执行位喵"
            )
        total_bytes = sum(
            member.file_size for member in members if not member.is_dir()
        )
        print(
            f"[cache] 解压旧 runtime archive："
            f"{total_bytes / 1024**3:.2f} GiB，{len(members)} 项喵",
            flush=True,
        )
        for member in members:
            name = validate_archive_member_name(member.filename)
            target = destination / PurePosixPath(name)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                mode = (member.external_attr >> 16) & 0o777
                if mode:
                    target.chmod(mode)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with payload.open(member) as source, target.open("wb") as output:
                while True:
                    block = source.read(8 * 1024**2)
                    if not block:
                        break
                    output.write(block)
                    copied += len(block)
                    now = time.monotonic()
                    if now - last_report >= report_seconds:
                        print(
                            f"[cache] runtime 解压进度："
                            f"{copied / 1024**3:.2f}/"
                            f"{total_bytes / 1024**3:.2f} GiB，"
                            f"{files} 个文件喵",
                            flush=True,
                        )
                        last_report = now
            mode = (member.external_attr >> 16) & 0o777
            if mode:
                target.chmod(mode)
            files += 1
    print(
        f"[cache] runtime archive 解压完成："
        f"{copied / 1024**3:.2f} GiB，{files} 个文件喵",
        flush=True,
    )
    return destination


def restore_recorded_package_paths(directory: Path) -> int:
    """按 wheel RECORD 把旧归档清洗过的文件名恢复为原始值喵。

    输入:
        directory: 已解压的旧版 GPU runtime 根目录喵。
    输出:
        实际重命名的普通文件数量喵。
    预期:
        RECORD 中带空格或加号等字符的路径恢复原名，目标已存在时不覆盖喵。
    """
    directory = Path(directory)
    pairs: list[tuple[Path, Path]] = []
    for record in sorted(directory.rglob("*.dist-info/RECORD")):
        with record.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                original = row[0]
                path = PurePosixPath(original)
                if (
                    not original
                    or path.is_absolute()
                    or ".." in path.parts
                    or "\\" in original
                ):
                    continue
                sanitized = legacy_archive_member_name(original)
                if sanitized == original:
                    continue
                source = directory / PurePosixPath(sanitized)
                target = directory / path
                if not source.is_file():
                    continue
                if target.exists():
                    raise FileExistsError(
                        f"恢复 runtime 路径时目标已存在：{target}喵"
                    )
                pairs.append((source, target))
    restored = 0
    for source, target in pairs:
        if not source.is_file():
            raise FileNotFoundError(
                f"待恢复 runtime 路径已消失：{source}喵"
            )
        if target.exists():
            raise FileExistsError(
                f"恢复 runtime 路径时目标已存在：{target}喵"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        restored += 1
    directories = sorted(
        (path for path in directory.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in directories:
        try:
            path.rmdir()
        except OSError:
            pass
    print(f"[cache] 已恢复 runtime 原始文件路径：{restored} 个喵", flush=True)
    return restored


def mounted_runtime_archive(input_root: Path = Path("/kaggle/input")) -> Path:
    """选择挂载 Kernel 输出中最大的完整 runtime.zip喵。"""
    candidates = [
        path
        for path in Path(input_root).rglob("runtime.zip")
        if path.is_file() and path.stat().st_size > 1024**2
    ]
    if not candidates:
        raise FileNotFoundError(f"{input_root} 中没有完整 runtime.zip喵")
    return max(candidates, key=lambda path: path.stat().st_size)


def _probe_runtime(directory: Path) -> dict:
    """在指定 runtime 目录执行与 GPU 指纹相同的精确导入喵。"""
    environment = runtime_extension_environment(directory)
    process = subprocess.run(
        [sys.executable, "-c", _runtime_probe_source()],
        check=False,
        env=environment,
        text=True,
        capture_output=True,
    )
    if process.stdout:
        print(process.stdout, end="", flush=True)
    if process.stderr:
        print(process.stderr, file=sys.stderr, end="", flush=True)
    if process.returncode != 0:
        details = (process.stderr or process.stdout).strip()
        raise RuntimeError(
            f"runtime 精确 import 失败，exit={process.returncode}："
            f"{details[-4000:]}喵"
        )
    probe_line = next(
        line.removeprefix("RUNTIME_PROBE=")
        for line in process.stdout.splitlines()
        if line.startswith("RUNTIME_PROBE=")
    )
    return json.loads(probe_line)


def verify_runtime_archive(archive: Path, runtime_directory: Path) -> None:
    """校验 archive 完整包含 runtime 目录中的每一个普通文件喵。"""
    runtime_directory = Path(runtime_directory)
    expected = {
        path.relative_to(runtime_directory).as_posix()
        for path in runtime_directory.rglob("*")
        if path.is_file()
    }
    with zipfile.ZipFile(archive) as payload:
        actual = {
            member.filename
            for member in payload.infolist()
            if not member.is_dir()
        }
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"runtime archive 成员不一致：缺 {missing[:5]}，"
            f"多 {unexpected[:5]}喵"
        )


def repair_runtime_archive(
    archive: Path,
    runtime_directory: Path,
    publish_directory: Path,
) -> tuple[Path, dict]:
    """修复旧 archive 的包文件名并重新打包喵。

    输入:
        archive: 旧版错误清洗过成员名的 runtime.zip喵。
        runtime_directory: 本地解压并恢复文件名的临时目录喵。
        publish_directory: 新 runtime.zip 的上传目录喵。
    输出:
        新 archive 路径和更新后的 manifest喵。
    预期:
        不重新下载依赖，先恢复 RECORD 路径、精确导入 vLLM，再重新打包喵。
    """
    extract_runtime_archive(archive, runtime_directory)
    restore_recorded_package_paths(runtime_directory)
    probe = _probe_runtime(runtime_directory)
    manifest_path = runtime_directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"旧 runtime 缺少 {manifest_path}喵")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["probe"] = probe
    manifest["repair"] = {
        "source": str(archive),
        "restored_record_paths": True,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    repaired = build_runtime_archive(runtime_directory, publish_directory)
    verify_runtime_archive(repaired, runtime_directory)
    print(
        f"[cache] runtime archive 修复完成：{repaired}，"
        f"{repaired.stat().st_size / 1024**3:.2f} GiB喵",
        flush=True,
    )
    return repaired, manifest


def _publish_runtime(
    account: str,
    publish_directory: Path,
    version_notes: str,
) -> str:
    """通过已验证的 KaggleHub 流程创建或更新私有 runtime Dataset喵。

    输入:
        account: 当前 Kaggle 用户名喵。
        publish_directory: 只包含 runtime.bin 的发布目录喵。
        version_notes: 每次发布唯一的版本说明喵。
    输出: Dataset 引用喵。
    预期: `dataset_upload` 自行完成首次创建和后续版本更新，调用结束后才打印
          上传调用完成喵。
    """
    import kagglehub

    handle = f"{account}/{RUNTIME_CACHE_SLUG}"
    # 旧 KaggleApi 创建路径会留下该文件，稳定上传入口只接收数据文件喵。
    metadata_path = publish_directory / "dataset-metadata.json"
    if metadata_path.exists():
        metadata_path.unlink()
    try:
        kagglehub.dataset_upload(
            handle,
            str(publish_directory),
            version_notes=version_notes,
        )
    except Exception as error:
        raise RuntimeError(
            f"runtime Dataset 稳定上传失败："
            f"{type(error).__name__}: {error}喵"
        ) from error
    print(
        f"[cache] runtime Dataset 上传调用完成：{handle}，"
        f"notes={version_notes}喵",
        flush=True,
    )
    return handle


def preserve_runtime_archive(archive: Path, artifact_directory: Path) -> Path:
    """在 Dataset 上传目录之外保留一份可恢复的 runtime.bin喵。

    输入:
        archive: Dataset 创建调用使用的原始单文件喵。
        artifact_directory: Kaggle 工作目录中的独立输出目录喵。
    输出:
        独立保留的 ``runtime.bin`` 路径喵。
    预期:
        优先创建硬链接，文件系统不支持时退回复制，上传器清理源目录后仍可恢复喵。
    """
    artifact_directory = Path(artifact_directory)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    preserved = artifact_directory / archive.name
    if preserved.exists():
        preserved.unlink()
    try:
        os.link(archive, preserved)
    except OSError:
        shutil.copyfile(archive, preserved)
    return preserved


def _runtime_api_status(api, handle: str) -> dict:
    """读取 Dataset 状态并解析为字典喵。"""
    payload = api.dataset_status(handle, format="json")
    if isinstance(payload, str):
        return json.loads(payload)
    return dict(payload)


def _runtime_api_preflight(api, handle: str) -> int:
    """校验 API 契约与目标 Dataset 前置条件，返回当前版本喵。

    输入:
        api: 已认证的 KaggleApi 实例喵。
        handle: 已存在的目标 Dataset handle喵。
    输出:
        当前 `ready` 版本号，后续新版本必须严格大于该值喵。
    预期:
        SDK 版本、方法参数、响应字段或 Dataset 状态任一不符时立即失败喵。
    """
    import importlib.metadata
    import inspect

    version = importlib.metadata.version("kaggle")
    if version != KAGGLE_API_VERSION:
        raise RuntimeError(
            f"Kaggle API={version}，预期 {KAGGLE_API_VERSION}喵"
        )
    required = {
        "kernels_output": {
            "kernel",
            "path",
            "file_pattern",
            "force",
            "quiet",
            "page_token",
            "page_size",
        },
        "dataset_create_version": {
            "folder",
            "version_notes",
            "quiet",
            "convert_to_csv",
            "delete_old_versions",
            "dir_mode",
            "ignore_patterns",
        },
        "dataset_status": {"dataset", "format"},
        "dataset_list_files": {
            "dataset",
            "page_token",
            "page_size",
        },
    }
    for name, expected in required.items():
        parameters = set(inspect.signature(getattr(api, name)).parameters)
        if parameters != expected:
            raise RuntimeError(
                f"{name} 参数不匹配：actual={sorted(parameters)}，"
                f"expected={sorted(expected)}喵"
            )
    payload = _runtime_api_status(api, handle)
    status = str(payload.get("status", "")).lower()
    current_version = int(payload.get("current_version_number", 0) or 0)
    if status != "ready" or current_version < 1:
        raise RuntimeError(
            f"目标 Dataset 必须先存在并 ready："
            f"status={status} version={current_version}喵"
        )
    return current_version


def _runtime_api_file_size(api, handle: str) -> tuple[bool, int]:
    """返回 Dataset 是否包含 runtime.bin 及其字节数喵。"""
    response = api.dataset_list_files(handle, page_size=200)
    error = str(getattr(response, "error_message", "") or "")
    if error:
        raise RuntimeError(f"Dataset 文件列表请求失败：{error}喵")
    files = getattr(response, "dataset_files", None) or []
    matches = [
        item
        for item in files
        if str(getattr(item, "name", "")) == RUNTIME_BUNDLE_NAME
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"Dataset 中存在多个 {RUNTIME_BUNDLE_NAME}，无法确定当前版本喵"
        )
    if matches:
        size = getattr(matches[0], "total_bytes", None)
        if size is None:
            size = getattr(matches[0], "totalBytes", 0)
        return True, int(size or 0)
    return False, 0


def _validate_runtime_api_bundle(
    path: Path,
    minimum_bytes: int,
) -> int:
    """校验完整 Runtime bundle 的大小、tar 流、manifest 和 ptxas喵。"""
    size = path.stat().st_size
    if size < minimum_bytes:
        raise RuntimeError(
            f"{path} 只有 {size:,} 字节，低于门禁 {minimum_bytes:,} 喵"
        )
    verify_runtime_bundle(path)
    return size


def _download_runtime_via_api(
    api,
    builder: str,
    download_root: Path,
    minimum_bytes: int,
) -> Path:
    """从精确 artifact 路径下载并返回唯一 Runtime 单文件喵。"""
    download_root.mkdir(parents=True, exist_ok=True)
    print(f"[runtime-api] download exact runtime-artifact/{RUNTIME_BUNDLE_NAME}")
    files, next_token = api.kernels_output(
        builder,
        str(download_root),
        file_pattern=f"runtime-artifact/{RUNTIME_BUNDLE_NAME}",
        force=False,
        quiet=False,
        page_size=20,
    )
    if next_token:
        raise RuntimeError(
            "精确 artifact 查询仍返回分页 token，拒绝猜测后续文件喵"
        )
    archives = [
        Path(value)
        for value in files
        if Path(value).name == RUNTIME_BUNDLE_NAME and Path(value).is_file()
    ]
    for path in archives:
        print(f"[runtime-api] candidate={path} bytes={path.stat().st_size:,}")
    if len(archives) != 1:
        raise RuntimeError(
            f"精确 artifact 查询应返回一个 {RUNTIME_BUNDLE_NAME}，"
            f"实际 {len(archives)} 个喵"
        )
    archive = archives[0]
    _validate_runtime_api_bundle(archive, minimum_bytes)
    return archive


def _publish_runtime_via_api(
    api,
    handle: str,
    archive: Path,
    version_notes: str,
    *,
    ready_timeout_seconds: int = 15 * 60,
    poll_seconds: int = 10,
) -> dict:
    """上传已有 Dataset 版本并等待 ready 和字节数核验喵。"""
    metadata_path = archive.parent / "dataset-metadata.json"
    unexpected = [
        path.name
        for path in archive.parent.iterdir()
        if path.resolve() != archive.resolve()
    ]
    if unexpected:
        raise RuntimeError(
            f"Runtime 上传目录含额外文件：{sorted(unexpected)}喵"
        )
    current_version = _runtime_api_preflight(api, handle)
    metadata = {
        "title": handle.split("/", 1)[-1],
        "id": handle,
        "licenses": [{"name": "CC0-1.0"}],
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        response = api.dataset_create_version(
            str(archive.parent),
            version_notes=version_notes,
            quiet=False,
            convert_to_csv=False,
            dir_mode="skip",
            ignore_patterns=["dataset-metadata.json"],
        )
    finally:
        metadata_path.unlink(missing_ok=True)
    error = str(getattr(response, "error", "") or "")
    if error:
        raise RuntimeError(f"Dataset 上传请求失败：{error}喵")
    created_ref = str(getattr(response, "ref", "") or "")
    if not created_ref:
        raise RuntimeError("Dataset 上传响应没有返回 ref喵")
    expected_bytes = archive.stat().st_size
    deadline = time.monotonic() + ready_timeout_seconds
    while True:
        try:
            payload = _runtime_api_status(api, handle)
            status = str(payload.get("status", "")).lower()
            version = int(payload.get("current_version_number", 0) or 0)
            print(
                f"[runtime-api] dataset status={status} version={version}",
                flush=True,
            )
            if status == "ready" and version > current_version:
                present, actual_bytes = _runtime_api_file_size(api, handle)
                print(
                    f"[runtime-api] {RUNTIME_BUNDLE_NAME} present={present} "
                    f"bytes={actual_bytes:,} expected={expected_bytes:,}",
                    flush=True,
                )
                if present and actual_bytes == expected_bytes:
                    return {
                        "handle": handle,
                        "status": status,
                        "version": version,
                        "bytes": actual_bytes,
                    }
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"Dataset 进入失败状态：{status}喵")
        except HTTPError as error:
            code = error.response.status_code if error.response is not None else None
            print(f"[runtime-api] status transient code={code}", flush=True)
            if code not in {403, 404}:
                raise
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Dataset {handle} 未在时限内 ready喵")
        time.sleep(poll_seconds)


def _runtime_api_worker_main(arguments: Sequence[str]) -> int:
    """在干净 Python 进程中执行 Runtime 下载与发布喵。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--builder", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--minimum-bytes", type=int, required=True)
    parser.add_argument("--version-notes", required=True)
    args = parser.parse_args(arguments)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    _runtime_api_preflight(api, args.dataset)
    archive = _download_runtime_via_api(
        api,
        args.builder,
        Path(args.download_root),
        args.minimum_bytes,
    )
    result = _publish_runtime_via_api(
        api,
        args.dataset,
        archive,
        args.version_notes,
    )
    print(
        "[runtime-api] RUNTIME_PUBLISH_RESULT="
        + json.dumps(result, ensure_ascii=False),
        flush=True,
    )
    return 0


def _runtime_api_archive_worker_main(arguments: Sequence[str]) -> int:
    """在干净 Python 进程中发布已构建的本地 Runtime 归档喵。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--minimum-bytes", type=int, required=True)
    parser.add_argument("--version-notes", required=True)
    args = parser.parse_args(arguments)
    archive = Path(args.archive)
    _validate_runtime_api_bundle(archive, args.minimum_bytes)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    result = _publish_runtime_via_api(
        api,
        args.dataset,
        archive,
        args.version_notes,
    )
    print(
        "[runtime-api] RUNTIME_PUBLISH_RESULT="
        + json.dumps(result, ensure_ascii=False),
        flush=True,
    )
    return 0


def _publish_runtime_archive(
    account: str,
    archive: Path,
    version_notes: str,
) -> str:
    """安装固定 API，并在干净子进程中上传本地 Runtime 归档喵。"""
    archive = Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(f"Runtime 归档不存在：{archive}喵")
    print(
        f"[cache] 安装 Kaggle API {KAGGLE_API_VERSION}，"
        f"归档={archive}喵",
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            f"kaggle=={KAGGLE_API_VERSION}",
        ],
        check=True,
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = ""
    environment["PYTHONUNBUFFERED"] = "1"
    handle = f"{account}/{RUNTIME_CACHE_SLUG}"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--runtime-api-archive-worker",
        "--dataset",
        handle,
        "--archive",
        str(archive),
        "--minimum-bytes",
        str(8 * 1024**3),
        "--version-notes",
        version_notes,
    ]
    subprocess.run(
        command,
        cwd=str(archive.parent),
        env=environment,
        check=True,
    )
    return handle


def _publish_runtime_from_kernel(
    account: str,
    builder: str,
    download_root: Path,
) -> str:
    """安装固定 API，并在同一脚本的干净子进程中发布 Runtime喵。"""
    download_root = Path(download_root)
    download_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[cache] 安装 Kaggle API {KAGGLE_API_VERSION}，"
        f"builder={builder}喵",
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            f"kaggle=={KAGGLE_API_VERSION}",
        ],
        check=True,
    )
    environment = os.environ.copy()
    # 清空 PYTHONPATH 并从 /kaggle/tmp 启动，避免平台目录遮蔽 PyPI 包喵。
    environment["PYTHONPATH"] = ""
    environment["PYTHONUNBUFFERED"] = "1"
    handle = f"{account}/{RUNTIME_CACHE_SLUG}"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--runtime-api-worker",
        "--builder",
        builder,
        "--dataset",
        handle,
        "--download-root",
        str(download_root),
        "--minimum-bytes",
        str(8 * 1024**3),
        "--version-notes",
        f"moss_runtime_sm75_{int(time.time())}",
    ]
    subprocess.run(
        command,
        cwd=str(download_root),
        env=environment,
        check=True,
    )
    return handle


def _model_instance_reference(account: str, model: object) -> str:
    """从已认证的 Model 响应中返回固定 Transformers/default 版本引用喵。

    输入:
        account: Kaggle 用户名喵。
        model: ``KaggleApi.model_get`` 返回的模型对象喵。
    输出:
        ``owner/model/Transformers/default/version`` 形式的不可变引用喵。
    预期:
        实例存在但版本号或大小缺失时拒绝继续，避免把空模型挂进 GPU 任务喵。
    """
    for instance in getattr(model, "instances", []) or []:
        framework = str(getattr(instance, "framework", ""))
        slug = str(getattr(instance, "slug", ""))
        if "TRANSFORMERS" not in framework.upper() or slug != MODEL_INSTANCE:
            continue
        version = getattr(instance, "version_number", None)
        if version is None:
            version = getattr(instance, "versionNumber", None)
        total_bytes = getattr(instance, "total_uncompressed_bytes", None)
        if total_bytes is None:
            total_bytes = getattr(instance, "totalUncompressedBytes", None)
        if version is None:
            raise RuntimeError("私有教师模型实例没有版本号喵")
        if total_bytes is not None and int(total_bytes) < 17 * 1024**3:
            raise RuntimeError(
                f"私有教师模型只有 {int(total_bytes) / 1024**3:.2f} GiB，"
                "不足以容纳 BF16 权重喵"
            )
        return (
            f"{account}/{MODEL_SLUG}/{MODEL_FRAMEWORK}/"
            f"{MODEL_INSTANCE}/{int(version)}"
        )
    raise RuntimeError(
        f"私有模型 {account}/{MODEL_SLUG} 没有 "
        f"{MODEL_FRAMEWORK}/{MODEL_INSTANCE} 实例喵"
    )


def _existing_model_reference(account: str) -> str:
    """验证并返回已经上传的私有教师模型版本引用喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    model = api.model_get(f"{account}/{MODEL_SLUG}")
    return _model_instance_reference(account, model)


def _publish_model(account: str, directory: Path) -> str:
    """创建或更新私有 Transformers Model，返回 model instance 引用喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import HTTPError

    model_ref = f"{account}/{MODEL_SLUG}"
    instance_ref = f"{model_ref}/{MODEL_FRAMEWORK}/{MODEL_INSTANCE}"
    model_metadata = {
        "ownerSlug": account,
        "slug": MODEL_SLUG,
        "title": "Qwen3.5-9B BF16 Teacher",
        "subtitle": "Pinned BF16 teacher model for MOSS text feature extraction",
        "isPrivate": True,
        "description": (
            "# Model Summary\n\n"
            "Pinned Qwen/Qwen3.5-9B BF16 snapshot for MOSS teacher features.\n"
        ),
        "publishTime": "",
        "provenanceSources": MODEL_ID,
    }
    instance_metadata = {
        "ownerSlug": account,
        "modelSlug": MODEL_SLUG,
        "instanceSlug": MODEL_INSTANCE,
        "framework": MODEL_FRAMEWORK,
        "overview": "Pinned Qwen3.5-9B BF16 teacher snapshot.",
        "usage": (
            "# Model Format\n\nTransformers safetensors.\n\n"
            f"# Changelog\n\nRevision {MODEL_REVISION}.\n"
        ),
        "licenseName": "Apache 2.0",
        "fineTunable": False,
        "trainingData": [],
        "modelInstanceType": "Unspecified",
        "baseModelInstanceId": 0,
        "externalBaseModelUrl": "",
    }
    (directory / "model-metadata.json").write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (directory / "model-instance-metadata.json").write_text(
        json.dumps(instance_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    api = KaggleApi()
    api.authenticate()
    try:
        api.model_get(model_ref)
        model_exists = True
    except HTTPError as error:
        if error.response is None or error.response.status_code not in (403, 404):
            raise
        model_exists = False
    if not model_exists:
        response = api.model_create_new(str(directory))
        if not response.id:
            raise RuntimeError(f"创建私有模型失败：{response.error}喵")
    try:
        api.model_instance_get(instance_ref)
        instance_exists = True
    except HTTPError as error:
        if error.response is None or error.response.status_code not in (403, 404):
            raise
        instance_exists = False
    if not instance_exists:
        response = api.model_instance_create(
            str(directory),
            quiet=False,
            dir_mode="skip",
        )
    else:
        response = api.model_instance_version_create(
            instance_ref,
            str(directory),
            version_notes=MODEL_REVISION,
            quiet=False,
            dir_mode="skip",
        )
    if not response.id:
        raise RuntimeError(f"上传私有模型版本失败：{response.error}喵")
    model = api.model_get(model_ref)
    return _model_instance_reference(account, model)


def runtime_build(config: dict) -> int:
    """在 Kaggle CPU 中构建并发布持久缓存喵。

    输入:
        config: 本地推送器嵌入的账号、runtime 复用和模型复用选项喵。
    输出:
        成功时为 0，失败抛出包含具体阶段的人话异常喵。
    预期:
        复用模型时绝不下载或重传九 GB 以上权重，只完成缺失的 runtime Dataset喵。
    """
    import torch

    started = time.time()
    root = Path(
        config.get("work_root", "/kaggle/tmp/moss-teacher-cache-build")
    )
    runtime_dir = root / "runtime"
    model_dir = root / "model"
    runtime_upload_dir = Path(
        config.get("runtime_upload_dir", root / "runtime-upload")
    )
    runtime_artifact_dir = Path(
        config.get("runtime_artifact_dir", root / "runtime-artifact")
    )
    account = str(config["account"])
    reuse_runtime = bool(config.get("reuse_runtime", False))
    reuse_model = bool(config.get("reuse_model", False))
    repair_source = str(config.get("repair_runtime_kernel", "")).strip()
    publish_source = str(
        config.get("publish_runtime_archive_kernel", "")
    ).strip()
    if sum(
        bool(value)
        for value in (reuse_runtime, repair_source, publish_source)
    ) > 1:
        raise ValueError(
            "reuse_runtime、repair_runtime_kernel 和 "
            "publish_runtime_archive_kernel 只能启用一个喵"
        )
    if publish_source:
        runtime_ref = _publish_runtime_from_kernel(
            account,
            publish_source,
            runtime_upload_dir,
        )
        if reuse_model:
            model_ref = _existing_model_reference(account)
            print(f"[cache] 复用已上传教师模型：{model_ref}喵", flush=True)
        else:
            model_manifest = build_model(model_dir)
            (model_dir / "manifest.json").write_text(
                json.dumps(model_manifest, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            model_ref = _publish_model(account, model_dir)
        elapsed = (time.time() - started) / 60
        print(
            f"[cache] runtime Dataset 已发布并核验：{runtime_ref}，"
            f"模型 {model_ref}，用时 {elapsed:.1f} 分钟；"
            f"构建机 torch={torch.__version__}喵",
            flush=True,
        )
        return 0
    runtime_archive: Path | None = None
    if repair_source:
        source_archive = mounted_runtime_archive()
        print(
            f"[cache] 挂载旧 runtime archive：{source_archive}，"
            f"来源 Kernel={repair_source}喵",
            flush=True,
        )
        runtime_archive, runtime_manifest = repair_runtime_archive(
            source_archive,
            runtime_dir,
            runtime_upload_dir,
        )
    elif reuse_runtime:
        print("[cache] 复用已上传 runtime Dataset，跳过安装与上传喵", flush=True)
        runtime_manifest = None
    else:
        runtime_manifest = build_runtime(runtime_dir)
    if reuse_model:
        model_ref = _existing_model_reference(account)
        print(f"[cache] 复用已上传教师模型：{model_ref}喵", flush=True)
        model_manifest = None
    else:
        model_manifest = build_model(model_dir)
    if runtime_manifest is not None:
        if runtime_archive is None:
            (runtime_dir / "manifest.json").write_text(
                json.dumps(runtime_manifest, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            runtime_archive = build_runtime_bundle(
                runtime_dir,
                runtime_upload_dir,
            )
            verify_runtime_bundle(runtime_archive, runtime_dir)
        runtime_bytes = runtime_archive.stat().st_size
        if runtime_bytes > MAX_RUNTIME_BYTES:
            raise RuntimeError(
                f"runtime archive 大小 {runtime_bytes / 1024**3:.2f} GiB，"
                f"超过 {MAX_RUNTIME_BYTES / 1024**3:.0f} GiB 限额喵"
            )
        if repair_source:
            print(
                f"[cache] runtime 修复归档："
                f"{runtime_bytes / 1024**3:.2f} GiB喵",
                flush=True,
            )
        else:
            print(
                f"[cache] runtime 归档完成："
                f"{runtime_bytes / 1024**3:.2f} GiB喵",
                flush=True,
            )
        runtime_artifact = preserve_runtime_archive(
            runtime_archive,
            runtime_artifact_dir,
        )
        print(f"[cache] runtime 可恢复归档：{runtime_artifact}喵", flush=True)
    if model_manifest is not None:
        (model_dir / "manifest.json").write_text(
            json.dumps(model_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if runtime_manifest is not None:
        if runtime_archive is None:
            raise AssertionError("Runtime 清单存在但归档路径缺失喵")
        runtime_ref = _publish_runtime_archive(
            account,
            runtime_archive,
            f"moss_runtime_sm75_{int(time.time())}",
        )
        print(f"[cache] runtime Dataset 已就绪：{runtime_ref}喵", flush=True)
    if model_manifest is not None:
        model_ref = _publish_model(account, model_dir)
    elapsed = (time.time() - started) / 60
    print(
        f"[cache] 私有 teacher 缓存已就绪，模型 {model_ref}，"
        f"用时 {elapsed:.1f} 分钟；"
        f"构建机 torch={torch.__version__}喵",
        flush=True,
    )
    return 0


def current_username() -> str:
    """读取当前 Kaggle CLI 登录账号喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    if not username:
        raise RuntimeError("Kaggle CLI 没有登录用户名喵")
    return str(username)


def kernel_metadata(account: str) -> dict:
    """返回免费 CPU 缓存构建 Kernel 的元数据喵。"""
    return {
        "id": f"{account}/{BUILDER_SLUG}",
        "title": "MOSS Teacher Cache Builder",
        "code_file": "kaggle_teacher_cache.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "docker_image_pinning_type": "latest",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def stage_kernel(
    directory: Path,
    source: Path,
    metadata: dict,
    runtime_config: dict,
) -> None:
    """把运行配置替换进暂存脚本喵。"""
    text = source.read_text(encoding="utf-8")
    marker = re.compile(r'^RUNTIME_CONFIG_JSON = "\{\}"$', re.MULTILINE)
    if len(marker.findall(text)) != 1:
        raise RuntimeError("缓存构建脚本的运行配置占位符数量不正确喵")
    embedded = json.dumps(
        json.dumps(runtime_config, ensure_ascii=False, separators=(",", ":")),
        ensure_ascii=False,
    )
    text = marker.sub(f"RUNTIME_CONFIG_JSON = {embedded}", text)
    (directory / "kaggle_teacher_cache.py").write_text(text, encoding="utf-8")
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def launch(
    dry_run: bool,
    reuse_runtime: bool = False,
    reuse_model: bool = False,
    repair_runtime_kernel: str = "",
    publish_runtime_archive_kernel: str = "",
) -> int:
    """推送一次性 CPU 缓存构建 Kernel喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    account = current_username()
    metadata = kernel_metadata(account)
    enabled_modes = sum(
        bool(value)
        for value in (
            reuse_runtime,
            repair_runtime_kernel,
            publish_runtime_archive_kernel,
        )
    )
    if enabled_modes > 1:
        raise ValueError(
            "runtime 复用、修复和 API 发布模式只能启用一个喵"
        )
    if repair_runtime_kernel:
        metadata["kernel_sources"] = [repair_runtime_kernel]
    with tempfile.TemporaryDirectory(prefix="moss-teacher-cache-") as temporary:
        staging = Path(temporary)
        stage_kernel(
            staging,
            Path(__file__).resolve(),
            metadata,
            {
                "account": account,
                "reuse_runtime": reuse_runtime,
                "reuse_model": reuse_model,
                "repair_runtime_kernel": repair_runtime_kernel,
                "publish_runtime_archive_kernel": (
                    publish_runtime_archive_kernel
                ),
                "runtime_upload_dir": "/kaggle/working/runtime-upload",
                "runtime_artifact_dir": "/kaggle/working/runtime-artifact",
            },
        )
        if dry_run:
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
            return 0
        response = api.kernels_push(str(staging), timeout=str(9 * 3600), no_run=False)
    print(
        f"已推送 {account}/{BUILDER_SLUG} v{response.version_number}："
        f"{response.url}喵",
        flush=True,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """区分 CPU 缓存构建运行时和本地推送入口喵。"""
    arguments = list(argv if argv is not None else sys.argv[1:])
    if "--runtime-api-worker" in arguments:
        return _runtime_api_worker_main(arguments[1:])
    if "--runtime-api-archive-worker" in arguments:
        return _runtime_api_archive_worker_main(arguments[1:])
    if RUNTIME_CONFIG_JSON != "{}":
        return runtime_build(json.loads(RUNTIME_CONFIG_JSON))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reuse-runtime", action="store_true")
    parser.add_argument("--reuse-model", action="store_true")
    parser.add_argument(
        "--repair-runtime-kernel",
        default="",
        help="挂载指定 Kernel 输出并用 RECORD 修复旧 runtime.zip喵",
    )
    parser.add_argument(
        "--publish-runtime-kernel",
        default="",
        help="通过 Kaggle API 续传并发布指定 Kernel 的 runtime.bin喵",
    )
    args = parser.parse_args(arguments)
    return launch(
        args.dry_run,
        args.reuse_runtime,
        args.reuse_model,
        args.repair_runtime_kernel,
        args.publish_runtime_kernel,
    )


if __name__ == "__main__":
    raise SystemExit(main())
