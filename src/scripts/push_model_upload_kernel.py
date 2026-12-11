"""把 HuggingFace 快照发布成私有 Kaggle Model 的 CPU Kernel 推送器喵。

输入:
    - 本机 Kaggle CLI 登录态（只取用户名，不读 token）；
    - 目标 HF 仓库与固定 revision（默认 Qwen3.5 的 0.8B / 2B / 4B 三个 bf16 快照）。
输出:
    - `push_kernel/model-upload/` 下的 kernel-metadata.json 与 runner.py；
    - 默认立即推送并启动，Kernel 内逐个「下载 → 校验 → 上传私有 Model → 清盘」。
预期:
    权重全程只在 Kaggle 云端流动，本机不下载、不中转；每个模型发布为
    `owner/<model>/<framework>/<variation>` 的 Model，而不是 Dataset喵。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STAGE = ROOT / "push_kernel" / "model-upload"

# 固定 revision：换版本必须显式改这里，避免悄悄换权重喵
MODELS = (
    ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "qwen3-5-0-8b"),
    ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", "qwen3-5-2b"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "qwen3-5-4b"),
)
FRAMEWORK = "transformers"
VARIATION = "default"
LICENSE = "Apache-2.0"
KERNEL_SLUG = "moss-model-upload"

RUNNER_TEMPLATE = '''\
"""Kaggle CPU 入口：逐个下载 HF 快照并发布为私有 Kaggle Model喵。

输入: MODELS 里的 HF 仓库 + 固定 revision。
输出: /kaggle/working/model_snapshot 下的模型文件（上传后删除），以及账号名下
      每个模型一个私有 Model 版本。
预期: 单个模型内先校验文件清单与 config 再上传；上传完立刻清盘，避免三个快照
      同时占满 20GB 工作目录喵。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODELS = json.loads({models!r})
LICENSE = {license!r}
VERSION_NOTES = {version_notes!r}
WORK = Path("/kaggle/working/model_snapshot")
CACHE = Path("/kaggle/tmp/hf_cache")
EXPECTED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def _install_if_missing() -> None:
    """确保 huggingface_hub 与 kagglehub 可用喵。

    输入: 无。
    输出: 无；缺包时 pip 安装。
    预期: 只装这两个小包，不触碰 torch 等大依赖喵。
    """
    for module, package in (
        ("huggingface_hub", "huggingface_hub"),
        ("kagglehub", "kagglehub"),
    ):
        try:
            __import__(module)
        except ImportError:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", package], check=True
            )


def _download(repo: str, revision: str, target: Path) -> Path:
    """下载固定 revision 的快照到目标目录喵。

    输入:
        repo: HF 仓库 ID。
        revision: 固定 commit sha。
        target: 落盘目录。
    输出: 快照根目录 Path。
    预期: 用 `local_dir` 落成真实文件，缓存放 /kaggle/tmp，便于上传后整目录删除喵。
    """
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=str(target),
        )
    )


def _report(root: Path, slug: str) -> int:
    """打印文件清单、总字节数与文本主干形状喵。

    输入: 快照根目录与模型 slug。
    输出: 总字节数。
    预期: 缺关键文件或 config 字段时抛错，不带残缺快照上传喵。
    """
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"{{slug}} 下载目录为空喵")
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        print("[model]", slug, "file", path.relative_to(root).as_posix(), size, flush=True)
    print("[model]", slug, "files", len(files), "total_bytes", total, flush=True)
    names = {{path.name for path in files}}
    missing = [name for name in EXPECTED_FILES if name not in names]
    if missing:
        raise RuntimeError(f"{{slug}} 快照缺少关键文件 {{missing}}喵")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    print(
        "[model]",
        slug,
        "model_type",
        text.get("model_type"),
        "hidden",
        text.get("hidden_size"),
        "layers",
        text.get("num_hidden_layers"),
        flush=True,
    )
    return total


def _upload(handle: str, root: Path) -> None:
    """把目录发成私有 Model 的一个版本喵。

    输入: Model handle 与快照目录。
    输出: 无。
    预期: 模型不存在时自动创建，实例已存在时追加版本喵。
    """
    import kagglehub

    kagglehub.model_upload(
        handle,
        str(root),
        license_name=LICENSE,
        version_notes=VERSION_NOTES,
    )
    print("[model] uploaded", handle, flush=True)


def main() -> int:
    """逐个模型执行下载、校验、上传与清盘喵。"""
    _install_if_missing()
    os.environ.setdefault("HF_HOME", str(CACHE))
    shipped = 0
    for item in MODELS:
        repo, revision, slug, handle = (
            item["repo"],
            item["revision"],
            item["slug"],
            item["handle"],
        )
        target = WORK / slug
        print("[model] BEGIN", slug, repo, revision, flush=True)
        try:
            root = _download(repo, revision, target)
            total = _report(root, slug)
            _upload(handle, root)
            shipped += 1
            print("[model] DONE", slug, "bytes", total, flush=True)
        finally:
            shutil.rmtree(target, ignore_errors=True)
    print("[model] ALL_DONE", shipped, "of", len(MODELS), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_metadata(
    account: str,
    *,
    kernel_slug: str = KERNEL_SLUG,
    code_file: str = "runner.py",
) -> dict:
    """生成 CPU Kernel 元数据喵。

    输入:
        account: Kaggle 用户名。
        kernel_slug: Kernel slug。
        code_file: 入口文件名。
    输出:
        可直接写盘的字典。
    预期:
        关闭 GPU/TPU、不挂任何数据集或模型，只开联网；这台机器只做下载与上传喵。
    """
    return {
        "id": f"{account}/{kernel_slug}",
        "title": kernel_slug.replace("-", " ").title(),
        "code_file": code_file,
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


def render_runner(
    *,
    account: str,
    models: Sequence[tuple[str, str, str]] = MODELS,
    framework: str = FRAMEWORK,
    variation: str = VARIATION,
    license_name: str = LICENSE,
    version_notes: str = "",
) -> str:
    """生成自包含的 CPU 运行脚本喵。

    输入:
        account: Kaggle 用户名，用来拼 Model handle。
        models: `(HF 仓库, revision, 模型 slug)` 三元组序列。
        framework / variation: Kaggle Model 的框架与实例名。
    输出:
        可直接作为 `code_file` 的 Python 源码。
    预期:
        handle 全部由账号拼成，脚本里不出现本机路径喵。
    """
    payload = [
        {
            "repo": repo,
            "revision": revision,
            "slug": slug,
            "handle": f"{account}/{slug}/{framework}/{variation}",
        }
        for repo, revision, slug in models
    ]
    return RUNNER_TEMPLATE.format(
        models=json.dumps(payload, ensure_ascii=False),
        license=license_name,
        version_notes=version_notes or "HuggingFace bf16 原样快照喵",
    )


def stage_kernel(directory: Path, metadata: dict, runner: str) -> Path:
    """把元数据与脚本写进暂存目录喵。

    输入: 目标目录、元数据字典、脚本源码。
    输出: 写入后的目录。
    预期: 清空重建，只留两个文件，防止旧 runner 混进新 Kernel喵。
    """
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / str(metadata["code_file"])).write_text(runner, encoding="utf-8")
    return directory


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造命令行参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只生成不推送喵")
    parser.add_argument("--no-run", action="store_true", help="推送但不启动喵")
    parser.add_argument("--kernel-slug", default=KERNEL_SLUG)
    parser.add_argument("--framework", default=FRAMEWORK)
    parser.add_argument("--variation", default=VARIATION)
    parser.add_argument("--license", default=LICENSE)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """发现账号、生成 Kernel、按需推送喵。

    输入: 命令行参数（argv 为 None 时读 sys.argv）。
    输出: 进程退出码。
    预期: 推送后立刻启动；dry-run 只落盘不联网喵。
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi

    args = _parse_args(argv)
    api = KaggleApi()
    api.authenticate()
    account = api.get_config_value("username")
    if not account:
        raise RuntimeError("Kaggle CLI 没有用户名，请先登录喵")
    metadata = build_metadata(account, kernel_slug=args.kernel_slug)
    runner = render_runner(
        account=str(account),
        framework=args.framework,
        variation=args.variation,
        license_name=args.license,
    )
    stage = stage_kernel(STAGE, metadata, runner)
    print("[push] account", account, flush=True)
    print("[push] stage", stage, flush=True)
    for repo, revision, slug in MODELS:
        print(
            "[push] model",
            f"{account}/{slug}/{args.framework}/{args.variation}",
            "<-",
            f"{repo}@{revision[:8]}",
            flush=True,
        )
    if args.dry_run:
        print("[push] dry-run，只生成不推送喵", flush=True)
        return 0
    response = api.kernels_push(str(stage), no_run=args.no_run)
    print("[push] pushed:", response, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
