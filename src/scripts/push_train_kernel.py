"""一键推送 Kaggle 训练 Kernel：账号与数据集全部运行时发现，零硬编码喵。

输入:
    - 当前机器的 kaggle CLI 登录态（`kaggle config view` 能读到 username）；
    - 当前账号名下已建好的 `moss-corpus`、`moss-teacher-gpu-v1-pNNNN` 与
      `moss-teacher-gpu-v1-done` 数据集。
输出:
    - `push_kernel/train/` 下的 kernel-metadata.json 与自包含运行脚本；
    - 默认把 Kernel 推到 `<account>/moss-train-projection` 并立即启动。
预期:
    谁 clone 本仓库、用自己的 kaggle 登录、跑一次本脚本，就自动挂载**自己账号**的
    语料与教师分片并启动闭式投影拟合；不需要手填账号、不需要网页点 Add Data、
    不需要把 Kaggle 脚本写进 tmp/喵。

本文件只负责「发现 + 生成元数据 + 推送」，实际训练逻辑仍走仓库里的
`src/scripts/train_projection.py`，不复制一份喵。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Protocol, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STAGE = ROOT / "push_kernel" / "train"
CORPUS_SLUG = "moss-corpus"
TEACHER_PREFIX = "moss-teacher-gpu-v1-p"
DONE_SLUG = "moss-teacher-gpu-v1-done"
KERNEL_SLUG = "moss-train-projection"
PUBLIC_REPO = "https://github.com/1cyberlangke1/moss-image-mini-encoder.git"

# 自包含运行脚本：Kernel 只上传一个代码文件，所以依赖在启动时安装、
# 仓库在启动时 clone，绝不把本机路径或账号写进脚本喵。
RUNNER_TEMPLATE = '''\
"""Kaggle 训练 Kernel 入口：由 push_train_kernel.py 生成，禁止手改喵。

输入: Kernel 启动时自动挂载的语料与教师分片（/kaggle/input）。
输出: /kaggle/working 下的投影权重与统计。
预期: 先安装固定版本的运行依赖，再 clone 公开仓库，最后调用 train_projection.main喵。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = {repo_url!r}
REPO_DIR = Path("/kaggle/working/moss-image-mini-encoder")
PROJECTION_ARGS = json.loads({projection_args!r})
RUNTIME_PACKAGES = json.loads({runtime_packages!r})


def _run(command: list[str]) -> None:
    """执行子进程并把命令打到日志，失败时抛出喵。"""
    print("[train] $", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    """安装依赖、clone 仓库并调用闭式投影拟合喵。"""
    _run([sys.executable, "-m", "pip", "install", "-q", *RUNTIME_PACKAGES])
    if not (REPO_DIR / "src" / "scripts" / "train_projection.py").is_file():
        _run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    sys.path.insert(0, str(REPO_DIR / "src" / "scripts"))
    sys.path.insert(0, str(REPO_DIR / "src"))
    import train_projection

    argv = [
        "--input-root", "/kaggle/input",
        "--student", PROJECTION_ARGS["student"],
        "--output", PROJECTION_ARGS["output"],
        "--ridge-lambda", str(PROJECTION_ARGS["ridge_lambda"]),
        "--max-batch-tokens", str(PROJECTION_ARGS["max_batch_tokens"]),
        "--max-batch-prompts", str(PROJECTION_ARGS["max_batch_prompts"]),
        "--checkpoint-every", str(PROJECTION_ARGS["checkpoint_every"]),
    ]
    if PROJECTION_ARGS.get("limit_prompts") is not None:
        argv += ["--limit-prompts", str(PROJECTION_ARGS["limit_prompts"])]
    print("[train] argv:", " ".join(argv), flush=True)
    return train_projection.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
'''


class DatasetItem(Protocol):
    """kaggle 数据集列表项的最小字段，便于单元测试注入假对象喵。"""

    ref: str
    total_bytes: int
    current_version_number: int


class DatasetResponse(Protocol):
    """kaggle 数据集分页响应的最小字段喵。"""

    datasets: Sequence[DatasetItem]
    next_page_token: str | None


class KaggleLike(Protocol):
    """本脚本用到的 kaggle API 子集喵。"""

    def dataset_list_with_response(self, **kwargs) -> DatasetResponse: ...

    def get_config_value(self, key: str) -> str | None: ...

    def kernels_push(self, folder: str, **kwargs) -> object: ...


def current_username(api: KaggleLike) -> str:
    """从 kaggle 登录态读用户名，绝不写死喵。

    输入: 已 authenticate 的 api 对象。
    输出: 非空用户名字符串。
    预期: 未登录时显式报错，而不是退回某个默认账号喵。
    """
    user = api.get_config_value("username")
    if not user:
        raise RuntimeError("Kaggle CLI 没有用户名，请先 `kaggle auth login`喵")
    return str(user)


def discover_owned(
    api: KaggleLike, account: str, prefix: str, *, search: str | None = None
) -> list[str]:
    """分页发现当前账号名下指定前缀的数据集，按引用排序喵。

    输入:
        api: kaggle 客户端。
        account: 当前账号。
        prefix: 数据集 slug 前缀。
        search: 传给 API 的搜索词（可选，仅缩小返回量）。
    输出: `['owner/slug', ...]`，去重升序。
    预期: 只保留 owner 正好等于当前账号的项，避免挂到别人的同名数据集喵。
    """
    refs: list[str] = []
    page_token: str | None = None
    while True:
        kwargs: dict = {"mine": True, "page_size": 200, "page_token": page_token}
        if search:
            kwargs["search"] = search
        response = api.dataset_list_with_response(**kwargs)
        for item in response.datasets or []:
            ref = str(item.ref)
            if "/" not in ref:
                continue
            owner, slug = ref.split("/", 1)
            if owner == account and slug.startswith(prefix):
                refs.append(ref)
        page_token = getattr(response, "next_page_token", None)
        if not page_token:
            break
    return sorted(set(refs))


def _require_nonempty(ref: str, label: str, item: DatasetItem) -> None:
    """确认数据集已有非零文件，避免把空壳挂进 Kernel喵。"""
    size = int(getattr(item, "total_bytes", 0) or 0)
    version = int(getattr(item, "current_version_number", 0) or 0)
    if size <= 0 or version <= 0:
        raise RuntimeError(f"{label} {ref} 还是空数据集，拒绝挂载喵")


def collect_training_sources(
    api: KaggleLike, account: str
) -> tuple[str, list[str], str]:
    """收集语料、连续教师分片与完成索引，全部来自当前账号喵。

    输入: kaggle 客户端与当前账号。
    输出: `(corpus_ref, part_refs, done_ref)`。
    预期:
        - 教师分片必须从 p0001 开始连续，缺片直接失败；
        - 语料与完成索引必须存在且非空；
        - 返回顺序仅由 slug 序号决定，与 API 返回顺序无关喵。
    """
    corpus = discover_owned(api, account, CORPUS_SLUG)
    if corpus != [f"{account}/{CORPUS_SLUG}"]:
        raise RuntimeError(f"缺少语料数据集 {account}/{CORPUS_SLUG}喵")

    parts: list[tuple[int, str]] = []
    pattern = re.compile(rf"^{re.escape(TEACHER_PREFIX)}(\d{{4}})$")
    for ref in discover_owned(api, account, TEACHER_PREFIX):
        slug = ref.split("/", 1)[1]
        match = pattern.fullmatch(slug)
        if match is None:
            raise RuntimeError(f"教师分片 slug 不符合 pNNNN：{ref}喵")
        parts.append((int(match.group(1)), ref))
    parts.sort()
    indices = [index for index, _ in parts]
    if indices != list(range(1, len(parts) + 1)):
        raise RuntimeError(f"教师分片不是从 p0001 开始的连续序列：{indices}喵")
    if not parts:
        raise RuntimeError("当前账号下没有任何教师分片喵")

    done = discover_owned(api, account, DONE_SLUG)
    if done != [f"{account}/{DONE_SLUG}"]:
        raise RuntimeError(f"缺少完成索引 {account}/{DONE_SLUG}喵")

    return corpus[0], [ref for _, ref in parts], done[0]


def build_kernel_metadata(
    account: str,
    *,
    sources: Iterable[str],
    kernel_slug: str = KERNEL_SLUG,
    code_file: str = "kaggle_train.py",
) -> dict:
    """生成 Kernel 元数据：GPU、联网、自动挂载全部训练来源喵。

    输入: 当前账号、数据集引用、Kernel slug 与代码文件名。
    输出: 可直接写盘的字典。
    预期: 不包含任何硬编码账号；`dataset_sources` 即平台启动前自动挂载的清单喵。
    """
    return {
        "id": f"{account}/{kernel_slug}",
        "title": "MOSS Train Projection",
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image_pinning_type": "latest",
        "dataset_sources": list(sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def render_runner(
    *,
    student: str,
    output: str,
    ridge_lambda: float,
    max_batch_tokens: int,
    max_batch_prompts: int,
    checkpoint_every: int,
    limit_prompts: int | None,
    runtime_packages: Sequence[str],
    repo_url: str = PUBLIC_REPO,
) -> str:
    """生成自包含 Kernel 脚本，账号与挂载清单都不进脚本喵。

    输入: 投影拟合参数与运行依赖列表。
    输出: 可直接作为 `code_file` 的 Python 源码。
    预期: 脚本只依赖公开仓库地址和 /kaggle/input 自动挂载，不出现用户名喵。
    """
    projection_args = json.dumps(
        {
            "student": student,
            "output": output,
            "ridge_lambda": ridge_lambda,
            "max_batch_tokens": max_batch_tokens,
            "max_batch_prompts": max_batch_prompts,
            "checkpoint_every": checkpoint_every,
            "limit_prompts": limit_prompts,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return RUNNER_TEMPLATE.format(
        repo_url=repo_url,
        projection_args=projection_args,
        runtime_packages=json.dumps(list(runtime_packages), ensure_ascii=False),
    )


def stage_kernel(directory: Path, metadata: dict, runner: str) -> Path:
    """把元数据与脚本写到仓库内暂存目录，不碰 tmp/喵。

    输入: 目标目录、元数据字典、运行脚本源码。
    输出: 写入后的目录路径。
    预期: 目录被清空重建，只留下这两个文件，避免旧文件混进 Kernel喵。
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
    """构造一键推送参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只发现与生成，不推送喵")
    parser.add_argument("--no-run", action="store_true", help="推送但不立即运行喵")
    parser.add_argument("--kernel-slug", default=KERNEL_SLUG)
    parser.add_argument("--student", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--output", default="/kaggle/working/projection.safetensors")
    parser.add_argument("--ridge-lambda", type=float, default=10000.0)
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-prompts", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--limit-prompts", type=int)
    parser.add_argument(
        "--runtime-packages",
        default="transformers==5.21.0,tokenizers==0.23.3,comfy-kitchen==0.2.40",
        help="逗号分隔的启动依赖，默认钉到教师运行时同版本喵",
    )
    args = parser.parse_args(argv)
    if args.ridge_lambda < 0:
        parser.error("--ridge-lambda 必须非负喵")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """发现账号与数据集，生成 Kernel，按需推送并启动喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    args = _parse_args(argv)
    api = KaggleApi()
    api.authenticate()
    account = current_username(api)
    corpus, parts, done = collect_training_sources(api, account)
    sources = [corpus, *parts, done]
    metadata = build_kernel_metadata(
        account, sources=sources, kernel_slug=args.kernel_slug
    )
    packages = [item.strip() for item in args.runtime_packages.split(",") if item.strip()]
    runner = render_runner(
        student=args.student,
        output=args.output,
        ridge_lambda=args.ridge_lambda,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_prompts=args.max_batch_prompts,
        checkpoint_every=args.checkpoint_every,
        limit_prompts=args.limit_prompts,
        runtime_packages=packages,
    )
    stage = stage_kernel(STAGE, metadata, runner)
    print(f"[push] account={account}喵")
    print(f"[push] stage={stage}喵")
    print(f"[push] datasets={len(sources)} -> {json.dumps(sources, ensure_ascii=False)}喵")
    if args.dry_run:
        print("[push] dry-run，只生成不推送喵")
        return 0
    response = api.kernels_push(str(stage), no_run=args.no_run)
    print(f"[push] pushed: {response}喵")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
