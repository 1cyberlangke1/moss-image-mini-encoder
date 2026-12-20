"""推送 Kaggle CPU 上传 Kernel：在云端把训练数据逐文件传到 HF 数据集仓库喵。

输入:
    - `--only` 选择批次（corpus / raw / meta / shards / teacher / p0001..p0013 / all）；
    - 本机 Kaggle 登录态（只取账号名）与上传器源码 `hf_dataset_upload.py`。
输出:
    - `push_kernel/hf_dataset/<slug>/` 下的 kernel-metadata.json 与自包含 runner.py；
    - 默认立即推送并运行 CPU Kernel；`--dry-run` 只落盘。
预期:
    - 只挂载本次批次需要的源数据集与私有 token 数据集 `moss-hf-upload-token`；
    - 本机不下载任何训练数据，Kernel 运行时从 /kaggle/input 直接上传到 HF喵。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
UPLOADER = HERE / "hf_dataset_upload.py"
STAGE_ROOT = ROOT / "push_kernel" / "hf_dataset"
DEFAULT_KERNEL_SLUG = "moss-hf-dataset-upload"
DEFAULT_REPO_ID = "cyberlangke/moss-image-mini-encoder-dataset"
TOKEN_DATASET_SLUG = "moss-hf-upload-token"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hf_dataset_upload import select_items  # noqa: E402

RUNNER_TEMPLATE = '''\
"""Kaggle CPU 入口：把挂载的训练数据上传到 HF 数据集仓库喵。

输入: 下方 UPLOADER_SOURCE 是本地 hf_dataset_upload.py 的完整源码。
输出: /kaggle/working/hf_dataset_upload.py 与 HF 仓库里的上传结果。
预期: 只挂载选中的 Kaggle 数据集与私有 token 数据集，全程不落本机喵。
"""

from __future__ import annotations

import sys
from pathlib import Path

UPLOADER_SOURCE = {uploader_source!r}
UPLOAD_ARGS = {upload_args!r}


def main() -> int:
    """写上传器源码到工作目录并调用它喵。"""
    target = Path("/kaggle/working/hf_dataset_upload.py")
    target.write_text(UPLOADER_SOURCE, encoding="utf-8")
    sys.path.insert(0, str(target.parent))
    import hf_dataset_upload

    return hf_dataset_upload.main(UPLOAD_ARGS)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def dataset_sources(
    account: str,
    *,
    only: Sequence[str] | None = None,
    token_slug: str = TOKEN_DATASET_SLUG,
) -> list[str]:
    """按批次生成 Kernel 的 `dataset_sources` 喵。

    输入:
        account: Kaggle 账号名。
        only: 选择器列表；空表示全量。
        token_slug: 私有 HF token 数据集 slug。
    输出:
        去重保序的 `owner/slug` 列表，最后一项是 token 数据集。
    预期:
        只挂本次选中的源数据集，例如 `--only corpus` 只挂语料与 token 两个喵。
    """
    refs: list[str] = []
    for item in select_items(only):
        ref = f"{account}/{item.slug}"
        if ref not in refs:
            refs.append(ref)
    token_ref = f"{account}/{token_slug}"
    if token_ref not in refs:
        refs.append(token_ref)
    return refs


def upload_args(
    *,
    repo_id: str = DEFAULT_REPO_ID,
    owner: str = "",
    only: Sequence[str] | None = None,
    retries: int = 3,
) -> list[str]:
    """生成 runner 内传给 `hf_dataset_upload.main` 的参数列表喵。

    输入: repo_id、owner、only 选择器、重试次数。
    输出: 命令行参数列表。
    预期: owner 为空时不传 `--owner`，由上传器使用默认账号喵。
    """
    args = ["--repo-id", repo_id, "--retries", str(retries)]
    if owner:
        args.extend(["--owner", owner])
    for value in only or []:
        args.extend(["--only", value])
    return args


def render_runner(
    *,
    uploader_source: str,
    args: Sequence[str],
) -> str:
    """生成自包含的 Kaggle runner 源码喵。

    输入: 上传器源码全文与参数列表。
    输出: 可直接作为 `code_file` 的 Python 源码。
    预期: 源码里只内嵌脚本，不内嵌 token、权重或任何训练数据喵。
    """
    return RUNNER_TEMPLATE.format(
        uploader_source=uploader_source,
        upload_args=list(args),
    )


def build_metadata(
    account: str,
    *,
    only: Sequence[str] | None = None,
    kernel_slug: str = DEFAULT_KERNEL_SLUG,
    code_file: str = "runner.py",
) -> dict:
    """生成 CPU Kernel 元数据字典喵。

    输入: account、only、kernel_slug、code_file。
    输出: 可直接写成 kernel-metadata.json 的字典。
    预期: CPU、不占加速器配额；私有 Kernel；只挂本批源数据集与 token 数据集喵。
    """
    refs = dataset_sources(account, only=only)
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
        "dataset_sources": refs,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def stage_kernel(directory: Path, metadata: dict, runner: str) -> Path:
    """把元数据与 runner 写进暂存目录喵。

    输入: 目标目录、元数据字典、runner 源码。
    输出: 写入后的目录。
    预期: 清空重建，只保留 kernel-metadata.json 与 code_file 两个文件喵。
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
    """构造推送命令行参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="上传批次：corpus / raw / meta / shards / teacher / p0001..p0013 / all，可重复喵",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="只生成并验证暂存目录，不推送喵")
    parser.add_argument("--no-run", action="store_true", help="推送成新版本但不启动喵")
    return parser.parse_args(argv)


def _authenticate():
    """加载 Kaggle API 并按需注入系统信任库喵。"""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def main(argv: Sequence[str] | None = None) -> int:
    """生成暂存目录并按需推送 Kernel喵。"""
    args = _parse_args(argv)
    items = select_items(args.only)
    if not items:
        print("[push] 没有选中任何文件喵", flush=True)
        return 1
    api = _authenticate()
    account = str(api.get_config_value("username") or "")
    if not account:
        raise RuntimeError("Kaggle CLI 没有用户名，请先登录喵")
    total = sum(item.expected_bytes for item in items)
    metadata = build_metadata(account, only=args.only, kernel_slug=args.kernel_slug)
    runner = render_runner(
        uploader_source=UPLOADER.read_text(encoding="utf-8"),
        args=upload_args(
            repo_id=args.repo_id,
            owner=account,
            only=args.only,
            retries=args.retries,
        ),
    )
    stage = stage_kernel(STAGE_ROOT / args.kernel_slug, metadata, runner)
    print(
        f"[push] stage={stage} kernel={metadata['id']} files={len(items)} "
        f"bytes={total} sources={len(metadata['dataset_sources'])}喵",
        flush=True,
    )
    for ref in metadata["dataset_sources"]:
        print("[push] source", ref, flush=True)
    if args.dry_run:
        print("[push] dry-run，只生成不推送喵", flush=True)
        return 0
    response = api.kernels_push(str(stage), no_run=args.no_run)
    print("[push] pushed:", response, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
