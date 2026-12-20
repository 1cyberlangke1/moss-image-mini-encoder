"""在 Kaggle 云端把挂载的训练数据逐文件上传到 Hugging Face 数据集仓库喵。

输入:
    - 挂载到 /kaggle/input 的 Kaggle 数据集（语料、原始快照、教师 13 片与 done）；
    - 私有 Kaggle 数据集里的 hf_token.txt，或环境变量 HF_TOKEN；
    - 命令行参数 `--only` 选择批次（corpus / raw / meta / shards / p0001..p0013）。
输出:
    - 目标 HF 仓库 `cyberlangke/moss-image-mini-encoder-dataset` 中对应文件；
    - 标准输出打印 BEGIN / OK / SKIP / FAIL 与吞吐统计喵。
预期:
    - 只读取只读挂载路径并流式上传，不把大文件复制进 /kaggle/working，不占本机磁盘；
    - 已存在且字节数一致的文件直接跳过，分批换会话续传；
    - 绝不打印 token，任何 token 读取失败都显式报错喵。
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_REPO_ID = "cyberlangke/moss-image-mini-encoder-dataset"
DEFAULT_OWNER = "cyberlangke"
DEFAULT_INPUT_ROOT = "/kaggle/input"
TOKEN_DATASET_SLUG = "moss-hf-upload-token"
TOKEN_FILE_NAME = "hf_token.txt"
CORPUS_SLUG = "moss-corpus"
DONE_SLUG = "moss-teacher-gpu-v1-done"
RAW_SLUGS = ("moss-raw-danbooru", "moss-raw-danbooru-cn", "moss-raw-wikidata")
TEACHER_PARTS = tuple(f"moss-teacher-gpu-v1-p{index:04d}" for index in range(1, 14))
REQUIRED_PACKAGES = (("huggingface_hub", "2.3.0"), ("hf_xet", "1.7.1"))

# Kaggle 上查到的精确字节数，用于上传前校验挂载文件没有被截断喵
CORPUS_SIZES = {"prompts.jsonl": 226_011_997, "manifest.json": 502}
RAW_FILES = (
    ("moss-raw-danbooru", "tags.jsonl", "raw/danbooru/tags.jsonl", 185_159_595),
    ("moss-raw-danbooru-cn", "tags.csv", "raw/danbooru-cn/tags.csv", 13_984_610),
    ("moss-raw-wikidata", "entities.jsonl", "raw/wikidata/entities.jsonl", 15_651_151),
)
DONE_SIZE = 2_861
SINK_SIZE = 16_512
META_BYTES = (
    71_609,
    109_994,
    187_155,
    372_461,
    1_049_385,
    1_629_775,
    2_550_255,
    2_866_429,
    3_224_911,
    4_214_737,
    4_320_711,
    4_972_344,
    2_920_083,
)
SINK_SUM_BYTES = 32_896
RAW_BYTES = (
    14_091_321_344,
    14_091_051_008,
    14_091_108_352,
    14_092_288_000,
    14_092_369_920,
    14_092_763_136,
    14_092_746_752,
    14_092_845_056,
    14_092_754_944,
    14_092_828_672,
    14_092_763_136,
    14_092_746_752,
    7_164_100_608,
)


@dataclass(frozen=True)
class UploadItem:
    """一个待上传文件喵。

    Attributes:
        slug: 源 Kaggle 数据集的 slug。
        source_name: 源数据集内的相对文件名。
        target_path: HF 数据集仓库内的目标路径。
        expected_bytes: 期望字节数，不匹配时拒绝上传。
        groups: 用于 `--only` 选择的组标签。
    """

    slug: str
    source_name: str
    target_path: str
    expected_bytes: int
    groups: tuple[str, ...]


def build_plan() -> tuple[UploadItem, ...]:
    """生成全部待上传文件的确定性清单喵。

    输入: 无。
    输出: 46 个 UploadItem 元组，顺序为语料 → 原始快照 → 教师 done/sink → 13 片。
    预期: 字节数之和为 176,741,432,405；任何新增或改名都需要同步改这里与测试喵。
    """
    items: list[UploadItem] = [
        UploadItem(
            CORPUS_SLUG,
            "prompts.jsonl",
            "corpus/prompts.jsonl",
            CORPUS_SIZES["prompts.jsonl"],
            ("corpus",),
        ),
        UploadItem(
            CORPUS_SLUG,
            "manifest.json",
            "corpus/manifest.json",
            CORPUS_SIZES["manifest.json"],
            ("corpus",),
        ),
    ]
    for slug, source_name, target_path, size in RAW_FILES:
        items.append(UploadItem(slug, source_name, target_path, size, ("raw",)))
    items.append(UploadItem(DONE_SLUG, "done.json", "teacher/done.json", DONE_SIZE, ("meta", "teacher")))
    items.append(UploadItem(DONE_SLUG, "sink.npy", "teacher/sink.npy", SINK_SIZE, ("meta", "teacher")))
    for index, slug in enumerate(TEACHER_PARTS, start=1):
        part = f"p{index:04d}"
        base = f"teacher/parts/{part}"
        items.append(
            UploadItem(slug, "meta.json", f"{base}/meta.json", META_BYTES[index - 1], ("meta", "teacher", part))
        )
        items.append(
            UploadItem(
                slug,
                "sink_sum.npy",
                f"{base}/sink_sum.npy",
                SINK_SUM_BYTES,
                ("meta", "teacher", part),
            )
        )
        items.append(
            UploadItem(
                slug,
                "teacher.raw",
                f"{base}/teacher.raw",
                RAW_BYTES[index - 1],
                ("shards", "teacher", part),
            )
        )
    return tuple(items)


def select_items(only: Sequence[str] | None) -> list[UploadItem]:
    """按 `--only` 选择待上传项喵。

    输入:
        only: 选择器列表（如 `["corpus"]`、`["p0001,p0002"]`）；空表示 all。
    输出:
        保持原顺序的子集列表。
    预期:
        支持 all/corpus/raw/meta/shards/teacher/p0001..p0013；
        未知选择器直接抛 ValueError，不静默返回空。
    """
    selectors: list[str] = []
    for raw in only or []:
        for part in str(raw).split(","):
            token = part.strip().lower()
            if token:
                selectors.append(token)
    if not selectors:
        selectors = ["all"]
    valid = {"all", "corpus", "raw", "meta", "shards", "teacher"}
    valid.update(f"p{index:04d}" for index in range(1, 14))
    unknown = sorted(set(selectors) - valid)
    if unknown:
        raise ValueError(f"未知 --only 选择器 {unknown}；可用 {sorted(valid)}喵")
    if "all" in selectors:
        return list(build_plan())
    wanted = set(selectors)
    return [item for item in build_plan() if wanted.intersection(item.groups)]


def required_slugs(only: Sequence[str] | None) -> list[str]:
    """返回某次上传需要的源 Kaggle 数据集 slug（保序去重）喵。

    输入: `--only` 选择器列表。
    输出: 源数据集 slug 列表，不含 token 数据集。
    预期: 只给 corpus 时只返回 moss-corpus；给 p0001 只返回对应分片喵。
    """
    seen: list[str] = []
    for item in select_items(only):
        if item.slug not in seen:
            seen.append(item.slug)
    return seen


def _version_of(module_name: str, distribution: str) -> str:
    """读取已安装包版本，缺失返回空串喵。"""
    try:
        module = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - 缺包时由调用方安装
        return ""
    version = getattr(module, "__version__", None)
    if version:
        return str(version)
    try:
        import importlib.metadata as metadata

        return metadata.version(distribution)
    except Exception:  # noqa: BLE001
        return ""


def ensure_dependencies() -> None:
    """确保 huggingface_hub 与 hf_xet 为锁定版本喵。

    输入: 无。
    输出: 无；缺失或版本不符时调用 pip 安装。
    预期: 固定到本仓库验证过的 2.3.0 / 1.7.1，避免上传接口行为漂移喵。
    """
    missing = [
        f"{module}=={wanted}"
        for module, wanted in REQUIRED_PACKAGES
        if _version_of(module, module.replace("_", "-")) != wanted
    ]
    if not missing:
        return
    print("[hf] 安装依赖", " ".join(missing), flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing],
        check=True,
    )


def find_source_dir(input_root: Path, owner: str, slug: str) -> Path | None:
    """在 Kaggle 挂载根目录里定位某个数据集的目录喵。

    输入: input_root、owner、slug。
    输出: 找到的目录 Path；找不到返回 None。
    预期: 先查新版 `datasets/<owner>/<slug>` 与旧的平挂载 `input/<slug>`，
          再用 rglob 兜底；不下载、不修改挂载目录喵。
    """
    root = Path(input_root)
    candidates = (
        root / "datasets" / owner / slug,
        root / slug,
        root / owner / slug,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    hits = sorted(path for path in root.rglob(slug) if path.is_dir())
    return hits[0] if hits else None


def resolve_token(token_file: str | None, input_root: Path, owner: str) -> str:
    """按优先级找到 HF 写 token，绝不打印其内容喵。

    输入:
        token_file: 显式 token 文件路径，可为空。
        input_root: Kaggle 输入挂载根目录。
        owner: 账号名，用于拼 token 数据集路径。
    输出:
        去掉首尾空白的 token 字符串。
    预期:
        优先级：显式文件 → 环境变量 HF_TOKEN → 挂载的 moss-hf-upload-token/hf_token.txt；
        全部失败时抛 FileNotFoundError喵。
    """
    if token_file:
        path = Path(token_file)
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
        raise FileNotFoundError(f"指定的 token 文件不存在或为空：{path}喵")
    env = os.environ.get("HF_TOKEN", "").strip()
    if env:
        return env
    root = Path(input_root)
    direct = (
        root / "datasets" / owner / TOKEN_DATASET_SLUG / TOKEN_FILE_NAME,
        root / TOKEN_DATASET_SLUG / TOKEN_FILE_NAME,
    )
    for path in direct:
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
    matches = [
        path
        for path in root.rglob(TOKEN_FILE_NAME)
        if path.is_file() and TOKEN_DATASET_SLUG in path.as_posix()
    ]
    if len(matches) == 1:
        value = matches[0].read_text(encoding="utf-8").strip()
        if value:
            return value
    raise FileNotFoundError("找不到 HF token：请挂载 moss-hf-upload-token 或设置 HF_TOKEN喵")


def query_remote_sizes(api, repo_id: str, targets: Sequence[str], token: str) -> dict[str, int]:
    """查询 HF 仓库里目标路径的现有文件大小喵。

    输入: HfApi 兼容对象、repo_id、目标路径序列、token。
    输出: {仓库路径: 字节数}，只包含真实存在的文件。
    预期: 按每批 50 条调用 get_paths_info，缺失路径忽略喵。
    """
    found: dict[str, int] = {}
    target_list = list(targets)
    for start in range(0, len(target_list), 50):
        chunk = target_list[start : start + 50]
        entries = api.get_paths_info(
            repo_id,
            chunk,
            repo_type="dataset",
            token=token,
        )
        for entry in entries:
            size = getattr(entry, "size", None)
            if size is not None:
                found[str(entry.path)] = int(size)
    return found


def _format_bytes(value: int) -> str:
    """把字节数格式化成便于日志阅读的字符串喵。"""
    if value >= 1_000_000_000:
        return f"{value / 1e9:.2f} GB"
    if value >= 1_000_000:
        return f"{value / 1e6:.2f} MB"
    return f"{value} B"


def run_upload(
    api,
    items: Sequence[UploadItem],
    *,
    input_root: Path,
    owner: str,
    repo_id: str,
    token: str,
    retries: int = 3,
    retry_wait: float = 15.0,
    sleep=time.sleep,
) -> dict[str, int]:
    """执行上传主循环并返回汇总喵。

    输入:
        api: HfApi 兼容对象（测试用假对象）。
        items: 待上传清单（已按 --only 选择）。
        input_root / owner: 挂载根与账号名。
        repo_id / token: 目标仓库与认证 token。
        retries / retry_wait: 单文件重试次数与基础退避秒数。
        sleep: 可注入的等待函数。
    输出:
        `uploaded` / `skipped` / `failed` / `bytes_uploaded` 四个计数。
    预期:
        每个文件先校验本地字节数，再与远端同路径字节数比较；一致跳过，
        否则单文件流式上传，失败按指数退避重试，绝不打印 token喵。
    """
    summary = {"uploaded": 0, "skipped": 0, "failed": 0, "bytes_uploaded": 0}
    total_targets = len(items)
    total_bytes = sum(item.expected_bytes for item in items)
    print(f"[hf] PLAN items={total_targets} bytes={total_bytes} ({_format_bytes(total_bytes)})喵", flush=True)
    remote = query_remote_sizes(api, repo_id, [item.target_path for item in items], token)
    source_cache: dict[str, Path | None] = {}
    for position, item in enumerate(items, start=1):
        prefix = f"[hf] ({position}/{total_targets})"
        if item.slug not in source_cache:
            source_cache[item.slug] = find_source_dir(Path(input_root), owner, item.slug)
        source_root = source_cache[item.slug]
        if source_root is None:
            print(f"{prefix} MISSING_DATASET {item.slug} target={item.target_path}喵", flush=True)
            summary["failed"] += 1
            continue
        source_path = source_root / item.source_name
        if not source_path.is_file():
            print(f"{prefix} MISSING_FILE {source_path}喵", flush=True)
            summary["failed"] += 1
            continue
        local_size = source_path.stat().st_size
        if local_size != item.expected_bytes:
            print(
                f"{prefix} SIZE_MISMATCH {source_path} got={local_size} want={item.expected_bytes}喵",
                flush=True,
            )
            summary["failed"] += 1
            continue
        if remote.get(item.target_path) == item.expected_bytes:
            print(
                f"{prefix} SKIP {item.target_path} bytes={local_size}喵",
                flush=True,
            )
            summary["skipped"] += 1
            continue
        print(
            f"{prefix} BEGIN {source_path} -> {item.target_path} bytes={local_size} "
            f"({_format_bytes(local_size)})喵",
            flush=True,
        )
        uploaded = False
        for attempt in range(1, retries + 1):
            started = time.monotonic()
            try:
                api.upload_file(
                    path_or_fileobj=str(source_path),
                    path_in_repo=item.target_path,
                    repo_id=repo_id,
                    repo_type="dataset",
                    token=token,
                    commit_message=f"上传 {item.target_path}喵",
                )
            except Exception as error:  # noqa: BLE001 - 网络/服务端错误都要重试
                elapsed = time.monotonic() - started
                print(
                    f"{prefix} FAIL attempt={attempt}/{retries} {item.target_path} "
                    f"{type(error).__name__}: {str(error)[:200]} elapsed={elapsed:.1f}s喵",
                    flush=True,
                )
                if attempt < retries:
                    wait = retry_wait * (2 ** (attempt - 1))
                    sleep(wait)
                continue
            elapsed = max(time.monotonic() - started, 1e-6)
            speed = local_size / elapsed / 1e6
            print(
                f"{prefix} OK {item.target_path} sep={elapsed:.1f}s speed={speed:.2f} MB/s喵",
                flush=True,
            )
            summary["uploaded"] += 1
            summary["bytes_uploaded"] += local_size
            uploaded = True
            break
        if not uploaded:
            summary["failed"] += 1
    print(
        f"[hf] DONE uploaded={summary['uploaded']} skipped={summary['skipped']} "
        f"failed={summary['failed']} bytes_uploaded={summary['bytes_uploaded']}喵",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造命令行参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--owner", default=DEFAULT_OWNER)
    parser.add_argument("--input-root", default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--token-file", default="")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="选择批次：corpus / raw / meta / shards / teacher / p0001..p0013 / all，可逗号分隔喵",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-wait", type=float, default=15.0)
    parser.add_argument("--plan-only", action="store_true", help="只打印文件清单与总字节数喵")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Kaggle 入口：选择批次并流式上传到 HF喵。"""
    args = _parse_args(argv)
    items = select_items(args.only)
    if args.plan_only:
        for item in items:
            print(
                f"PLAN {item.slug}/{item.source_name} -> {item.target_path} "
                f"bytes={item.expected_bytes}",
                flush=True,
            )
        total = sum(item.expected_bytes for item in items)
        print(f"PLAN_TOTAL files={len(items)} bytes={total} ({_format_bytes(total)})", flush=True)
        return 0
    if not items:
        print("[hf] 没有选中任何文件喵", flush=True)
        return 1
    ensure_dependencies()
    # 上传必须走官方站；镜像只能下载，上传会 404喵
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub import HfApi

    token = resolve_token(args.token_file, Path(args.input_root), args.owner)
    api = HfApi(token=token)
    who = api.whoami(token=token)
    total = sum(item.expected_bytes for item in items)
    print(
        f"[hf] login={who.get('name')} repo={args.repo_id} items={len(items)} "
        f"bytes={total} ({_format_bytes(total)})喵",
        flush=True,
    )
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=False,
        exist_ok=True,
        token=token,
    )
    summary = run_upload(
        api,
        items,
        input_root=Path(args.input_root),
        owner=args.owner,
        repo_id=args.repo_id,
        token=token,
        retries=max(1, args.retries),
        retry_wait=max(0.0, args.retry_wait),
    )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
