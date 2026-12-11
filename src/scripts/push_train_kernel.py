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

# Kernel 会 clone 公开仓库，但本地工作区可能领先远端；把这些文件随 Kernel 内嵌，
# clone 后覆盖，保证 Kaggle 跑的就是当前实现，不依赖 GitHub 推送喵。
PACKAGE_ROOT = "src/moss_small_encoder"
# 脚本层单独列出；包内所有 .py 由 _overlay_paths 自动收集，避免手写清单漏模块喵
SCRIPT_FILES = (
    "src/scripts/train_projection.py",
    "src/scripts/train_lora.py",
    "src/scripts/train_pipeline.py",
    "src/scripts/tpu_selfcheck.py",
    "src/scripts/fetch_moss_text_embedder.py",
)


def _overlay_paths(root: Path) -> list[str]:
    """列出要内嵌进 Kernel 的源码路径喵。

    输入:
        root: 仓库根目录。
    输出:
        相对路径列表（统一 `/` 分隔）：`src/moss_small_encoder` 下全部 `.py`
        加上 `SCRIPT_FILES`。
    预期:
        包内新增模块自动被覆盖，不再依赖手写白名单；缺文件由
        `collect_source_overlay` 显式报错喵。
    """
    package = Path(root) / PACKAGE_ROOT
    paths = [
        str(path.relative_to(root)).replace("\\", "/")
        for path in sorted(package.rglob("*.py"))
    ]
    return paths + list(SCRIPT_FILES)


OVERLAY_FILES = _overlay_paths(ROOT)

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
import time
from pathlib import Path

REPO_URL = {repo_url!r}
REPO_DIR = Path("/kaggle/working/moss-image-mini-encoder")
PROJECTION_ARGS = json.loads({projection_args!r})
PROJECTION_SWEEP = json.loads({projection_sweep!r})
PIPELINE_ARGS = json.loads({pipeline_args!r})
SOURCE_OVERLAY = {source_overlay!r}
RUNTIME_PACKAGES = json.loads({runtime_packages!r})
CPU_WORLD_SIZE = {cpu_world_size!r}
ENTRY = {entry!r}
SWEEP_LIMIT = {sweep_limit!r}
SWEEP_LIMIT_FROM = {sweep_limit_from!r}
RUNTIME_DATASET = {runtime_dataset!r}
READY_ENV_KEY = "MOSS_RUNTIME_READY"


def _run(command: list[str]) -> None:
    """执行子进程并把命令打到日志，失败时抛出喵。"""
    print("[train] $", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _print_env() -> None:
    """打印一次系统环境底稿：任何 GPU 脚本开头都要留这一份喵。

    输入: 无。
    输出: 标准输出若干行。
    预期: 解释器、torch 与 CUDA 构建版本、每张卡的算力与显存、关键包版本、驱动与 nvcc 版本喵。
    """
    import torch

    print("=" * 20, "ENV", "=" * 20, flush=True)
    print("python", sys.version.split()[0], flush=True)
    print("torch", torch.__version__, "cuda_build", torch.version.cuda, flush=True)
    print(
        "cuda_available", torch.cuda.is_available(),
        "devices", torch.cuda.device_count(), flush=True,
    )
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"gpu{{index}} {{props.name}} cap{{props.major}}.{{props.minor}} "
            f"{{props.total_memory / 2**30:.2f}}GiB", flush=True,
        )
    for module in ("transformers", "tokenizers", "safetensors"):
        try:
            print(module, __import__(module).__version__, flush=True)
        except Exception:
            print(module, "absent", flush=True)
    for command in (
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        ["nvcc", "--version"],
    ):
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            lines = ((result.stdout or "") + (result.stderr or "")).strip().splitlines()
            head = lines[-1] if command[0] == "nvcc" and lines else (lines[0] if lines else "empty")
            print(command[0], "|", head, flush=True)
        except Exception as error:  # noqa: BLE001 - 环境打印失败不能中断训练
            print(command[0], "failed", type(error).__name__, flush=True)
    print("=" * 45, flush=True)


def _resolve_student(source: str) -> str:
    """把 Kaggle 模型挂载解析到含 config.json 的目录喵。

    输入:
        source: 预期挂载路径或 HuggingFace 仓库 ID。
    输出:
        含 `config.json` 的本地目录，或原 HF ID。
    预期:
        绝对路径在挂载层级与大小写不一致时，按 instance slug 在
        `/kaggle/input` 下唯一匹配；找不到就直接失败，不静默联网喵。
    """
    path = Path(source)
    if path.is_dir() and (path / "config.json").is_file():
        return str(path)
    if not source.startswith("/"):
        return source
    slug = path.name.lower()
    matches = [
        config.parent
        for config in Path("/kaggle/input").rglob("config.json")
        if slug and slug in str(config.parent).lower()
    ]
    if len(matches) == 1:
        return str(matches[0])
    entries = sorted(path.name for path in Path("/kaggle/input").iterdir())
    raise FileNotFoundError(
        f"找不到学生模型目录 {{source}}，候选 "
        f"{{[str(item) for item in matches[:5]]}}，input 顶层={{entries}}喵"
    )


def _projection_sweep() -> int:
    """逐档扫描投影批预算并打印每档真实吞吐喵。

    输入:
        模块常量 PROJECTION_SWEEP，每项含 batch_tokens / max_prompts / max_padded。
    输出:
        进程退出码；train_projection 的原始日志逐档透传到标准输出。
    预期:
        只改批预算、其余参数一致，便于横向比较；每档产物写独立临时文件喵。
    """
    import train_projection

    base = [
        "--input-root", "/kaggle/input",
        "--student", PROJECTION_ARGS["student"],
        "--dtype", PROJECTION_ARGS["dtype"],
        "--device", str(PROJECTION_ARGS.get("device") or "auto"),
        "--ridge-lambda", str(PROJECTION_ARGS["ridge_lambda"]),
        "--checkpoint-every", "0",
        "--round-batches", str(PROJECTION_ARGS.get("round_batches", 400)),
        "--limit-prompts", str(SWEEP_LIMIT),
        "--limit-from", SWEEP_LIMIT_FROM,
    ]
    for index, config in enumerate(PROJECTION_SWEEP, start=1):
        print(
            "[sweep] BEGIN", index, "/", len(PROJECTION_SWEEP),
            json.dumps(config, ensure_ascii=False), "喵", flush=True,
        )
        started = time.perf_counter()
        code = train_projection.main(
            base
            + [
                "--output", "/kaggle/working/sweep/proj_" + str(index) + ".safetensors",
                "--max-batch-tokens", str(config["batch_tokens"]),
                "--max-batch-prompts", str(config["max_prompts"]),
                "--max-padded-tokens", str(config["max_padded"]),
            ]
        )
        print(
            "[sweep] END", index, "code=", code,
            "wall=", round(time.perf_counter() - started, 1), "s喵", flush=True,
        )
    return 0


def _prepare_repo() -> None:
    """clone 公开仓库并把当前工作区源码覆盖上去喵。

    输入: 无（仓库地址与覆盖表来自常量）。
    输出: 无。
    预期: 仓库已存在时只覆盖文件，不重复 clone；覆盖后打印文件数喵。
    """
    if not (REPO_DIR / "src" / "scripts" / "train_projection.py").is_file():
        _run(
            [
                "git", "clone", "--depth", "1", "--branch", "dev",
                REPO_URL, str(REPO_DIR),
            ]
        )
    for relative, content in SOURCE_OVERLAY.items():
        target = REPO_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print("[train] overlay", len(SOURCE_OVERLAY), "files喵", flush=True)


def _bootstrap_runtime() -> int | None:
    """挂环境数据集时，用解包后的 site-packages 重跑本脚本喵。

    输入: 无（RUNTIME_DATASET 常量与 READY 标记）。
    输出: 子进程退出码；无需重跑时返回 None。
    预期: 父进程解包并重启，子进程看到 READY 标记后直接继续，
          这样 torch 第一次导入就发生在 runtime 环境里喵。
    """
    if not RUNTIME_DATASET or os.environ.get(READY_ENV_KEY) == "1":
        return None
    sys.path.insert(0, str(REPO_DIR / "src"))
    from moss_small_encoder.train.runtime_bundle import prepare_runtime

    runtime, environment = prepare_runtime(destination="/kaggle/tmp/moss-runtime")
    print("[runtime] site-packages", runtime, flush=True)
    environment[READY_ENV_KEY] = "1"
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], env=environment
    ).returncode


def main() -> int:
    """安装依赖、clone 仓库并调用闭式投影拟合喵。"""
    if RUNTIME_DATASET and os.environ.get(READY_ENV_KEY) != "1":
        _prepare_repo()
        code = _bootstrap_runtime()
        if code is not None:
            return code
    _print_env()
    if CPU_WORLD_SIZE > 1:
        os.environ.setdefault("PROJECTION_NPROC", str(CPU_WORLD_SIZE))
    if os.environ.get(READY_ENV_KEY) != "1":
        _run([sys.executable, "-m", "pip", "install", "-q", *RUNTIME_PACKAGES])
    _prepare_repo()
    sys.path.insert(0, str(REPO_DIR / "src" / "scripts"))
    sys.path.insert(0, str(REPO_DIR / "src"))
    if PROJECTION_ARGS.get("device") == "xla":
        os.environ.setdefault("PJRT_DEVICE", "TPU")
    if ENTRY == "selfcheck":
        import tpu_selfcheck

        return tpu_selfcheck.main()
    if ENTRY == "projection-sweep":
        return _projection_sweep()
    if ENTRY == "pipeline":
        import train_pipeline

        student = _resolve_student(PROJECTION_ARGS["student"])
        projection_spec = dict(PROJECTION_ARGS)
        projection_spec["student"] = student
        lora_spec = dict(PIPELINE_ARGS)
        lora_spec["student"] = student
        if lora_spec.pop("fetch_moss", False):
            # MOSS 文本 embedder 是功能损失的参照，Kernel 里现场取，不随镜像分发喵
            moss_dir = Path(
                lora_spec.get("moss_model") or "/kaggle/working/moss_text_embedder"
            )
            if not (moss_dir / "transformer" / "model.safetensors").is_file():
                _run(
                    [
                        sys.executable,
                        str(REPO_DIR / "src" / "scripts" / "fetch_moss_text_embedder.py"),
                        "--output-dir", str(moss_dir),
                    ]
                )
            lora_spec["moss_model"] = str(moss_dir)
        return train_pipeline.main(
            [
                "--projection-json", json.dumps(projection_spec, ensure_ascii=False),
                "--lora-json", json.dumps(lora_spec, ensure_ascii=False),
            ]
        )
    import torch
    import transformers

    print(
        f"[env] torch={{torch.__version__}} cuda={{torch.cuda.is_available()}} "
        f"devices={{torch.cuda.device_count()}} "
        f"transformers={{transformers.__version__}}喵",
        flush=True,
    )
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            print(
                f"[env] gpu{{index}}={{props.name}} "
                f"total={{total / 2**30:.1f}}GiB "
                f"free={{free / 2**30:.1f}}GiB喵",
                flush=True,
            )
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        print(
            f"[train] inputs={{sorted(path.name for path in input_root.iterdir())}}喵",
            flush=True,
        )
    import train_projection

    student = _resolve_student(PROJECTION_ARGS["student"])
    print(f"[train] student={{student}}喵", flush=True)
    argv = [
        "--input-root", "/kaggle/input",
        "--student", student,
        "--output", PROJECTION_ARGS["output"],
        "--dtype", PROJECTION_ARGS["dtype"],
        "--device", str(PROJECTION_ARGS.get("device") or "auto"),
        "--ridge-lambda", str(PROJECTION_ARGS["ridge_lambda"]),
        "--max-batch-tokens", str(PROJECTION_ARGS["max_batch_tokens"]),
        "--max-batch-prompts", str(PROJECTION_ARGS["max_batch_prompts"]),
        "--max-padded-tokens", str(PROJECTION_ARGS["max_padded_tokens"]),
        "--checkpoint-every", str(PROJECTION_ARGS["checkpoint_every"]),
        "--round-batches", str(PROJECTION_ARGS.get("round_batches", 400)),
    ]
    if PROJECTION_ARGS.get("limit_prompts") is not None:
        argv += ["--limit-prompts", str(PROJECTION_ARGS["limit_prompts"])]
        argv += ["--limit-from", str(PROJECTION_ARGS.get("limit_from", "head"))]
    if PROJECTION_ARGS.get("auto_batch"):
        argv += [
            "--auto-batch",
            "--auto-batch-fraction",
            str(PROJECTION_ARGS["auto_batch_fraction"]),
        ]
    if PROJECTION_ARGS.get("state_dataset"):
        argv += [
            "--state-dataset", PROJECTION_ARGS["state_dataset"],
            "--state-upload-every", str(PROJECTION_ARGS["state_upload_every"]),
        ]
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
    api: KaggleLike, account: str, extra: Sequence[str] = ()
) -> tuple[str, list[str], str]:
    """收集语料、连续教师分片与完成索引，全部来自当前账号喵。

    输入:
        api: kaggle 客户端。
        account: 当前账号。
        extra: 显式补片引用；只接受当前账号下 `moss-teacher-gpu-v1-pNNNN`。
    输出: `(corpus_ref, part_refs, done_ref)`。
    预期:
        - 教师分片必须从 p0001 开始连续，缺片直接失败；
        - 列表接口漏掉的分片可由 `extra` 补齐；
        - 语料与完成索引必须存在且非空喵。
    """
    corpus = discover_owned(api, account, CORPUS_SLUG)
    if corpus != [f"{account}/{CORPUS_SLUG}"]:
        raise RuntimeError(f"缺少语料数据集 {account}/{CORPUS_SLUG}喵")

    refs = set(discover_owned(api, account, TEACHER_PREFIX))
    for ref in extra:
        owner, _, slug = str(ref).partition("/")
        if owner == account and slug.startswith(TEACHER_PREFIX):
            refs.add(str(ref))
    parts: list[tuple[int, str]] = []
    pattern = re.compile(rf"^{re.escape(TEACHER_PREFIX)}(\d{{4}})$")
    for ref in sorted(refs):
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
    model_sources: Iterable[str] = (),
    enable_gpu: bool = True,
    kernel_slug: str = KERNEL_SLUG,
    code_file: str = "kaggle_train.py",
    enable_tpu: bool = False,
    machine_shape: str = "",
) -> dict:
    """生成 Kernel 元数据：自动挂载训练来源与学生模型喵。

    输入:
        account: Kaggle 用户名。
        sources: 语料与教师分片等 Dataset 引用。
        model_sources: Kaggle Model 引用，按 `owner/model/framework/instance/version`。
        enable_gpu: True 用 T4×2，False 用 CPU 做环境预检。
        enable_tpu: True 时开 TPU，并关闭 GPU喵。
        machine_shape: 覆盖机器形状；TPU 用 `Tpu1VmV38`喵。
    输出:
        可直接写盘的字典。
    预期:
        不包含任何硬编码账号；GPU 与 TPU 都关闭时不写 `machine_shape`喵。
    """
    metadata = {
        "id": f"{account}/{kernel_slug}",
        "title": kernel_slug.replace("-", " ").title(),
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(enable_gpu) and not enable_tpu,
        "enable_tpu": bool(enable_tpu),
        "enable_internet": True,
        "docker_image_pinning_type": "latest",
        "dataset_sources": list(sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": list(model_sources),
    }
    if enable_tpu:
        metadata["machine_shape"] = machine_shape or "Tpu1VmV38"
    elif enable_gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    return metadata


def collect_source_overlay(root: Path) -> dict[str, str]:
    """收集当前工作区里 Kernel 需要的源码，供 clone 后覆盖喵。

    输入:
        root: 仓库根目录。
    输出:
        `相对路径 -> 源码文本`，路径统一用 `/`。
    预期:
        缺任何一个文件立即失败，避免 Kernel 静默跑旧代码喵。
    """
    overlay: dict[str, str] = {}
    for relative in OVERLAY_FILES:
        path = Path(root) / relative
        if not path.is_file():
            raise FileNotFoundError(f"覆盖源码缺少 {path}喵")
        overlay[relative] = path.read_text(encoding="utf-8")
    return overlay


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
    dtype: str = "bfloat16",
    max_padded_tokens: int = 0,
    auto_batch: bool = False,
    auto_batch_fraction: float = 0.85,
    state_dataset: str = "",
    state_upload_every: int = 2,
    source_overlay: dict[str, str] | None = None,
    repo_url: str = PUBLIC_REPO,
    cpu_world_size: int = 0,
    round_batches: int = 400,
    limit_from: str = "head",
    device: str = "auto",
    entry: str = "projection",
    projection_sweep: Sequence[dict] = (),
    sweep_limit: int = 4000,
    sweep_limit_from: str = "tail",
    pipeline_args: dict | None = None,
    runtime_dataset: str = "",
) -> str:
    """生成自包含 Kernel 脚本，账号与挂载清单都不进脚本喵。

    输入:
        投影拟合参数、学生加载精度与运行依赖列表。
    输出:
        可直接作为 `code_file` 的 Python 源码。
    预期:
        脚本只依赖公开仓库地址和 /kaggle/input 自动挂载，不出现用户名喵。
    """
    projection_args = json.dumps(
        {
            "student": student,
            "output": output,
            "dtype": dtype,
            "device": str(device),
            "ridge_lambda": ridge_lambda,
            "max_batch_tokens": max_batch_tokens,
            "max_batch_prompts": max_batch_prompts,
            "max_padded_tokens": max_padded_tokens,
            "auto_batch": bool(auto_batch),
            "auto_batch_fraction": auto_batch_fraction,
            "checkpoint_every": checkpoint_every,
            "limit_prompts": limit_prompts,
            "state_dataset": state_dataset,
            "state_upload_every": state_upload_every,
            "round_batches": int(round_batches),
            "limit_from": str(limit_from),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return RUNNER_TEMPLATE.format(
        repo_url=repo_url,
        projection_args=projection_args,
        projection_sweep=json.dumps(list(projection_sweep), ensure_ascii=False),
        pipeline_args=json.dumps(dict(pipeline_args or {}), ensure_ascii=False),
        source_overlay=dict(source_overlay or {}),
        runtime_packages=json.dumps(list(runtime_packages), ensure_ascii=False),
        cpu_world_size=int(cpu_world_size),
        entry=str(entry),
        sweep_limit=int(sweep_limit),
        sweep_limit_from=str(sweep_limit_from),
        runtime_dataset=str(runtime_dataset or ""),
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


def parse_sweep_grid(value: str) -> list[dict]:
    """把 `batch_tokens:max_prompts:max_padded` 网格解析成配置列表喵。

    输入:
        value: 逗号分隔的档位，每档三段冒号分隔的正整数。
    输出:
        字典列表，键固定为 `batch_tokens` / `max_prompts` / `max_padded`。
    预期:
        段数不对、出现非正整数或整串为空时抛 `ValueError`，绝不静默跳档喵。
    """
    plan: list[dict] = []
    for item in str(value or "").split(","):
        text = item.strip()
        if not text:
            continue
        parts = text.split(":")
        if len(parts) != 3:
            raise ValueError(f"扫描档位必须是 batch:prompts:padded，实际 {text!r}喵")
        numbers = [int(part) for part in parts]
        if any(number <= 0 for number in numbers):
            raise ValueError(f"扫描档位必须全为正整数，实际 {text!r}喵")
        plan.append(
            {
                "batch_tokens": numbers[0],
                "max_prompts": numbers[1],
                "max_padded": numbers[2],
            }
        )
    if not plan:
        raise ValueError("扫描网格为空喵")
    return plan


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造一键推送参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只发现与生成，不推送喵")
    parser.add_argument("--no-run", action="store_true", help="推送但不立即运行喵")
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="关闭 GPU，用 CPU 做环境与模型预检喵",
    )
    parser.add_argument(
        "--tpu",
        action="store_true",
        help="用 TPU 跑：开 enable_tpu、关 GPU、默认单进程喵",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=0,
        help="覆盖进程数（PROJECTION_NPROC）；0 表示按设备自动决定喵",
    )
    parser.add_argument(
        "--machine-shape",
        default="",
        help="覆盖 machine_shape，TPU 默认 Tpu1VmV38喵",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "xla", "cpu"),
        default="",
        help="覆盖训练设备；默认由 --tpu / --cpu 推断喵",
    )
    parser.add_argument(
        "--entry",
        choices=("projection", "selfcheck", "projection-sweep", "pipeline"),
        default="projection",
        help="Kernel 入口：projection 跑正式拟合，selfcheck 跑一次性综合自检，"
        "projection-sweep 逐档扫批预算测吞吐，pipeline 先投影再训 LoRA喵",
    )
    parser.add_argument(
        "--pipeline-json",
        default="",
        help="pipeline 入口的 LoRA 段 JSON 规格（moss_model/output_dir/state_dir 等）喵",
    )
    parser.add_argument(
        "--sweep-grid",
        default="16384:64:32768,32768:128:65536,65536:256:131072",
        help="投影扫描档位 batch_tokens:max_prompts:max_padded，逗号分隔喵",
    )
    parser.add_argument(
        "--sweep-limit",
        type=int,
        default=4000,
        help="每档扫描用多少条 prompt喵",
    )
    parser.add_argument(
        "--sweep-limit-from",
        choices=("head", "tail"),
        default="tail",
        help="扫描取样从语料头部还是尾部取喵",
    )
    parser.add_argument("--kernel-slug", default=KERNEL_SLUG)
    parser.add_argument("--student", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument(
        "--runtime-dataset",
        default="",
        help="环境数据集（owner/slug），只含 runtime.bin；给了就用它里面的依赖跑喵",
    )
    parser.add_argument(
        "--model-source",
        action="append",
        default=None,
        help="Kaggle Model 引用，可重复；格式 owner/model/framework/instance/version喵",
    )
    parser.add_argument(
        "--extra-dataset",
        action="append",
        default=None,
        help="额外挂载的数据集引用，可重复，例如学生模型数据集喵",
    )
    parser.add_argument("--output", default="/kaggle/working/projection.safetensors")
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="学生前向精度，默认 bfloat16喵",
    )
    parser.add_argument("--ridge-lambda", type=float, default=10000.0)
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-prompts", type=int, default=64)
    parser.add_argument(
        "--max-padded-tokens",
        type=int,
        default=0,
        help="每批补齐后 token 上限；0 表示 max-batch-tokens 的两倍喵",
    )
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--round-batches", type=int, default=400)
    parser.add_argument("--limit-prompts", type=int)
    parser.add_argument(
        "--limit-from", choices=("head", "tail"), default="head"
    )
    parser.add_argument(
        "--auto-batch",
        action="store_true",
        help="启动时按显存探测最大可行 batch 预算喵",
    )
    parser.add_argument(
        "--auto-batch-fraction",
        type=float,
        default=0.85,
        help="自动 batch 允许占用的显存比例喵",
    )
    parser.add_argument(
        "--state-dataset",
        default="",
        help="跨会话断点的 Kaggle Dataset（owner/slug），空表示不持久化喵",
    )
    parser.add_argument(
        "--state-upload-every",
        type=int,
        default=2,
        help="每几次 checkpoint 上传一次断点喵",
    )
    parser.add_argument(
        "--runtime-packages",
        default="transformers==5.21.0,tokenizers==0.23.3,comfy-kitchen==0.2.40",
        help="逗号分隔的启动依赖，默认钉到教师运行时同版本喵",
    )
    args = parser.parse_args(argv)
    if args.ridge_lambda < 0:
        parser.error("--ridge-lambda 必须非负喵")
    if args.state_upload_every < 0:
        parser.error("--state-upload-every 必须非负喵")
    if args.state_dataset and "/" not in args.state_dataset:
        parser.error("--state-dataset 必须是 owner/slug喵")
    if not 0 < args.auto_batch_fraction <= 1:
        parser.error("--auto-batch-fraction 必须在 (0, 1] 内喵")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """发现账号与数据集，生成 Kernel，按需推送并启动喵。"""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi

    args = _parse_args(argv)
    api = KaggleApi()
    api.authenticate()
    account = current_username(api)
    corpus, parts, done = collect_training_sources(
        api, account, args.extra_dataset or ()
    )
    sources = list(
        dict.fromkeys(
            [
                corpus,
                *parts,
                done,
                *(args.extra_dataset or []),
                *([args.runtime_dataset] if args.runtime_dataset else []),
            ]
        )
    )
    if args.runtime_dataset:
        files = getattr(
            api.dataset_list_files(args.runtime_dataset), "files", []
        ) or []
        names = {str(getattr(item, "name", "")) for item in files}
        if "runtime.bin" not in names:
            raise RuntimeError(
                f"环境数据集 {args.runtime_dataset} 里没有 runtime.bin喵"
            )
    if args.state_dataset and args.state_dataset not in sources:
        sources.append(args.state_dataset)
    pipeline_options = json.loads(args.pipeline_json) if args.pipeline_json else {}
    lora_state = str(pipeline_options.get("state_dataset") or "")
    if lora_state and lora_state not in sources:
        sources.append(lora_state)
    # 批处理会话不能动态挂载数据集；断点数据集必须在启动前就挂上，否则读不到喵
    for state_ref in filter(None, (args.state_dataset, lora_state)):
        raw_status = str(api.dataset_status(state_ref)).split(".")[-1].strip().lower()
        if raw_status != "ready":
            raise RuntimeError(
                f"断点数据集 {state_ref} 状态是 {raw_status!r}，不是 ready喵"
            )
    model_sources = list(args.model_source or [])
    device = args.device or ("xla" if args.tpu else ("cpu" if args.cpu else "auto"))
    if args.world_size > 0:
        world_size = args.world_size
    elif args.tpu:
        world_size = 1
    elif args.cpu:
        world_size = 2
    else:
        world_size = 0
    metadata = build_kernel_metadata(
        account,
        sources=sources,
        model_sources=model_sources,
        enable_gpu=not (args.cpu or args.tpu),
        kernel_slug=args.kernel_slug,
        enable_tpu=args.tpu,
        machine_shape=args.machine_shape,
    )
    packages = [item.strip() for item in args.runtime_packages.split(",") if item.strip()]
    if args.state_dataset and not any(
        package.split("==")[0] == "kagglehub" for package in packages
    ):
        packages.append("kagglehub")
    runner = render_runner(
        student=args.student,
        output=args.output,
        ridge_lambda=args.ridge_lambda,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_prompts=args.max_batch_prompts,
        checkpoint_every=args.checkpoint_every,
        limit_prompts=args.limit_prompts,
        limit_from=args.limit_from,
        runtime_packages=packages,
        dtype=args.dtype,
        max_padded_tokens=args.max_padded_tokens,
        auto_batch=args.auto_batch,
        auto_batch_fraction=args.auto_batch_fraction,
        state_dataset=args.state_dataset,
        state_upload_every=args.state_upload_every,
        source_overlay=collect_source_overlay(ROOT),
        cpu_world_size=world_size,
        round_batches=args.round_batches,
        device=device,
        entry=args.entry,
        projection_sweep=(
            parse_sweep_grid(args.sweep_grid)
            if args.entry == "projection-sweep"
            else ()
        ),
        sweep_limit=args.sweep_limit,
        sweep_limit_from=args.sweep_limit_from,
        pipeline_args=(
            pipeline_options
        ),
        runtime_dataset=args.runtime_dataset,
    )
    stage = stage_kernel(STAGE, metadata, runner)
    print(f"[push] account={account}喵")
    print(f"[push] stage={stage}喵")
    print(f"[push] overlay={len(collect_source_overlay(ROOT))} files喵")
    print(f"[push] datasets={len(sources)} -> {json.dumps(sources, ensure_ascii=False)}喵")
    print(f"[push] models={json.dumps(model_sources, ensure_ascii=False)} gpu={not args.cpu}喵")
    print(f"[push] device={device} tpu={args.tpu} world_size={world_size}喵")
    print(
        f"[push] state={args.state_dataset or 'off'} "
        f"upload_every={args.state_upload_every}喵"
    )
    if args.dry_run:
        print("[push] dry-run，只生成不推送喵")
        return 0
    response = api.kernels_push(str(stage), no_run=args.no_run)
    print(f"[push] pushed: {response}喵")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
