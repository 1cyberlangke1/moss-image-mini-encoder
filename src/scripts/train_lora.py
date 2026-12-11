"""双 T4 MOSS 小型文本编码器 LoRA 训练。

输入: 分片教师缓存、初始六张量投影、Qwen3.5 主学生、MOSS transformer 目录。
输出: 文本 LoRA、联合训练后的六张量投影、HF 合并目录、ComfyUI 单文件完整权重、loss.svg。
预期: 无验证集切分，两个 rank 处理同一批 prompt 的不同部分并同步 DDP 更新；
        MOSS text_embedder 冻结，文本主干 LoRA 与六张量投影联合训练；
        功能损失比较冻结 MOSS text_embedder 的学生/教师输出，token 0 使用 teacher sink喵。
"""

from __future__ import annotations

import os

if os.name != "nt":
    # expandable_segments 只有 Linux 的 CUDA 分配器实现；Windows 上设了只会刷警告喵
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from moss_small_encoder.tokenizer import MOSS_TEMPLATE
from moss_small_encoder.train.alignment import (
    pair_prompt_indices,
    plan_prompt_batches,
)
from moss_small_encoder.train.cross_alignment import (
    build_alignment,
    detect_alignment_mode,
    load_donor_tokenizer,
    load_target_tokenizer,
)
from moss_small_encoder.train.lora import (
    FunctionalStudentModel,
    enable_block_checkpointing,
    export_merged_weights,
    export_text_lora,
    functional_projection_loss,
    load_moss_text_embedder,
    load_projection_adapter,
    load_trainable_state_dict,
    pad_flat_rows,
    save_projection_adapter,
    trainable_state_dict,
)
from moss_small_encoder.train.plot import plot_training_loss
from moss_small_encoder.train.kaggle_state import (
    download_state_dataset,
    upload_state_dataset,
)
from moss_small_encoder.train.sharded import TeacherShardCache
from moss_small_encoder.train import accelerator
from moss_small_encoder.train.taps import config_layer_count, resolve_taps


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造双 T4 LoRA 训练参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--student", required=True)
    parser.add_argument("--tokenizer-file", type=Path)
    parser.add_argument("--target-tokenizer-file", type=Path)
    parser.add_argument(
        "--alignment",
        choices=("auto", "same_token", "forced_target_seg", "char_overlap"),
        default="auto",
    )
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--moss-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("output/lora"))
    parser.add_argument(
        "--taps",
        default=None,
        help="默认继承投影 metadata；auto 按模型层数选择，或传手动层号列表",
    )
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument(
        "--lora-target-modules",
        default=(
            "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
            "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
        ),
    )
    parser.add_argument("--lora-lr", type=float, default=3e-4)
    parser.add_argument("--projection-lr", type=float, default=1e-4)
    parser.add_argument("--lora-weight-decay", type=float, default=1e-2)
    parser.add_argument("--projection-weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=0,
        help="每卡每个微步的 token 预算；0 表示保持旧的每条 prompt 一步喵",
    )
    parser.add_argument(
        "--max-batch-prompts",
        type=int,
        default=256,
        help="每卡每个微步最多几条 prompt，配合 --batch-tokens 使用喵",
    )
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "xla", "cpu"),
        default="auto",
        help="训练设备；xla 表示 TPU喵",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit-prompts", type=int)
    parser.add_argument(
        "--limit-from",
        choices=("head", "tail"),
        default="head",
        help="配合 --limit-prompts；tail 取最短样本，CPU 试水用喵",
    )
    parser.add_argument(
        "--max-padded-tokens",
        type=int,
        default=16384,
        help="每批补齐后 条数×最长 的上限，挡住长短混批爆炸喵",
    )
    parser.add_argument(
        "--state-dataset",
        default=None,
        help="跨会话断点数据集 owner/slug；不给则只写本地喵",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="本会话可写的断点目录；默认放在输出目录下的 state/ 喵",
    )
    parser.add_argument(
        "--state-upload-every",
        type=int,
        default=1,
        help="每几次本地断点上传一次数据集喵",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="允许单进程 CPU 小模型验证训练循环喵",
    )
    args = parser.parse_args(argv)
    if args.batch_tokens < 0:
        parser.error("--batch-tokens 必须非负喵")
    if args.max_batch_prompts <= 0:
        parser.error("--max-batch-prompts 必须大于 0喵")
    return args


def _find_prompts(input_root: Path) -> Path:
    """在 `/kaggle/input` 找到唯一 prompts.jsonl喵。"""
    matches = sorted(input_root.rglob("prompts.jsonl"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"预期一个 prompts.jsonl，实际找到 {len(matches)} 个喵"
        )
    return matches[0]


def _distributed_context(
    allow_cpu: bool = False,
    prefer: str = "auto",
) -> tuple[int, int, int, torch.device]:
    """初始化进程组，返回 rank、world、local_rank 与设备喵。

    输入:
        allow_cpu: 允许没有加速器时在 CPU 上跑。
        prefer: `auto` / `cuda` / `xla` / `cpu`，决定设备解析优先级。
    输出:
        `(rank, world_size, local_rank, device)`。
    预期:
        XLA(TPU) 走 `xla` 后端与 `torch.device("xla")`；CUDA 走 nccl 并设当前卡；
        两者都没有且未允许 CPU 时抛错，避免静默在 CPU 上跑满一小时喵。
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = accelerator.resolve_device(prefer)
    if accelerator.is_xla(device):
        accelerator.ensure_xla_backend()
    if world_size > 1:
        backend = "xla" if accelerator.is_xla(device) else (
            "nccl" if device.type == "cuda" else "gloo"
        )
        torch.distributed.init_process_group(backend)
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError("LoRA 训练需要 CUDA 或 XLA 加速器喵")
    if device.type == "cuda":
        # WORLD_SIZE 大于可见卡数时不要抛 invalid device ordinal，直接退回 CPU 喵
        if local_rank >= torch.cuda.device_count():
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
    return rank, world_size, local_rank, device


def _snapshot(source: str) -> Path:
    """本地目录直接返回，HF ID 解析为 snapshot喵。

    输入:
        source: 本地模型目录、Kaggle 挂载路径或 HuggingFace 仓库 ID。
    输出:
        含 `config.json` 的本地目录。
    预期:
        目录缺 `config.json` 时向下唯一查找；绝对路径不存在直接失败；
        环境里有 `HF_TOKEN` 时传给 `snapshot_download` 供 gated 模型使用喵。
    """
    path = Path(source).expanduser()
    if path.is_dir():
        if (path / "config.json").is_file():
            return path
        matches = sorted(path.glob("**/config.json"))
        if len(matches) == 1:
            return matches[0].parent
        raise FileNotFoundError(
            f"{path} 下找到 {len(matches)} 个 config.json，无法确定模型目录喵"
        )
    if path.is_absolute():
        raise FileNotFoundError(f"模型路径不存在：{path}喵")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(source, token=os.environ.get("HF_TOKEN") or None)
    )


def _rows(
    prompts_path: Path,
    limit: int | None,
    side: str = "head",
) -> tuple[list[dict], int]:
    """按原文件顺序读取 prompt rows，并返回在全局语料中的起始下标喵。

    输入:
        prompts_path: 训练语料喵。
        limit: 最多取几条；None 表示全部喵。
        side: `head` 取前 limit 条，`tail` 取后 limit 条喵。
    输出:
        `(rows, offset)`，`offset` 是这些行在完整语料里的起始下标喵。
    预期:
        `tail` 用于 CPU 试水时落在最短样本上，避免一上来就吃 3235 token 的头部喵。
    """
    rows = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("没有训练 prompts喵")
    offset = 0
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit-prompts 必须大于 0喵")
        if side == "tail":
            offset = max(0, len(rows) - limit)
            rows = rows[offset:]
        else:
            rows = rows[:limit]
    if not rows:
        raise ValueError("没有训练 prompts喵")
    return rows, offset


def _batch_costs(
    batches: Sequence[Sequence[int]], lengths: Sequence[int]
) -> list[int]:
    """返回每批的真实 token 成本，用于把批次公平分给两卡喵。"""
    costs: list[int] = []
    for batch in batches:
        total = 0
        for value in batch:
            index = int(value)
            if not 0 <= index < len(lengths):
                raise IndexError(f"prompt 下标 {index} 越界喵")
            total += int(lengths[index])
        costs.append(total)
    return costs


def _snake_split(
    positions: Sequence[int],
    costs: Sequence[int],
    world_size: int,
) -> list[list[int]]:
    """按成本降序蛇形把一步内的批次分给各 rank，每个 rank 数量相等喵。

    输入:
        positions: 本步全局批次位置列表，长度必须是 world_size 的整数倍喵。
        costs: 与批次下标对齐的 token 成本喵。
        world_size: 进程数喵。
    输出:
        每个 rank 的批次位置列表，长度全部相等，内部按全局顺序升序排列喵。
    预期:
        数量必须相等，否则 DDP 每个优化步的 allreduce 次数不一致会直接挂住；
        蛇形只是让两卡拿到的 token 总量尽量接近，不改变数量喵。
    """
    if world_size <= 0:
        raise ValueError("world_size 必须大于 0喵")
    count = len(positions)
    if count % world_size != 0:
        raise ValueError(
            f"一步内 {count} 批无法被 {world_size} 个 rank 均分喵"
        )
    order = sorted(
        range(count),
        key=lambda slot: (-int(costs[int(positions[slot])]), slot),
    )
    shares: list[list[int]] = [[] for _ in range(world_size)]
    for index, slot in enumerate(order):
        cycle, step = divmod(index, world_size)
        rank = step if cycle % 2 == 0 else world_size - 1 - step
        shares[rank].append(int(positions[slot]))
    for share in shares:
        share.sort()
    return shares


def _pad_batches_to_multiple(
    batches: Sequence[Sequence[int]], per_step: int
) -> tuple[list[list[int]], int]:
    """把全局批次表补齐到 per_step 的整数倍，返回补了几批喵。

    输入:
        batches: 全局批次表喵。
        per_step: 一个优化步消耗的批次数（grad_accum × world_size）喵。
    输出:
        `(padded, duplicated)`；`duplicated` 是重复的批次数量喵。
    预期:
        只重复最后一批（降序语料里最短的那批），保证每一步两卡批次数相等；
        语料量不为零时绝不让最后一步拿不到批次喵。
    """
    if per_step <= 0:
        raise ValueError("per_step 必须大于 0喵")
    table = [list(batch) for batch in batches]
    if not table:
        raise ValueError("全局批次表为空喵")
    duplicated = (-len(table)) % per_step
    for _ in range(duplicated):
        table.append(list(table[-1]))
    return table, duplicated


def _clamp_groups_by_attention(
    groups: list[list[int]],
    lengths,
    *,
    expansion: float = 1.3,
    heads: int = 24,
    budget: int = 268_435_456,
) -> list[list[int]]:
    """按学生真实宽度估算，把超注意力预算的批对半拆喵。

    输入:
        groups: `plan_prompt_batches` 产出的批列表。
        lengths: 每条 prompt 的教师 token 数。
        expansion: 教师长度到学生强制分段长度的放大系数，实测约 1.24~1.3。
        heads: MOSS 文本嵌入器的头数，注意力元素数是 `条数 × 头数 × 宽度²`。
        budget: 每批注意力元素上限。
    输出:
        拆完后的批列表，顺序不变，单条自身超限时仍独占一批。
    预期:
        切批原本只看教师 token 预算，学生词表更小会把序列拉长，平方之后超预算；
        这里按估算宽度再钳一次，挡住长提示词把显存顶爆喵。
    """
    result: list[list[int]] = []
    stack = [list(group) for group in reversed(groups)]
    while stack:
        group = stack.pop()
        span = max(int(lengths[index]) for index in group)
        estimate = span * expansion
        elements = len(group) * heads * estimate * estimate
        if elements <= budget or len(group) <= 1:
            result.append(group)
            continue
        middle = len(group) // 2
        stack.append(group[middle:])
        stack.append(group[:middle])
    return result


def _prompt_pairs(prompt_count: int, world_size: int) -> list[list[int]]:
    """每 rank 一条 prompt，双卡组成一个全局 pair喵。"""
    if world_size == 1:
        return [[index] for index in range(prompt_count)]
    if world_size == 2:
        return pair_prompt_indices(prompt_count)
    raise ValueError("当前数据并行循环支持 1 或 2 个 rank喵")


def _checkpoint(
    model,
    optimizer: torch.optim.Optimizer,
    scheduler,
    output_dir: Path,
    step: int,
) -> None:
    """rank 0 原子保存可训练张量和完整优化器状态喵。"""
    state = trainable_state_dict(model)
    temporary = output_dir / f".checkpoint-{step}.tmp"
    final = output_dir / f"checkpoint-{step}.safetensors"
    save_file(state, str(temporary), metadata={"step": str(step)})
    os.replace(temporary, final)
    training_temporary = output_dir / f".checkpoint-{step}.tmp.pt"
    training_final = output_dir / f"checkpoint-{step}.pt"
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
        },
        training_temporary,
    )
    os.replace(training_temporary, training_final)


def _resume_step(path: Path) -> int:
    """读取 safetensors metadata 中的训练步数喵。"""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return int((handle.metadata() or {}).get("step", "0"))


def _resume_state(path: Path) -> dict[str, torch.Tensor]:
    """读取 checkpoint 全部张量喵。"""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def _load_training_state(
    path: Path,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> None:
    """恢复 AdamW moments、参数组和 scheduler 状态喵。"""
    training_path = path.with_suffix(".pt")
    if not training_path.is_file():
        raise FileNotFoundError(
            f"{path} 缺少同目录优化器状态 {training_path.name}喵"
        )
    state = torch.load(
        training_path,
        map_location="cpu",
        weights_only=True,
    )
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])


def _lora_state_identity(
    args: argparse.Namespace,
    *,
    taps: Sequence[int],
    alignment: str,
    world_size: int,
    corpus_fingerprint: str,
) -> dict:
    """构造 LoRA 断点复用所需的身份字典喵。

    输入:
        args: 本次训练参数喵。
        taps/alignment: 实际生效的抽头层与对齐方式喵。
        world_size: 进程数喵。
        corpus_fingerprint: 语料 sha256喵。
    输出:
        可直接写进 JSON 的字典喵。
    预期:
        只有全部字段一致才允许续跑；任何一项不同都从头开始，
        避免把旧优化器状态接到新配置上喵。
    """
    return {
        "version": 1,
        "corpus_fingerprint": corpus_fingerprint,
        "student": str(args.student),
        "projection": str(Path(args.projection).expanduser().resolve()),
        "tokenizer_file": (
            str(args.tokenizer_file.expanduser().resolve())
            if args.tokenizer_file is not None
            else None
        ),
        "target_tokenizer_file": (
            str(args.target_tokenizer_file.expanduser().resolve())
            if args.target_tokenizer_file is not None
            else None
        ),
        "taps": [int(value) for value in taps],
        "alignment": alignment,
        "dtype": args.dtype,
        "world_size": world_size,
        "limit_prompts": args.limit_prompts,
        "limit_from": args.limit_from,
        "max_batch_tokens": args.batch_tokens,
        "max_batch_prompts": args.max_batch_prompts,
        "max_padded_tokens": args.max_padded_tokens,
        "grad_accum": args.grad_accum,
        "rank": args.rank,
        "alpha": args.alpha,
        "lora_target_modules": args.lora_target_modules,
        "lora_lr": args.lora_lr,
        "projection_lr": args.projection_lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
    }


def _save_lora_state(
    state_dir: Path,
    identity: dict,
    completed_steps: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> Path:
    """原子保存 LoRA 断点并更新指针，返回指针路径喵。

    输入:
        state_dir: 可写断点目录喵。
        identity: 任务身份字典喵。
        completed_steps: 已完成的优化步数喵。
        model/optimizer/scheduler: 含可训练张量与完整训练状态喵。
    输出:
        `state_dir/rank-0.json` 指针路径喵。
    预期:
        先写 safetensors 与优化器文件，再原子替换指针；
        目录里只保留最新一份断点，避免数据集版本无限增长喵。
    """
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    _checkpoint(model, optimizer, scheduler, state_dir, completed_steps)
    pointer = state_dir / "rank-0.json"
    temporary = state_dir / ".rank-0.json.tmp"
    temporary.write_text(
        json.dumps(
            {
                "identity": identity,
                "completed_steps": int(completed_steps),
                "checkpoint": f"checkpoint-{int(completed_steps)}.safetensors",
                "training": f"checkpoint-{int(completed_steps)}.pt",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, pointer)
    for old in state_dir.glob("checkpoint-*"):
        if old.name not in (
            f"checkpoint-{int(completed_steps)}.safetensors",
            f"checkpoint-{int(completed_steps)}.pt",
        ):
            old.unlink()
    return pointer


def _load_lora_state(
    state_dir: Path,
    identity: dict,
) -> tuple[int, Path | None]:
    """读取断点指针并校验任务身份喵。

    输入:
        state_dir: 断点目录喵。
        identity: 本次任务身份字典喵。
    输出:
        `(completed_steps, checkpoint 路径或 None)`喵。
    预期:
        目录不存在、指针缺失或身份不一致时返回 `(0, None)` 并打印原因；
        身份一致但文件缺失才抛错，避免静默从零开始烧配额喵。
    """
    state_dir = Path(state_dir)
    pointer = state_dir / "rank-0.json"
    if not pointer.is_file():
        return 0, None
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{pointer} 无法读取喵") from error
    if payload.get("identity") != identity:
        print(
            f"[lora] 断点配置与本次不一致，忽略旧断点：{pointer}喵",
            flush=True,
        )
        return 0, None
    steps = int(payload["completed_steps"])
    checkpoint = state_dir / str(payload["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"断点缺少 {checkpoint}喵")
    if not (state_dir / str(payload["training"])).is_file():
        raise FileNotFoundError(
            f"断点缺少 {state_dir / str(payload['training'])}喵"
        )
    return steps, checkpoint


def _build_model(args, student: Path, device: torch.device, dtype: torch.dtype):
    """加载冻结学生主干、挂 LoRA 和可训练投影喵。"""
    from peft import LoraConfig, get_peft_model

    config = json.loads((student / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    num_layers = config_layer_count(config)
    is_qwen = str(text_config.get("model_type", "")).startswith("qwen3_5")
    if is_qwen:
        from moss_small_encoder.encode.encoder import TextEncoder

        encoder = TextEncoder(student, device=device, dtype=dtype)
        text_model = encoder.model
    else:
        from transformers import AutoModel, AutoModelForCausalLM

        try:
            causal = AutoModelForCausalLM.from_pretrained(student, dtype=dtype)
            text_model = getattr(causal, "model", causal)
        except (ValueError, TypeError, OSError):
            text_model = AutoModel.from_pretrained(student, dtype=dtype)
        text_model = text_model.to(device)
        for parameter in text_model.parameters():
            parameter.requires_grad_(False)
    # tap 由 forward hook 捕获；reentrant checkpointing 的首次前向在 no_grad 下执行，
    # hook 拿到的是无梯度张量，主干 LoRA 会收不到梯度。改用非重入实现后，首次前向
    # 走正常计算图、反向按需重算，既保住显存又让 tap 带梯度喵。
    text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(text_model, "enable_input_require_grads"):
        text_model.enable_input_require_grads()
    projection, projection_meta = load_projection_adapter(args.projection)
    tap_spec = (
        args.taps
        or projection_meta.get("taps")
        or "auto"
    )
    taps = resolve_taps(str(tap_spec), num_layers)
    hidden_size = text_config.get("hidden_size")
    if isinstance(hidden_size, int):
        expected_width = hidden_size * len(taps)
        if int(projection.weight.shape[0]) != expected_width:
            raise ValueError(
                f"taps {taps} 需要输入宽度 {expected_width}，"
                f"投影输入宽度为 {int(projection.weight.shape[0])}；"
                "请重跑投影校准或传入匹配的 taps喵"
            )
    projection = projection.to(device)
    target_modules = (
        args.lora_target_modules
        if args.lora_target_modules == "all-linear"
        else [
            value.strip()
            for value in args.lora_target_modules.split(",")
            if value.strip()
        ]
    )
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    text_model = get_peft_model(text_model, lora)
    model = FunctionalStudentModel(
        text_model,
        projection,
        taps,
    )
    return model, projection_meta, taps


def _build_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
):
    """构造 warmup + cosine 学习率调度喵。"""
    def factor(step: int) -> float:
        """按当前 optimizer step 返回学习率倍率喵。"""
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _build_optimizer(model: torch.nn.Module, args: argparse.Namespace):
    """按 LoRA 与投影职责构造两个 AdamW 参数组喵。

    Args:
        model: 含 `projection.weight` 和 LoRA 参数的可训练模块喵。
        args: 提供两组学习率与 weight decay 的参数喵。

    Returns:
        `torch.optim.AdamW`，顺序固定为 LoRA、投影喵。

    Raises:
        ValueError: 缺任一参数组或出现无法归类的可训练参数喵。
    """
    lora_parameters: list[torch.nn.Parameter] = []
    projection_parameters: list[torch.nn.Parameter] = []
    unknown: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        normalized_name = name.removeprefix("module.")
        if normalized_name == "projection.weight":
            projection_parameters.append(parameter)
        elif ".lora_" in normalized_name:
            lora_parameters.append(parameter)
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(f"无法归类的可训练参数：{unknown[:5]}喵")
    if not lora_parameters:
        raise ValueError("没有文本 LoRA 可训练参数喵")
    if not projection_parameters:
        raise ValueError("没有 projection.weight 可训练参数喵")
    return torch.optim.AdamW(
        [
            {
                "params": lora_parameters,
                "lr": args.lora_lr,
                "weight_decay": args.lora_weight_decay,
            },
            {
                "params": projection_parameters,
                "lr": args.projection_lr,
                "weight_decay": args.projection_weight_decay,
            },
        ],
        betas=(0.9, 0.95),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """运行双 T4 DDP LoRA 训练并导出全部交付物喵。"""
    args = _parse_args(argv)
    if (
        not args.worker
        and "RANK" not in os.environ
        and accelerator.device_count(args.device) > 1
    ):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(accelerator.device_count(args.device)),
            str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else list(argv)),
            "--worker",
        ]
        return subprocess.run(command).returncode

    rank, world_size, _, device = _distributed_context(args.allow_cpu_smoke, args.device)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    torch.manual_seed(args.seed + rank)
    prompts_path = args.prompts or _find_prompts(args.input_root)
    rows, prompt_offset = _rows(prompts_path, args.limit_prompts, args.limit_from)
    student = _snapshot(args.student)
    model, projection_meta, taps = _build_model(args, student, device, dtype)
    target_tokenizer = load_target_tokenizer(
        args.target_tokenizer_file.expanduser()
        if args.target_tokenizer_file
        else None
    )
    donor_tokenizer = load_donor_tokenizer(
        student,
        args.tokenizer_file.expanduser() if args.tokenizer_file else None,
    )
    wrapped_texts = [
        MOSS_TEMPLATE.format(text=str(row["text"]).strip()) for row in rows
    ]
    alignment_mode = args.alignment
    if alignment_mode == "auto" and projection_meta.get("alignment"):
        alignment_mode = str(projection_meta["alignment"])
    if alignment_mode == "auto":
        alignment_mode = detect_alignment_mode(
            donor_tokenizer,
            target_tokenizer,
            wrapped_texts,
            "auto",
        )
    if rank == 0:
        print(
            f"[lora] alignment={alignment_mode} taps={taps}喵",
            flush=True,
        )
    step = 0
    if args.resume:
        load_trainable_state_dict(model, _resume_state(args.resume))
        step = _resume_step(args.resume)
        if rank == 0:
            print(f"[lora] 从 step={step} 恢复可训练参数喵", flush=True)
    ddp_model = (
        # taps 不含最后一层输出，最后一层 LoRA 结构上不参与 loss；
        # find_unused_parameters=False 会让 DDP 直接报「参数未参与 loss」喵
        torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        if world_size > 1
        else model
    )
    text_embedder, rope_factory = load_moss_text_embedder(
        args.moss_model, device, dtype
    )
    optimizer = _build_optimizer(ddp_model, args)
    trainable = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    with TeacherShardCache.open(args.input_root, prompts_path) as cache:
        lengths = cache.lengths[prompt_offset : prompt_offset + len(rows)]
        if int(lengths.max()) > 4096:
            raise ValueError("存在超过 4096 token 的 prompt喵")
        epochs = max(1, args.epochs)
        per_step = max(1, args.grad_accum) * world_size
        costs: list[int] = []
        duplicated = 0
        if args.batch_tokens > 0:
            planned = plan_prompt_batches(
                lengths,
                max_tokens=args.batch_tokens,
                max_prompts=args.max_batch_prompts,
                max_padded_tokens=args.max_padded_tokens,
            )
            planned = _clamp_groups_by_attention(planned, lengths)
            batched_groups, duplicated = _pad_batches_to_multiple(planned, per_step)
            costs = _batch_costs(batched_groups, lengths)
            steps_per_epoch = max(1, len(batched_groups) // per_step)
            if rank == 0:
                print(
                    f"[lora] 全局 {len(batched_groups)} 批，每步 {per_step} 批，"
                    f"每轮 {steps_per_epoch} 步，补足重复 {duplicated} 批喵",
                    flush=True,
                )
        else:
            batched_groups = None
            steps_per_epoch = len(_prompt_pairs(len(rows), world_size))
        total_steps = args.max_steps or (steps_per_epoch * epochs)
        scheduler = _build_scheduler(
            optimizer, total_steps, max(1, total_steps // 10)
        )
        if args.resume:
            _load_training_state(args.resume, optimizer, scheduler)
        state_dir = (
            Path(args.state_dir) if args.state_dir else args.output_dir / "state"
        )
        identity = _lora_state_identity(
            args,
            taps=taps,
            alignment=alignment_mode,
            world_size=world_size,
            corpus_fingerprint=cache.corpus_fingerprint,
        )
        if args.state_dataset:
            download_state_dataset(
                args.state_dataset,
                state_dir,
                input_root=args.input_root,
                label="lora",
            )
        state_steps, state_checkpoint = _load_lora_state(state_dir, identity)
        if state_checkpoint is not None and state_steps > step:
            load_trainable_state_dict(model, _resume_state(state_checkpoint))
            _load_training_state(state_checkpoint, optimizer, scheduler)
            step = state_steps
            if rank == 0:
                print(
                    f"[lora] 从断点 step={step} 恢复：{state_checkpoint}喵",
                    flush=True,
                )
        checkpoints_saved = 0
        amp_enabled = dtype == torch.bfloat16
        args.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = args.output_dir / "train.log"
        log_handle = log_path.open("a", buffering=1) if rank == 0 else None
        if rank == 0:
            log_handle.write(
                f"start world_size={world_size} student={args.student} "
                f"projection={args.projection} rank={args.rank} step={step}\n"
            )
            log_handle.write(
                f"plan batches={len(batched_groups) if batched_groups else 0} "
                f"per_step={per_step} steps_per_epoch={steps_per_epoch} "
                f"duplicated={duplicated} total_steps={total_steps}\n"
            )
            print(
                f"[lora] trainable={sum(p.numel() for p in trainable):,} "
                f"world_size={world_size} total_steps={total_steps}喵",
                flush=True,
            )

        ddp_model.train()
        text_embedder.eval()
        checkpoints = enable_block_checkpointing(text_embedder)
        if rank == 0 and checkpoints:
            print(
                f"[lora] 文本嵌入器激活检查点 {checkpoints} 个 block喵",
                flush=True,
            )
        start_epoch = min(epochs, step // steps_per_epoch)
        skip_groups = step % steps_per_epoch if start_epoch < epochs else 0
        for epoch in range(start_epoch, epochs):
            if step >= total_steps:
                break
            if batched_groups is not None:
                first_step = skip_groups if epoch == start_epoch else 0
                step_started = time.monotonic()
                for local_step in range(first_step, steps_per_epoch):
                    if step >= total_steps:
                        break
                    positions = list(
                        range(
                            local_step * per_step,
                            local_step * per_step + per_step,
                        )
                    )
                    mine = _snake_split(positions, costs, world_size)[rank]
                    optimizer.zero_grad(set_to_none=True)
                    loss_numerator = 0.0
                    cosine_numerator = 0.0
                    sample_count = 0
                    step_tokens = 0
                    io_seconds = 0.0
                    for batch_index, position in enumerate(mine):
                        batch = batched_groups[position]
                        alignments = [
                            build_alignment(
                                wrapped_texts[index],
                                donor_tokenizer,
                                target_tokenizer,
                                alignment_mode,
                            )
                            for index in batch
                        ]
                        expected = [int(lengths[index]) for index in batch]
                        actual = [
                            alignment.target_length for alignment in alignments
                        ]
                        if actual != expected:
                            raise ValueError(
                                f"rank {rank} 的 token 长度与教师缓存不一致喵"
                            )
                        donor_ids = [
                            alignment.donor_ids for alignment in alignments
                        ]
                        donor_lengths = [len(ids) for ids in donor_ids]
                        width = max(donor_lengths)
                        input_ids = torch.zeros(
                            (len(batch), width),
                            dtype=torch.long,
                            device=device,
                        )
                        attention_mask = torch.zeros(
                            (len(batch), width),
                            dtype=torch.bool,
                            device=device,
                        )
                        for row, ids in enumerate(donor_ids):
                            input_ids[row, : len(ids)] = torch.tensor(
                                ids, dtype=torch.long, device=device
                            )
                            attention_mask[row, : len(ids)] = True
                        metadata = [
                            (
                                torch.tensor(
                                    alignment.gather_indices,
                                    dtype=torch.long,
                                )
                                if alignment.gather_indices is not None
                                else None,
                                alignment.overlap_matrix,
                                alignment.target_length,
                            )
                            for alignment in alignments
                        ]
                        read_started = time.monotonic()
                        teacher_flat = torch.from_numpy(
                            cache.read_prompts(
                                [
                                    prompt_offset + int(value)
                                    for value in batch
                                ],
                                drop_first=False,
                            )
                        ).to(device=device, dtype=dtype)
                        io_seconds += time.monotonic() - read_started
                        max_target = max(expected)
                        teacher = torch.zeros(
                            (
                                len(batch),
                                max_target,
                                teacher_flat.shape[1],
                            ),
                            dtype=dtype,
                            device=device,
                        )
                        offset = 0
                        for row, length in enumerate(expected):
                            teacher[row, :length] = teacher_flat[
                                offset : offset + length
                            ]
                            offset += length
                        sync_context = (
                            ddp_model.no_sync()
                            if (
                                world_size > 1
                                and batch_index + 1 < len(mine)
                            )
                            else nullcontext()
                        )
                        with sync_context, accelerator.autocast(
                            device, dtype, amp_enabled
                        ):
                            projected, body_mask = ddp_model(
                                input_ids,
                                attention_mask,
                                donor_lengths=donor_lengths,
                                alignments=metadata,
                            )
                            loss, cosine = functional_projection_loss(
                                text_embedder,
                                projected,
                                teacher,
                                body_mask,
                                rope_factory,
                            )
                            scaled_loss = loss / len(mine)
                        scaled_loss.backward()
                        loss_numerator += float(loss.detach().cpu())
                        cosine_numerator += float(cosine.cpu())
                        sample_count += len(batch)
                        step_tokens += sum(
                            int(lengths[int(value)]) for value in batch
                        )
                    torch.nn.utils.clip_grad_norm_(
                        trainable, args.max_grad_norm
                    )
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    local_seconds = max(time.monotonic() - step_started, 1e-9)
                    micro = max(len(mine), 1)
                    loss_value = loss_numerator / micro
                    cosine_value = cosine_numerator / micro
                    util = "n/a"
                    if device.type == "cuda":
                        try:
                            util = f"{torch.cuda.utilization(device)}%"
                        except Exception:  # noqa: BLE001 - 取不到利用率不能中断训练
                            util = "n/a"
                    # 每个 rank 自己打一行，绝不只靠 rank0 的合并数字喵
                    # 顺带打当前学习率：参数组 0=LoRA、1=投影，warmup 期两者都没到峰值喵
                    message = (
                        f"step={step} rank={rank} tokens={step_tokens} "
                        f"secs={local_seconds:.2f} "
                        f"tok/s={step_tokens / local_seconds:,.0f} "
                        f"util={util} io={io_seconds:.2f}s "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}/"
                        f"{optimizer.param_groups[1]['lr']:.2e} "
                        f"loss={loss_value:.6f} cosine={cosine_value:.6f}"
                    )
                    print(message, flush=True)
                    if log_handle is not None:
                        log_handle.write(message + "\n")
                    step_started = time.monotonic()
                    if step % args.save_every == 0 or step == total_steps:
                        if rank == 0:
                            _checkpoint(
                                model,
                                optimizer,
                                scheduler,
                                args.output_dir,
                                step,
                            )
                            _save_lora_state(
                                state_dir,
                                identity,
                                step,
                                model,
                                optimizer,
                                scheduler,
                            )
                            checkpoints_saved += 1
                            upload_every = max(1, args.state_upload_every)
                            if args.state_dataset and (
                                checkpoints_saved % upload_every == 0
                                or step >= total_steps
                            ):
                                upload_state_dataset(
                                    args.state_dataset,
                                    state_dir,
                                    f"step {step}",
                                    label="lora",
                                )
                        if world_size > 1:
                            torch.distributed.barrier()
                continue
            batches = _prompt_pairs(len(rows), world_size)
            first_group = (
                skip_groups * args.grad_accum if epoch == start_epoch else 0
            )
            for group_start in range(
                first_group, len(batches), args.grad_accum
            ):
                if step >= total_steps:
                    break
                group = batches[group_start : group_start + args.grad_accum]
                optimizer.zero_grad(set_to_none=True)
                loss_numerator = 0.0
                cosine_numerator = 0.0
                for pair_index, global_pair in enumerate(group):
                    local_index = global_pair[min(rank, len(global_pair) - 1)]
                    expected_length = int(lengths[local_index])
                    alignment = build_alignment(
                        wrapped_texts[local_index],
                        donor_tokenizer,
                        target_tokenizer,
                        alignment_mode,
                    )
                    if alignment.target_length != expected_length:
                        raise ValueError(f"rank {rank} 的 token 长度与教师缓存不一致喵")
                    input_ids = torch.tensor(
                        [alignment.donor_ids],
                        dtype=torch.long,
                        device=device,
                    )
                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
                    gather_indices = (
                        torch.tensor(
                            alignment.gather_indices,
                            dtype=torch.long,
                            device=device,
                        )
                        if alignment.gather_indices is not None
                        else None
                    )
                    overlap_matrix = (
                        alignment.overlap_matrix.to(device)
                        if alignment.overlap_matrix is not None
                        else None
                    )
                    teacher_flat = torch.from_numpy(
                        cache.read_prompts([local_index], drop_first=False)
                    ).to(device=device, dtype=dtype)
                    teacher = pad_flat_rows(teacher_flat, [expected_length])
                    sync_context = (
                        ddp_model.no_sync()
                        if (
                            world_size > 1
                            and pair_index + 1 < len(group)
                        )
                        else nullcontext()
                    )
                    with sync_context, accelerator.autocast(
                        device, dtype, amp_enabled
                    ):
                        projected = ddp_model(
                            input_ids,
                            attention_mask,
                            gather_indices=gather_indices,
                            overlap_matrix=overlap_matrix,
                        )
                        body_mask = torch.zeros(
                            1,
                            alignment.target_length,
                            dtype=torch.bool,
                            device=device,
                        )
                        body_mask[:, 1:] = True
                        loss, cosine = functional_projection_loss(
                            text_embedder,
                            projected,
                            teacher,
                            body_mask,
                            rope_factory,
                        )
                        scaled_loss = loss / len(group)
                    scaled_loss.backward()
                    loss_numerator += float(loss.detach().cpu())
                    cosine_numerator += float(cosine.cpu())
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                step += 1
                stats = torch.tensor(
                    [
                        loss_numerator,
                        cosine_numerator,
                        float(len(group) * world_size),
                    ],
                    device=device,
                )
                if world_size > 1:
                    torch.distributed.all_reduce(stats)
                if rank == 0:
                    loss_value, cosine_value, sample_count = stats.tolist()
                    loss_value /= max(sample_count, 1.0)
                    cosine_value /= max(sample_count, 1.0)
                    message = (
                        f"step={step} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}/"
                        f"{optimizer.param_groups[1]['lr']:.2e} "
                        f"loss={loss_value:.6f} "
                        f"cosine={cosine_value:.6f}"
                    )
                    print(message, flush=True)
                    log_handle.write(message + "\n")
                if step % args.save_every == 0 or step == total_steps:
                    if rank == 0:
                        _checkpoint(
                            model,
                            optimizer,
                            scheduler,
                            args.output_dir,
                            step,
                        )
                    if world_size > 1:
                        torch.distributed.barrier()
        if log_handle is not None:
            log_handle.write(f"finished step={step}\n")
            log_handle.close()

    if world_size > 1 and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if rank == 0:
        core = model
        save_projection_adapter(
            args.output_dir / "projection_lora.safetensors",
            core.projection,
            {
                **projection_meta,
                "method": "lora_functional",
                "n_train_tokens": 0,
                "taps": ",".join(str(value) for value in taps),
                "alignment": alignment_mode,
            },
        )
        lora_dir = args.output_dir / "lora_adapter"
        core.text_model.save_pretrained(lora_dir, safe_serialization=True)
        export_text_lora(
            core.text_model,
            args.output_dir / "text_lora.safetensors",
            args.rank,
            args.alpha,
        )
        export_merged_weights(
            core.text_model,
            student,
            args.output_dir / "merged_hf",
            args.output_dir / "merged_comfy.safetensors",
        )
        plot_training_loss(
            log_path,
            args.output_dir / "loss.svg",
            title=f"MOSS {args.student} LoRA",
        )
        print(
            f"[lora] 完成：{args.output_dir}，"
            f"loss 图 {args.output_dir / 'loss.svg'}喵",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

