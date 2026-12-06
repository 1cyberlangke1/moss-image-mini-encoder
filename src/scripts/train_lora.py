"""双 T4 MOSS 小型文本编码器 LoRA 训练。

输入: 分片教师缓存、初始六张量投影、Qwen3.5 主学生、MOSS transformer 目录。
输出: 文本 LoRA、联合训练后的六张量投影、HF 合并目录、ComfyUI 单文件完整权重、loss.svg。
预期: 无验证集切分，两个 rank 处理同一批 prompt 的不同部分并同步 DDP 更新；
        MOSS text_embedder 冻结，文本主干 LoRA 与六张量投影联合训练；
        功能损失比较冻结 MOSS text_embedder 的学生/教师输出，token 0 使用 teacher sink喵。
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from moss_small_encoder.encode.encoder import TextEncoder
from moss_small_encoder.tokenizer import MOSS_TEMPLATE
from moss_small_encoder.train.alignment import (
    pair_prompt_indices,
    partition_prompt_indices,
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
from moss_small_encoder.train.sharded import TeacherShardCache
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit-prompts", type=int)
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
) -> tuple[int, int, int, torch.device]:
    """初始化 NCCL 或 Gloo，返回 rank、world、local_rank 与设备喵。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    has_cuda = torch.cuda.device_count() > 0
    if world_size > 1:
        backend = "nccl" if has_cuda else "gloo"
        torch.distributed.init_process_group(backend)
    if not has_cuda and not allow_cpu:
        raise RuntimeError("LoRA 训练需要 CUDA T4喵")
    if has_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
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


def _rows(prompts_path: Path, limit: int | None) -> list[dict]:
    """按原文件顺序读取 prompt rows喵。"""
    rows = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("没有训练 prompts喵")
    return rows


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


def _build_model(args, student: Path, device: torch.device, dtype: torch.dtype):
    """加载冻结学生主干、挂 LoRA 和可训练投影喵。"""
    from peft import LoraConfig, get_peft_model

    config = json.loads((student / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    num_layers = config_layer_count(config)
    is_qwen = str(text_config.get("model_type", "")).startswith("qwen3_5")
    if is_qwen:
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
    text_model.gradient_checkpointing_enable()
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
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(torch.cuda.device_count()),
            str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else list(argv)),
            "--worker",
        ]
        return subprocess.run(command).returncode

    rank, world_size, _, device = _distributed_context(args.allow_cpu_smoke)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    torch.manual_seed(args.seed + rank)
    prompts_path = args.prompts or _find_prompts(args.input_root)
    rows = _rows(prompts_path, args.limit_prompts)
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
        torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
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
        lengths = cache.lengths[: len(rows)]
        if int(lengths.max()) > 4096:
            raise ValueError("存在超过 4096 token 的 prompt喵")
        epochs = max(1, args.epochs)
        if args.batch_tokens > 0:
            local_indices = partition_prompt_indices(len(rows), rank, world_size)
            batched_groups = plan_prompt_batches(
                lengths,
                prompt_indices=local_indices,
                max_tokens=args.batch_tokens,
                max_prompts=args.max_batch_prompts,
            )
            estimated_batches = len(batched_groups)
        else:
            batched_groups = None
            estimated_batches = len(_prompt_pairs(len(rows), world_size))
        steps_per_epoch = max(
            1, math.ceil(estimated_batches / max(1, args.grad_accum))
        )
        total_steps = args.max_steps or (steps_per_epoch * epochs)
        scheduler = _build_scheduler(
            optimizer, total_steps, max(1, total_steps // 10)
        )
        if args.resume:
            _load_training_state(args.resume, optimizer, scheduler)
        amp_enabled = dtype == torch.bfloat16
        args.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = args.output_dir / "train.log"
        log_handle = log_path.open("a", buffering=1) if rank == 0 else None
        if rank == 0:
            log_handle.write(
                f"start world_size={world_size} student={args.student} "
                f"projection={args.projection} rank={args.rank} step={step}\n"
            )
            print(
                f"[lora] trainable={sum(p.numel() for p in trainable):,} "
                f"world_size={world_size} total_steps={total_steps}喵",
                flush=True,
            )

        ddp_model.train()
        text_embedder.eval()
        start_epoch = min(epochs, step // steps_per_epoch)
        skip_groups = step % steps_per_epoch if start_epoch < epochs else 0
        for epoch in range(start_epoch, epochs):
            if step >= total_steps:
                break
            if batched_groups is not None:
                first_batch = (
                    skip_groups * args.grad_accum if epoch == start_epoch else 0
                )
                for group_start in range(
                    first_batch, len(batched_groups), args.grad_accum
                ):
                    if step >= total_steps:
                        break
                    group = batched_groups[
                        group_start : group_start + args.grad_accum
                    ]
                    optimizer.zero_grad(set_to_none=True)
                    loss_numerator = 0.0
                    cosine_numerator = 0.0
                    sample_count = 0
                    for batch_index, batch in enumerate(group):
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
                        teacher_flat = torch.from_numpy(
                            cache.read_prompts(batch, drop_first=False)
                        ).to(device=device, dtype=dtype)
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
                                and batch_index + 1 < len(group)
                            )
                            else nullcontext()
                        )
                        with sync_context, torch.autocast(
                            device_type=device.type,
                            dtype=dtype,
                            enabled=amp_enabled,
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
                            scaled_loss = loss / len(group)
                        scaled_loss.backward()
                        loss_numerator += float(loss.detach().cpu())
                        cosine_numerator += float(cosine.cpu())
                        sample_count += len(batch)
                    torch.nn.utils.clip_grad_norm_(
                        trainable, args.max_grad_norm
                    )
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    stats = torch.tensor(
                        [
                            loss_numerator,
                            cosine_numerator,
                            float(sample_count * world_size),
                        ],
                        device=device,
                    )
                    if world_size > 1:
                        torch.distributed.all_reduce(stats)
                    if rank == 0:
                        loss_value, cosine_value, count = stats.tolist()
                        loss_value /= max(count, 1.0)
                        cosine_value /= max(count, 1.0)
                        message = (
                            f"step={step} loss={loss_value:.6f} "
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
                    with sync_context, torch.autocast(
                        device_type=device.type, dtype=dtype, enabled=amp_enabled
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
                        f"step={step} loss={loss_value:.6f} "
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
