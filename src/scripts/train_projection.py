"""双 T4 闭式投影拟合。

输入: Kaggle 分片教师缓存、学生模型目录或 HF ID、同一 tokenizer。
输出: `potatoforge_moss_encoder_projection_v1` 六张量适配器。
预期: 两进程各流式处理不同 prompt，最终 all-reduce 统计量，rank 0 求解和保存；
        不切分验证集，λ 由 `--ridge-lambda` 显式给出喵。
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from moss_small_encoder.encode.encoder import TextEncoder
from moss_small_encoder.tokenizer import MOSS_TEMPLATE
from moss_small_encoder.train.alignment import (
    partition_prompt_indices,
    plan_prompt_batches,
)
from moss_small_encoder.train.cross_alignment import (
    align_hidden_sequence,
    build_alignment,
    detect_alignment_mode,
    load_donor_tokenizer,
    load_target_tokenizer,
    tokenizer_pad_id,
)
from moss_small_encoder.train.export import save_linear
from moss_small_encoder.train.projection import fit_projection, reduce_accumulator
from moss_small_encoder.train.ridge import (
    RidgeAccumulator,
    load_accumulator,
    save_accumulator,
)
from moss_small_encoder.train.sharded import TeacherShardCache
from moss_small_encoder.train.taps import config_layer_count, resolve_taps


def _distributed_context() -> tuple[int, int, int, torch.device]:
    """初始化 NCCL 或 Gloo，并返回 rank、world、local_rank 与设备喵。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    has_cuda = torch.cuda.device_count() > 0
    if world_size > 1:
        backend = "nccl" if has_cuda else "gloo"
        torch.distributed.init_process_group(backend)
    if has_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def _find_prompts(input_root: Path) -> Path:
    """在 Kaggle 输入目录中找到唯一的语料 prompts.jsonl喵。"""
    matches = sorted(input_root.rglob("prompts.jsonl"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"预期一个 prompts.jsonl，实际找到 {len(matches)} 个喵"
        )
    return matches[0]


def _resolve_model(source: str) -> Path | str:
    """本地目录直接使用，HF ID 只解析到 snapshot 目录喵。"""
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(source)


class QwenStudent:
    """复用项目 Qwen3.5 TextEncoder 的学生前向喵。"""

    def __init__(self, source: Path, device: torch.device, dtype: torch.dtype) -> None:
        """加载完整或量化 Qwen3.5 文本主干喵。"""
        self.encoder = TextEncoder(source, device=device, dtype=dtype)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, taps: tuple[int, ...]):
        """返回按 taps 顺序拼接的 `[B,T,K*H]` 特征喵。"""
        states = self.encoder.encode(input_ids, attention_mask, taps=taps)
        return torch.cat([states[tap].float() for tap in taps], dim=-1)


class AutoStudent:
    """通用 HuggingFace 模型的学生前向，要求 token 边界与教师一致喵。"""

    def __init__(self, source: Path, device: torch.device, dtype: torch.dtype) -> None:
        """用 AutoModel 加载不含语言模型头的主干喵。"""
        from transformers import AutoModel

        try:
            self.model = AutoModel.from_pretrained(source, dtype=dtype).to(device).eval()
        except (ValueError, TypeError):
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(
                source, dtype=dtype
            ).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, taps: tuple[int, ...]):
        """执行一次前向并拼接所选 hidden_states 下标喵。"""
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        states = output.hidden_states
        if states is None:
            raise RuntimeError("AutoModel 没有返回 hidden_states喵")
        return torch.cat([states[tap].float() for tap in taps], dim=-1)


def _pad_alignment_ids(
    alignments,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """把各 prompt 的 donor token ids 右 padding 成张量喵。"""
    lengths = [len(alignment.donor_ids) for alignment in alignments]
    width = max(lengths)
    ids = torch.full((len(alignments), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(alignments), width), dtype=torch.bool, device=device)
    for row, alignment in enumerate(alignments):
        length = len(alignment.donor_ids)
        ids[row, :length] = torch.tensor(
            alignment.donor_ids, dtype=torch.long, device=device
        )
        mask[row, :length] = True
    return ids, mask, lengths


def _load_rows(prompts_path: Path) -> list[dict]:
    """读取语料业务字段，保持文件原序喵。"""
    rows = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{prompts_path} 没有 prompts喵")
    return rows


def _projection_state_identity(
    corpus_fingerprint: str,
    args: argparse.Namespace,
    *,
    taps: tuple[int, ...],
    alignment: str,
    world_size: int,
) -> dict:
    """构造统计量可复用所需的任务身份喵。

    输入是教师语料指纹、影响学生特征和批划分的参数。
    输出是可直接写入 JSON 的身份字典。
    预期只有全部字段一致时，才允许恢复已有的 Ridge 统计量。
    """
    return {
        "version": 2,
        "corpus_fingerprint": corpus_fingerprint,
        "student": str(args.student),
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
        "taps": list(taps),
        "alignment": alignment,
        "dtype": args.dtype,
        "world_size": world_size,
        "limit_prompts": args.limit_prompts,
        "max_batch_tokens": args.max_batch_tokens,
        "max_batch_prompts": args.max_batch_prompts,
    }


def _load_projection_state(
    state_dir: Path,
    rank: int,
    identity: dict,
    device: torch.device,
) -> tuple[RidgeAccumulator | None, int]:
    """读取单个 rank 的 Ridge 统计量与已完成批次数喵。

    输入是断点目录、rank、当前任务身份和设备。
    输出是累加器与下一批从 1 开始的批序号；没有指针时返回 `(None, 0)`。
    预期任务身份不一致或统计文件损坏时立即失败，避免混入旧数据。
    """
    pointer = state_dir / f"rank-{rank}.json"
    if not pointer.is_file():
        return None, 0
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    if payload.get("identity") != identity:
        raise ValueError(f"投影断点配置不一致：{pointer}喵")
    next_batch = int(payload["next_batch"])
    accumulator_path = state_dir / str(payload["accumulator"])
    accumulator = load_accumulator(
        accumulator_path,
        drop_first=1,
        device=str(device),
    )
    if accumulator is None:
        raise ValueError(f"投影断点统计损坏：{accumulator_path}喵")
    return accumulator, next_batch


def _save_projection_state(
    state_dir: Path,
    rank: int,
    completed_batches: int,
    accumulator: RidgeAccumulator,
    identity: dict,
) -> None:
    """原子保存单个 rank 的 Ridge 统计量和已完成批次数喵。

    输入是断点目录、rank、游标、累加器与任务身份。
    输出是版本化 `.npz` 和原子替换后的 `rank-<n>.json`。
    预期进程中断最多留下无人引用的临时文件，不会暴露半写统计量。
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    accumulator_name = f"rank-{rank}-step-{completed_batches:08d}.npz"
    accumulator_path = state_dir / accumulator_name
    temporary_accumulator = state_dir / (
        f".rank-{rank}-step-{completed_batches:08d}.pending.npz"
    )
    save_accumulator(temporary_accumulator, accumulator)
    os.replace(temporary_accumulator, accumulator_path)

    pointer = state_dir / f"rank-{rank}.json"
    temporary_pointer = state_dir / f".rank-{rank}.json.tmp"
    temporary_pointer.write_text(
        json.dumps(
            {
                "identity": identity,
                "next_batch": completed_batches,
                "accumulator": accumulator_name,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_pointer, pointer)
    for old in state_dir.glob(f"rank-{rank}-step-*.npz"):
        if old != accumulator_path:
            old.unlink()


def _is_qwen35(source: Path) -> bool:
    """从 config.json 判断是否可直接使用项目的 Qwen3.5 TextEncoder喵。"""
    config_path = source / "config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    return str(text.get("model_type", "")).startswith("qwen3_5")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造双卡投影拟合参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--student", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--tokenizer-file", type=Path)
    parser.add_argument("--target-tokenizer-file", type=Path)
    parser.add_argument(
        "--alignment",
        choices=("auto", "same_token", "forced_target_seg", "char_overlap"),
        default="auto",
    )
    parser.add_argument(
        "--taps",
        default="auto",
        help="auto 按模型层数选择，或传 '0,4,8,-2' 手动覆盖",
    )
    parser.add_argument(
        "--method", choices=("ridge", "ridge_norm", "procrustes"), default="ridge"
    )
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=10000.0,
        help="固定 Ridge 正则强度，默认 10000，可手动覆盖喵",
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-prompts", type=int, default=64)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=100,
        help="每多少批保存一次统计，0 表示关闭喵",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        help="断点目录，默认是输出文件旁的 <输出名>.checkpoint喵",
    )
    parser.add_argument("--limit-prompts", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("output/projection.safetensors")
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.ridge_lambda < 0:
        parser.error("--ridge-lambda 必须非负喵")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every 必须非负喵")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """运行双卡流式闭式拟合并导出适配器喵。"""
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

    rank, world_size, _, device = _distributed_context()
    model_source = _resolve_model(args.student)
    model_path = Path(model_source) if isinstance(model_source, Path) else Path(model_source)
    model_config = json.loads(
        (model_path / "config.json").read_text(encoding="utf-8")
    )
    num_layers = config_layer_count(model_config)
    prompts_path = args.prompts or _find_prompts(args.input_root)
    rows = _load_rows(prompts_path)
    if args.limit_prompts is not None:
        rows = rows[: args.limit_prompts]
    taps = resolve_taps(args.taps, num_layers)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    with TeacherShardCache.open(args.input_root, prompts_path) as cache:
        if args.limit_prompts is not None:
            if args.limit_prompts > cache.n_prompts:
                raise ValueError("--limit-prompts 超过教师缓存 prompt 数喵")
        lengths = cache.lengths[: len(rows)]
        local_indices = partition_prompt_indices(len(rows), rank, world_size)
        batches = plan_prompt_batches(
            lengths,
            prompt_indices=local_indices,
            max_tokens=args.max_batch_tokens,
            max_prompts=args.max_batch_prompts,
        )
        target_tokenizer = load_target_tokenizer(args.target_tokenizer_file)
        donor_tokenizer = load_donor_tokenizer(
            model_path,
            args.tokenizer_file.expanduser() if args.tokenizer_file else None,
        )
        wrapped_texts = [
            MOSS_TEMPLATE.format(text=str(row["text"]).strip()) for row in rows
        ]
        alignment_mode = detect_alignment_mode(
            donor_tokenizer,
            target_tokenizer,
            wrapped_texts,
            args.alignment,
        )
        donor_pad_id = tokenizer_pad_id(donor_tokenizer)
        if rank == 0:
            print(
                f"[projection] alignment={alignment_mode} taps={taps}喵",
                flush=True,
            )
        state_identity = _projection_state_identity(
            cache.corpus_fingerprint,
            args,
            taps=taps,
            alignment=alignment_mode,
            world_size=world_size,
        )
        state_dir = (
            args.state_dir
            or args.output.with_name(f"{args.output.stem}.checkpoint")
        )
        if args.checkpoint_every > 0:
            accumulator, completed_batches = _load_projection_state(
                state_dir,
                rank,
                state_identity,
                device,
            )
        else:
            accumulator, completed_batches = None, 0
        if completed_batches > len(batches):
            raise ValueError(
                f"rank {rank} 的断点游标 {completed_batches} "
                f"超过当前批数 {len(batches)}喵"
            )
        if completed_batches and rank == 0:
            print(
                f"[projection] 从 rank 断点恢复，已完成批次 "
                f"{completed_batches}/{len(batches)}喵",
                flush=True,
            )

        student = None
        if completed_batches < len(batches):
            student = (
                QwenStudent(model_path, device, dtype)
                if _is_qwen35(model_path)
                else AutoStudent(model_path, device, dtype)
            )
        total_train_tokens = int(
            np.maximum(lengths[local_indices] - 1, 0).sum()
        )
        for batch_index, batch in enumerate(batches, 1):
            if batch_index <= completed_batches:
                continue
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
            actual = [alignment.target_length for alignment in alignments]
            if actual != expected:
                mismatch = next(
                    (index, got, want)
                    for index, got, want in zip(batch, actual, expected)
                    if got != want
                )
                raise ValueError(
                    f"prompt {mismatch[0]} 重分词为 {mismatch[1]} token，"
                    f"教师缓存为 {mismatch[2]} token，不能逐 token 对齐喵"
                )
            input_ids, attention_mask, donor_lengths = _pad_alignment_ids(
                alignments, donor_pad_id, device
            )
            with torch.inference_mode():
                hidden = student.hidden(input_ids, attention_mask, taps)
            aligned_rows = [
                align_hidden_sequence(
                    hidden[row, :donor_lengths[row]].float(),
                    alignment,
                ).to(torch.float32).cpu().numpy()
                for row, alignment in enumerate(alignments)
            ]
            x = np.concatenate(aligned_rows, axis=0)
            y = cache.read_prompts(batch, drop_first=False)
            if accumulator is None:
                accumulator = RidgeAccumulator(
                    x.shape[1], y.shape[1], drop_first=1, device=device
                )
            accumulator.add(x, y, lengths=expected)
            if (
                args.checkpoint_every > 0
                and batch_index % args.checkpoint_every == 0
            ):
                _save_projection_state(
                    state_dir,
                    rank,
                    batch_index,
                    accumulator,
                    state_identity,
                )
            if rank == 0 and batch_index % 20 == 0:
                print(
                    f"[projection] rank0 批 {batch_index}/{len(batches)} "
                    f"{accumulator.n:,}/{total_train_tokens:,} token喵",
                    flush=True,
                )
        if (
            args.checkpoint_every > 0
            and len(batches) > completed_batches
            and len(batches) % args.checkpoint_every != 0
        ):
            _save_projection_state(
                state_dir,
                rank,
                len(batches),
                accumulator,
                state_identity,
            )
        if accumulator is None:
            raise RuntimeError(f"rank {rank} 没有可训练 prompt喵")
        if student is not None:
            del student
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        accumulator = reduce_accumulator(accumulator)
        if rank == 0:
            solution = fit_projection(
                accumulator, method=args.method, ridge_lambda=args.ridge_lambda
            )
            metadata = {
                "method": args.method,
                "taps": ",".join(str(value) for value in taps),
                "d_in": int(solution.W.shape[0]),
                "d_out": int(solution.W.shape[1]),
                "n_prompts": len(rows),
                "n_train_tokens": int(accumulator.n),
                "ridge_lambda": args.ridge_lambda,
                "student": str(args.student),
                "source_layer": "multi_tap_concat",
                "target_layer": "last_normalized",
                "world_size": world_size,
                "alignment": alignment_mode,
                "taps_mode": "auto" if args.taps == "auto" else "manual",
            }
            save_linear(
                args.output, solution, meta=metadata, sink=cache.sink
            )
            print(
                f"[projection] 已导出 {args.output}："
                f"{solution.W.shape[0]} -> {solution.W.shape[1]}，"
                f"{accumulator.n:,} token，method={args.method}喵",
                flush=True,
            )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
