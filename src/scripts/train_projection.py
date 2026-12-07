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
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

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
    """初始化 Gloo，并返回 rank、world、local_rank 与设备喵。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    has_cuda = torch.cuda.device_count() > 0
    if world_size > 1:
        # 唯一一次集合通信是收尾时的 CPU 统计量求和，用 gloo 就够；
        # 这样缩尾阶段不初始化 NCCL，也不让 GPU 驱动参与通信喵。
        torch.distributed.init_process_group("gloo")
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


def _prepare_batch(
    batch,
    texts,
    donor_tokenizer,
    target_tokenizer,
    mode: str,
    forced_cache: dict[int, list[int]],
    pad_id: int,
    lengths,
):
    """构造一批对齐结果与 CPU 输入张量，供后台线程预取喵。

    输入:
        batch: prompt 下标列表。
        texts: 已套模板的全部提示词。
        donor/target tokenizer: 学生与教师 tokenizer。
        mode: 对齐模式。
        forced_cache: 目标 token 到学生子 token 的缓存。
        pad_id: 学生 tokenizer 的 padding id。
        lengths: 教师缓存里每条 prompt 的 token 数。
    输出:
        `(batch, alignments, expected, input_ids, attention_mask, donor_lengths)`，
        张量都在 CPU，主线程再搬到 GPU。
    预期:
        重分词长度与教师缓存不一致时立即失败喵。
    """
    alignments = [
        build_alignment(
            texts[index],
            donor_tokenizer,
            target_tokenizer,
            mode,
            forced_cache=forced_cache,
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
        alignments, pad_id, torch.device("cpu")
    )
    return batch, alignments, expected, input_ids, attention_mask, donor_lengths


def _iter_prepared_batches(
    batches,
    texts,
    donor_tokenizer,
    target_tokenizer,
    mode: str,
    forced_cache: dict[int, list[int]],
    pad_id: int,
    lengths,
):
    """后台提前准备下一批对齐，和当前批的 GPU 计算重叠喵。

    输入与 `_prepare_batch` 相同。
    输出:
        逐批产出 `_prepare_batch` 的六元组。
    预期:
        后台线程只提前一批；调用方应显式 `close()` 收尾喵。
    """
    if not batches:
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            _prepare_batch,
            batches[0],
            texts,
            donor_tokenizer,
            target_tokenizer,
            mode,
            forced_cache,
            pad_id,
            lengths,
        )
        for index in range(len(batches)):
            item = future.result()
            if index + 1 < len(batches):
                future = pool.submit(
                    _prepare_batch,
                    batches[index + 1],
                    texts,
                    donor_tokenizer,
                    target_tokenizer,
                    mode,
                    forced_cache,
                    pad_id,
                    lengths,
                )
            yield item


BATCH_CANDIDATES = (32768, 40960, 49152, 57344, 65536)


def choose_batch_budget(
    candidates: Sequence[int],
    peaks: Mapping[int, int | None],
    total_bytes: int,
    fraction: float,
    fallback: int,
) -> int:
    """从显存探针结果里选最大可行预算喵。

    输入:
        candidates: 候选 token 预算，升序或乱序均可。
        peaks: `预算 -> 峰值字节`；None 表示 OOM。
        total_bytes: 单卡总显存。
        fraction: 允许占用的比例，例如 0.85。
        fallback: 没有任何候选达标时返回的预算。
    输出:
        不超过 `total_bytes * fraction` 的最大候选，否则 fallback喵。
    """
    best = int(fallback)
    for candidate in sorted(candidates):
        peak = peaks.get(int(candidate))
        if peak is None:
            continue
        if int(peak) <= int(total_bytes * fraction):
            best = int(candidate)
    return best


def _min_across_ranks(value: int) -> int:
    """跨 rank 取最小 batch 预算，集合通信张量固定放在 CPU 喵。

    输入:
        value: 本 rank 由显存探针选出的 token 预算。
    输出:
        所有 rank 的最小预算；未初始化分布式时原样返回。
    预期:
        进程组后端是 gloo，只接受 CPU 张量；
        这里不把张量建到 CUDA 上，避免探针末尾抛设备不支持喵。
    """
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
    ):
        return int(value)
    flag = torch.tensor([int(value)], dtype=torch.int64)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return int(flag.item())


def _read_resume_budget(pointer: Path) -> tuple[int, int] | None:
    """从断点指针读回上次选定的 batch 预算喵。"""
    try:
        payload = json.loads(Path(pointer).read_text(encoding="utf-8"))
        identity = payload.get("identity") or {}
        batch_tokens = identity.get("max_batch_tokens")
        padded = identity.get("max_padded_tokens")
        if isinstance(batch_tokens, int) and isinstance(padded, int):
            return batch_tokens, padded
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _probe_batch_budget(
    student,
    taps: tuple[int, ...],
    lengths,
    local_indices,
    args: argparse.Namespace,
    device: torch.device,
    pad_id: int,
    texts: Sequence[str],
    donor_tokenizer,
    target_tokenizer,
    alignment_mode: str,
    d_out: int,
) -> tuple[int, dict[int, int | None]]:
    """用真实第一批形状探测最大可行 batch 预算喵。

    输入:
        student: 已加载的学生编码器。
        taps/lengths/local_indices: 与训练相同的抽头、长度和分片。
        args: 含 `max_batch_prompts` 与 `auto_batch_fraction`。
        device: 当前 rank 的 CUDA 设备。
        pad_id/texts/tokenizers/alignment_mode: 用于构造真实对齐。
        d_out: 教师维度。
    输出:
        `(选定预算, 预算->峰值字节)`；OOM 的候选记为 None。
    预期:
        只做前向与一次假 Ridge 累加，不写任何断点；
        结束后释放探针张量并清空显存缓存喵。
    """
    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    peaks: dict[int, int | None] = {}
    cache: dict[int, list[int]] = {}
    for candidate in BATCH_CANDIDATES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            plan = plan_prompt_batches(
                lengths,
                prompt_indices=local_indices,
                max_tokens=candidate,
                max_prompts=args.max_batch_prompts,
                max_padded_tokens=2 * candidate,
            )
            if not plan:
                continue
            prepared = _prepare_batch(
                plan[0],
                texts,
                donor_tokenizer,
                target_tokenizer,
                alignment_mode,
                cache,
                pad_id,
                lengths,
            )
            _, alignments, expected, ids_cpu, mask_cpu, donor_lengths = prepared
            ids = ids_cpu.to(device)
            mask = mask_cpu.to(device)
            with torch.inference_mode():
                hidden = student.hidden(ids, mask, taps)
                aligned = _align_batch(hidden, alignments, donor_lengths)
            dummy = RidgeAccumulator(
                int(aligned.shape[1]), int(d_out), drop_first=1, device=device
            )
            teacher = torch.randn(
                int(aligned.shape[0]),
                int(d_out),
                device=device,
                dtype=torch.float32,
            )
            dummy.add_tensor(aligned, teacher, lengths=expected)
            peaks[candidate] = int(torch.cuda.max_memory_allocated(device))
            del dummy, teacher, aligned, hidden, ids, mask
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            peaks[candidate] = None
            torch.cuda.empty_cache()
    chosen = choose_batch_budget(
        BATCH_CANDIDATES,
        peaks,
        total_bytes,
        float(getattr(args, "auto_batch_fraction", 0.85)),
        args.max_batch_tokens,
    )
    chosen = _min_across_ranks(chosen)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return chosen, peaks


def _resolve_model(source: str) -> Path | str:
    """本地目录直接使用，HF ID 只解析到 snapshot 目录喵。

    输入:
        source: 本地模型目录、Kaggle 挂载路径或 HuggingFace 仓库 ID。
    输出:
        含 `config.json` 的本地目录或已下载的 snapshot 路径。
    预期:
        目录缺 `config.json` 时向下唯一查找；绝对路径不存在直接失败，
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

    return snapshot_download(source, token=os.environ.get("HF_TOKEN") or None)


class QwenStudent:
    """复用项目 Qwen3.5 TextEncoder 的学生前向喵。"""

    def __init__(self, source: Path, device: torch.device, dtype: torch.dtype) -> None:
        """加载完整或量化 Qwen3.5 文本主干喵。"""
        from moss_small_encoder.encode.encoder import TextEncoder

        self.encoder = TextEncoder(source, device=device, dtype=dtype)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, taps: tuple[int, ...]):
        """返回按 taps 顺序拼接的 `[B,T,K*H]` 特征，保持模型 dtype 喵。"""
        states = self.encoder.encode(input_ids, attention_mask, taps=taps)
        return torch.cat([states[tap] for tap in taps], dim=-1)


class AutoStudent:
    """通用 HuggingFace 因果 LM 的文本主干前向喵。"""

    def __init__(self, source: Path, device: torch.device, dtype: torch.dtype) -> None:
        """用 AutoModel 加载不含语言模型头的主干喵。"""
        from transformers import AutoModel, AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype)
        except (ValueError, TypeError, OSError):
            model = AutoModel.from_pretrained(source, dtype=dtype)
        backbone = getattr(model, "model", None)
        if backbone is None:
            backbone = getattr(model, "transformer", model)
        self.model = backbone.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, taps: tuple[int, ...]):
        """执行一次前向并拼接所选 hidden_states 下标，保持模型 dtype 喵。"""
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        states = output.hidden_states
        if states is None:
            raise RuntimeError("AutoModel 没有返回 hidden_states喵")
        return torch.cat([states[tap] for tap in taps], dim=-1)


def _align_batch(
    hidden: torch.Tensor,
    alignments,
    donor_lengths: Sequence[int],
) -> torch.Tensor:
    """把一批学生隐状态对齐到教师 token 网格，结果留在原设备喵。

    输入:
        hidden: `[B,T_donor,d]` 学生隐状态。
        alignments: 每条的 `PromptAlignment`。
        donor_lengths: 每条真实学生 token 数，用来切掉右 padding。
    输出:
        `[sum(T_target), d]` 对齐后的学生特征，dtype 与设备同 `hidden`。
    预期:
        每条只取真实 token，gather 或重采样后按批顺序拼接喵。
    """
    rows = [
        align_hidden_sequence(hidden[row, : int(donor_lengths[row])], alignment)
        for row, alignment in enumerate(alignments)
    ]
    if not rows:
        return hidden.new_zeros((0, int(hidden.shape[-1])))
    return torch.cat(rows, dim=0)


def _iter_teacher_reads(cache, batches, drop_first: bool = False):
    """按批顺序预读教师特征，让磁盘读取与上一批计算重叠喵。

    输入:
        cache: 提供 `read_prompts(batch, drop_first)` 的教师缓存。
        batches: 已切好的批列表。
        drop_first: 是否丢弃每条 prompt 的 token 0。
    输出:
        逐批产出 `[tokens, d_out]` float32 numpy 数组。
    预期:
        后台线程只提前一批读取；调用方应显式 `close()`，
        确保退出时后台读取已经收尾，不会碰到已关闭的分片文件喵。
    """
    if not batches:
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(cache.read_prompts, batches[0], drop_first)
        for index in range(len(batches)):
            rows = future.result()
            if index + 1 < len(batches):
                future = pool.submit(
                    cache.read_prompts, batches[index + 1], drop_first
                )
            yield rows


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
        "version": 3,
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
        "max_padded_tokens": args.max_padded_tokens,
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


def _download_state_dataset(
    handle: str,
    state_dir: Path,
    input_root: Path = Path("/kaggle/input"),
) -> None:
    """把上次会话的断点复制到可写目录喵。

    输入:
        handle: `owner/slug`，状态数据集引用。
        state_dir: 本会话可写的断点目录。
        input_root: Kaggle 挂载根，测试时可传临时目录。
    输出:
        无；有挂载时从 `/kaggle/input/<slug>` 复制，否则退回 kagglehub 下载。
    预期:
        本地已有 `rank-0.json` 时跳过；数据集里没有断点时复制空目录，
        训练从头开始喵。
    """
    state_dir = Path(state_dir)
    if (state_dir / "rank-0.json").is_file():
        print(f"[projection] 本地已有断点，跳过下载 {handle}喵", flush=True)
        return
    slug = handle.split("/", 1)[-1]
    mounted = Path(input_root) / slug
    if mounted.is_dir():
        source = mounted
        source_kind = "挂载"
    else:
        import kagglehub

        source = Path(kagglehub.dataset_download(handle))
        source_kind = "kagglehub"
    state_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in source.rglob("*"):
        if not item.is_file():
            continue
        target = state_dir / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        copied += 1
    print(
        f"[projection] 从 {handle}（{source_kind}）恢复断点："
        f"{copied} 个文件 -> {state_dir}喵",
        flush=True,
    )


def _upload_state_dataset(handle: str, state_dir: Path, note: str) -> None:
    """把当前断点目录上传成 Kaggle Dataset 新版本喵。

    输入:
        handle: `owner/slug`。
        state_dir: 含 `rank-0.json` 与最新 `.npz` 的目录。
        note: 版本说明，例如 `step 400`。
    输出:
        无；数据集新增一个版本。
    预期:
        只在单 rank 断点上调用，避免多 rank 同时写同一数据集喵。
    """
    import kagglehub

    kagglehub.dataset_upload(
        handle,
        str(Path(state_dir)),
        version_notes=note,
    )
    print(f"[projection] 断点已上传 {handle}：{note}喵", flush=True)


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
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="学生前向精度，默认 bfloat16；float16 只在显式指定时启用喵",
    )
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-prompts", type=int, default=64)
    parser.add_argument(
        "--max-padded-tokens",
        type=int,
        default=0,
        help="每批补齐后 token 上限；0 表示 max-batch-tokens 的 2 倍喵",
    )
    parser.add_argument(
        "--auto-batch",
        action="store_true",
        help="启动时用真实第一批探测最大可行 batch 预算喵",
    )
    parser.add_argument(
        "--auto-batch-fraction",
        type=float,
        default=0.85,
        help="自动 batch 允许占用的显存比例喵",
    )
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
    parser.add_argument(
        "--state-dataset",
        default="",
        help="跨会话断点的 Kaggle Dataset（owner/slug），空表示不上传喵",
    )
    parser.add_argument(
        "--state-upload-every",
        type=int,
        default=2,
        help="每几次 checkpoint 上传一次断点；0 表示只在结束时上传喵",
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
    if args.max_padded_tokens < 0:
        parser.error("--max-padded-tokens 必须非负喵")
    if args.state_upload_every < 0:
        parser.error("--state-upload-every 必须非负喵")
    if args.state_dataset and "/" not in args.state_dataset:
        parser.error("--state-dataset 必须是 owner/slug喵")
    if not 0 < args.auto_batch_fraction <= 1:
        parser.error("--auto-batch-fraction 必须在 (0, 1] 内喵")
    if args.max_padded_tokens == 0:
        args.max_padded_tokens = 2 * args.max_batch_tokens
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
    print(
        f"[projection] rank{rank}/{world_size} 启动："
        f"device={device} pid={os.getpid()}喵",
        flush=True,
    )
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
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    with TeacherShardCache.open(args.input_root, prompts_path) as cache:
        if args.limit_prompts is not None:
            if args.limit_prompts > cache.n_prompts:
                raise ValueError("--limit-prompts 超过教师缓存 prompt 数喵")
        lengths = cache.lengths[: len(rows)]
        print(
            f"[projection] rank{rank}/{world_size} teacher "
            f"n_prompts={cache.n_prompts} "
            f"n_tokens={cache.n_tokens} d_out={cache.d_out}喵",
            flush=True,
        )
        local_indices = partition_prompt_indices(len(rows), rank, world_size)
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
        print(
            f"[projection] rank{rank}/{world_size} alignment={alignment_mode} "
            f"taps={taps} dtype={args.dtype} "
            f"补齐上限={args.max_padded_tokens} "
            f"threads={torch.get_num_threads()}喵",
            flush=True,
        )
        state_dir = (
            args.state_dir
            or args.output.with_name(f"{args.output.stem}.checkpoint")
        )
        if args.state_dataset:
            if world_size > 1:
                raise ValueError("--state-dataset 目前只支持 world_size=1喵")
            print(
                f"[projection] rank{rank}/{world_size} "
                f"跨会话断点数据集={args.state_dataset}喵",
                flush=True,
            )
            _download_state_dataset(args.state_dataset, state_dir)
        probe_student = None
        if args.auto_batch:
            pointer = state_dir / "rank-0.json"
            resumed = _read_resume_budget(pointer) if pointer.is_file() else None
            if resumed is not None:
                args.max_batch_tokens, args.max_padded_tokens = resumed
                print(
                    f"[projection] rank{rank}/{world_size} "
                    f"auto-batch 沿用断点预算 "
                    f"{args.max_batch_tokens}喵",
                    flush=True,
                )
            else:
                probe_student = (
                    QwenStudent(model_path, device, dtype)
                    if _is_qwen35(model_path)
                    else AutoStudent(model_path, device, dtype)
                )
                chosen, peaks = _probe_batch_budget(
                    probe_student,
                    taps,
                    lengths,
                    local_indices,
                    args,
                    device,
                    donor_pad_id,
                    wrapped_texts,
                    donor_tokenizer,
                    target_tokenizer,
                    alignment_mode,
                    int(cache.d_out),
                )
                args.max_batch_tokens = int(chosen)
                args.max_padded_tokens = 2 * int(chosen)
                for candidate in BATCH_CANDIDATES:
                    peak = peaks.get(candidate)
                    label = (
                        "OOM"
                        if peak is None
                        else f"{peak / (1024**3):.2f}GiB"
                    )
                    print(
                        f"[projection] rank{rank}/{world_size} "
                        f"auto-batch {candidate}: {label}喵",
                        flush=True,
                    )
                print(
                    f"[projection] rank{rank}/{world_size} auto-batch 选定 "
                    f"{args.max_batch_tokens}喵",
                    flush=True,
                )
        batches = plan_prompt_batches(
            lengths,
            prompt_indices=local_indices,
            max_tokens=args.max_batch_tokens,
            max_prompts=args.max_batch_prompts,
            max_padded_tokens=args.max_padded_tokens,
        )
        state_identity = _projection_state_identity(
            cache.corpus_fingerprint,
            args,
            taps=taps,
            alignment=alignment_mode,
            world_size=world_size,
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
        if completed_batches:
            print(
                f"[projection] rank{rank}/{world_size} 从 rank 断点恢复，"
                f"已完成批次 {completed_batches}/{len(batches)}喵",
                flush=True,
            )

        student = probe_student
        if student is None and completed_batches < len(batches):
            student = (
                QwenStudent(model_path, device, dtype)
                if _is_qwen35(model_path)
                else AutoStudent(model_path, device, dtype)
            )
        total_train_tokens = int(
            np.maximum(lengths[local_indices] - 1, 0).sum()
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pending_batches = batches[completed_batches:]
        report_every = 20 if len(pending_batches) >= 100 else 1
        forced_cache: dict[int, list[int]] = {}
        teacher_reader = _iter_teacher_reads(
            cache, batches[completed_batches:], drop_first=False
        )
        prepared = _iter_prepared_batches(
            batches[completed_batches:],
            wrapped_texts,
            donor_tokenizer,
            target_tokenizer,
            alignment_mode,
            forced_cache,
            donor_pad_id,
            lengths,
        )
        started = time.perf_counter()
        processed_tokens = 0
        last_state_upload = -1
        print(
            f"[projection] rank{rank}/{world_size} 开跑："
            f"{len(pending_batches)} 批，{total_train_tokens:,} token，"
            f"device={device}喵",
            flush=True,
        )
        for batch_index, item in enumerate(prepared, completed_batches + 1):
            (
                batch,
                alignments,
                expected,
                input_ids_cpu,
                attention_mask_cpu,
                donor_lengths,
            ) = item
            print(
                f"[projection] rank{rank} 批 {batch_index}/{len(batches)} 开始："
                f"input={tuple(input_ids_cpu.shape)} 条数={len(batch)}喵",
                flush=True,
            )
            input_ids = input_ids_cpu.to(device)
            attention_mask = attention_mask_cpu.to(device)
            with torch.inference_mode():
                hidden = student.hidden(input_ids, attention_mask, taps)
                aligned = _align_batch(hidden, alignments, donor_lengths)
            y = next(teacher_reader)
            teacher = torch.from_numpy(y).to(device=device, dtype=torch.float32)
            del y
            if accumulator is None:
                accumulator = RidgeAccumulator(
                    int(aligned.shape[1]),
                    int(teacher.shape[1]),
                    drop_first=1,
                    device=device,
                )
            before = accumulator.n
            accumulator.add_tensor(aligned, teacher, lengths=expected)
            processed_tokens += accumulator.n - before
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
                if (
                    args.state_dataset
                    and rank == 0
                    and args.state_upload_every > 0
                    and batch_index % args.state_upload_every == 0
                ):
                    _upload_state_dataset(
                        args.state_dataset,
                        state_dir,
                        f"step {batch_index}",
                    )
                    last_state_upload = batch_index
            if batch_index % report_every == 0:
                elapsed = time.perf_counter() - started
                rate = processed_tokens / elapsed if elapsed > 0 else 0.0
                util = ""
                if device.type == "cuda":
                    try:
                        util = f" util={torch.cuda.utilization(device)}%"
                    except Exception:
                        util = ""
                    peak = torch.cuda.max_memory_allocated(device) / (1024**3)
                    util += f" peak={peak:.2f}GiB"
                print(
                    f"[projection] rank{rank}/{world_size} 批 "
                    f"{batch_index}/{len(batches)} "
                    f"本 rank {accumulator.n:,}/{total_train_tokens:,} token "
                    f"{rate:,.0f} tok/s{util}喵",
                    flush=True,
                )
        teacher_reader.close()
        prepared.close()
        if processed_tokens:
            elapsed = time.perf_counter() - started
            print(
                f"[projection] rank{rank}/{world_size} 本 rank 结束："
                f"{processed_tokens:,} token / "
                f"{elapsed:.1f} s = {processed_tokens / elapsed:,.0f} tok/s喵",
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
        if (
            args.state_dataset
            and rank == 0
            and processed_tokens
            and last_state_upload != len(batches)
        ):
            _upload_state_dataset(
                args.state_dataset,
                state_dir,
                f"final {len(batches)}",
            )
        if accumulator is None:
            raise RuntimeError(f"rank {rank} 没有可训练 prompt喵")
        if student is not None:
            del student
        if device.type == "cuda":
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
                "dtype": args.dtype,
                "max_padded_tokens": args.max_padded_tokens,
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
