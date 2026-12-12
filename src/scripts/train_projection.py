"""双 T4 闭式投影拟合。

输入: Kaggle 分片教师缓存、学生模型目录或 HF ID、同一 tokenizer。
输出: `potatoforge_moss_encoder_projection_v1` 六张量适配器。
预期: 两进程各流式处理不同 prompt，最终 all-reduce 统计量，rank 0 求解和保存；
        不切分验证集，λ 由 `--ridge-lambda` 显式给出喵。
"""

from __future__ import annotations

import os

if os.name != "nt":
    # expandable_segments 只有 Linux 的 CUDA 分配器实现；Windows 上设了只会刷警告喵
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Mapping, Sequence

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
from moss_small_encoder.train.kaggle_state import (
    download_state_dataset,
    upload_state_dataset,
)
from moss_small_encoder.train.projection import fit_projection, reduce_accumulator
from moss_small_encoder.train.ridge import (
    RidgeAccumulator,
    load_accumulator,
    save_accumulator,
)
from moss_small_encoder.train.sharded import TeacherShardCache
from moss_small_encoder.train import accelerator
from moss_small_encoder.train.taps import config_layer_count, resolve_taps


def _distributed_context(prefer: str = "auto") -> tuple[int, int, int, torch.device]:
    """初始化进程组，返回 rank、world、local_rank 与设备喵。

    输入:
        prefer: `auto` / `cuda` / `xla` / `cpu`。
    输出:
        `(rank, world_size, local_rank, device)`。
    预期:
        集合通信仍用 gloo（只在收尾传 CPU 统计量，TCP 就够）；
        设备按 prefer 解析，TPU 时返回 `xla`，CUDA 时设置当前卡喵。
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = accelerator.resolve_device(prefer)
    if world_size > 1:
        # 唯一一次集合通信是收尾时的 CPU 统计量求和，用 gloo 就够；
        # 这样缩尾阶段不初始化 NCCL，也不让 GPU 驱动参与通信喵。
        # 超时写成显式 1800 秒并打进日志，不靠默认值：
        # 分活之后每回合只会等分钟级，真死等就在 30 分钟报错，不会空转到会话上限喵。
        timeout = timedelta(minutes=30)
        torch.distributed.init_process_group("gloo", timeout=timeout)
        print(
            f"[projection] 进程组 gloo 超时={int(timeout.total_seconds())}s喵",
            flush=True,
        )
    if accelerator.is_xla(device):
        # 多进程时按 local_rank 绑到各自的 TPU 核心；单进程就用默认设备喵
        if world_size > 1:
            device = torch.device("xla", local_rank)
    elif device.type == "cuda":
        # WORLD_SIZE 大于可见卡数时不要抛 invalid device ordinal，直接退回 CPU 喵
        if local_rank >= torch.cuda.device_count():
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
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

MAX_ATTENTION_ELEMENTS = 268_435_456


MAX_ATTENTION_ELEMENTS = 268_435_456


def attention_heads(student) -> int:
    """取学生主干的查询头数，取不到就按 32 保守估计喵。

    输入:
        student: `QwenStudent` 或 `AutoStudent` 实例。
    输出:
        注意力头数，恒为正整数。
    预期:
        注意力矩阵元素数是 `条数 × 头数 × 长度²`，头数只进乘法，
        取大一点只会让批更小，不会让显存估算偏小喵。
    """
    for name in ("model", "encoder"):
        holder = getattr(student, name, None)
        config = getattr(holder, "config", None)
        if config is None:
            continue
        for field in ("num_attention_heads", "num_key_value_heads"):
            value = getattr(config, field, None)
            if isinstance(value, int) and value > 0:
                return value
    return 32


def _iter_bounded_batches(
    items,
    pad_id: int,
    heads: int,
    elements_budget: int,
    log=None,
):
    """按真实学生宽度拆批，直到注意力张量不超预算喵。

    输入:
        items: `_iter_prepared_batches` 产出的六元组流，对齐结果已建好。
        pad_id: 学生 padding id。
        heads: 注意力头数。
        elements_budget: 每批 `条数 × 头数 × 宽度²` 的元素上限。
        log: 可选回调，签名 `(条数, 宽度, 元素数)`，超限时调用。
    输出:
        九元组流：批下标、对齐、教师长度、ids、mask、学生长度、
        原始批序号、教师行起点、教师行终点，顺序与输入一致。
    预期:
        宽度取学生强制分段后的真实长度，不是教师 token 数；学生词表更小会把
        同一段文本切成更多 token，只看教师长度会估小，平方之后偏差放大，
        所以这里按准备好的张量实测宽度再钳一次，超限批对半拆并复用对齐结果。
        教师行区间由每条 prompt 的教师长度累加得到，拆批后仍能对上原块喵。
    """
    for item_index, (batch, alignments, expected, _ids, _mask, _lengths) in enumerate(
        items
    ):
        offsets = [0]
        for value in expected:
            offsets.append(offsets[-1] + int(value))
        stack = [(0, len(batch))]
        while stack:
            low, high = stack.pop()
            count = high - low
            ids, mask, lengths = _pad_alignment_ids(
                alignments[low:high], pad_id, torch.device("cpu")
            )
            width = int(ids.shape[1])
            elements = count * int(heads) * width * width
            if elements <= elements_budget or count <= 1:
                yield (
                    batch[low:high],
                    alignments[low:high],
                    expected[low:high],
                    ids,
                    mask,
                    lengths,
                    item_index,
                    offsets[low],
                    offsets[high],
                )
                continue
            if log is not None:
                log(count, width, elements)
            middle = (low + high) // 2
            stack.append((middle, high))
            stack.append((low, middle))


def balance_batches(
    batches: Sequence[Sequence[int]],
    lengths: Sequence[int],
    world_size: int,
) -> list[list[Sequence[int]]]:
    """按批内 token 总量把一回合的批分给各 rank喵。

    输入:
        batches: 本回合的批列表，每个批是若干 prompt 下标。
        lengths: 每个 prompt 的 token 数，按 prompt 下标索引。
        world_size: rank 数，必须为正。
    输出:
        长度等于 `world_size` 的列表，第 r 项是 rank r 分到的批喵。
    预期:
        贪心分配：每个批交给当前累计 token 最少的 rank。语料按长度降序，
        按批数均分会让长句批全落一个 rank，那个 rank 干得久，另一个在
        `all_gather` 上等满 1800 秒就超时；按 token 均衡后两边耗时接近喵。
    """
    if world_size <= 0:
        raise ValueError("world_size 必须为正喵")
    buckets: list[list[Sequence[int]]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for batch in batches:
        cost = sum(int(lengths[index]) for index in batch)
        target = min(range(world_size), key=lambda rank: loads[rank])
        buckets[target].append(batch)
        loads[target] += cost
    return buckets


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
    if device.type != "cuda":
        # TPU 上没有 CUDA 的显存读数接口，auto-batch 探针只服务 CUDA；
        # 非 CUDA 设备直接沿用调用方指定的预算，避免启动即抛喵
        print(
            f"[projection] 非 CUDA 设备({device})跳过 auto-batch 探针，"
            f"沿用预算 {args.max_batch_tokens}喵",
            flush=True,
        )
        return int(args.max_batch_tokens), {}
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


def _iter_teacher_reads(cache, batches, drop_first: bool = False, offset: int = 0, index_map=None):
    """按批顺序预读教师特征，让磁盘读取与上一批计算重叠喵。

    输入:
        cache: 提供 `read_prompts(batch, drop_first)` 的教师缓存。
        batches: 已切好的批列表，里面的下标是「相对当前子集」的本地下标。
        drop_first: 是否丢弃每条 prompt 的 token 0。
        offset: 本地下标到全局 prompt 下标的偏移；取尾部子集时非零喵。
        index_map: 可选全局下标表；给了就按 `index_map[本地下标]` 读取，
            用于等距块采样这种非连续子集喵。
    输出:
        逐批产出 `[tokens, d_out]` float32 numpy 数组。
    预期:
        后台线程只提前一批读取；调用方应显式 `close()`，
        确保退出时后台读取已经收尾，不会碰到已关闭的分片文件喵。
    """
    if not batches:
        return
    from concurrent.futures import ThreadPoolExecutor

    def read(batch):
        """把本地批下标平移到全局下标后再读教师特征喵。"""
        if index_map is not None:
            return cache.read_prompts(
                [int(index_map[index]) for index in batch], drop_first
            )
        return cache.read_prompts([int(index) + offset for index in batch], drop_first)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(read, batches[0])
        for index in range(len(batches)):
            rows = future.result()
            if index + 1 < len(batches):
                future = pool.submit(read, batches[index + 1])
            yield rows


def _agree_completed_rounds(
    local_rounds: int, total_rounds: int, world_size: int
) -> int:
    """确认各 rank 的断点回合一致，避免同一批统计量被重复累加喵。

    输入:
        local_rounds: 本 rank 断点里已完成的回合数。
        total_rounds: 当前参数下的总回合数，各 rank 相同。
        world_size: 进程数。
    输出: 所有 rank 一致的已完成回合数；单卡或未初始化分布式时原样返回。
    预期:
        条件由 all_gather 的结果算出，所以不一致时所有 rank 同时报错，
        绝不静默取最小值，避免把已经算过的回合再加一遍喵。
    """
    if world_size <= 1 or not torch.distributed.is_initialized():
        if not 0 <= int(local_rounds) <= int(total_rounds):
            raise ValueError(f"断点回合 {local_rounds} 超出 0..{total_rounds}喵")
        return int(local_rounds)
    local = torch.tensor([int(local_rounds)], dtype=torch.int64)
    gathered = [torch.zeros(1, dtype=torch.int64) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, local)
    seen = sorted({int(item.item()) for item in gathered})
    if len(seen) != 1 or not 0 <= seen[0] <= int(total_rounds):
        raise ValueError(
            f"各 rank 断点回合不一致：{seen}，总回合 {total_rounds}，"
            "请清空断点目录后重跑喵"
        )
    return seen[0]


def _gather_speeds(
    local_tokens: int,
    local_seconds: float,
    world_size: int,
    previous: Sequence[float],
) -> list[float]:
    """汇总各 rank 本回合速度，作为下一回合分活的权重喵。

    输入:
        local_tokens: 本 rank 本回合实际累加的 token 数。
        local_seconds: 本回合墙钟耗时。
        world_size: 进程数。
        previous: 上一回合权重；本回合没分到活的 rank 沿用旧值。
    输出: 长度 world_size 的 token/秒 列表，所有 rank 完全一致。
    预期:
        集合通信张量固定放在 CPU；单卡或未初始化分布式时直接返回本 rank 速度喵。
    """
    rate = float(local_tokens) / float(local_seconds) if local_seconds > 0 else 0.0
    if world_size <= 1 or not torch.distributed.is_initialized():
        return [max(rate, 1e-9)]
    local = torch.tensor(
        [float(local_tokens), float(local_seconds)], dtype=torch.float64
    )
    gathered = [torch.zeros(2, dtype=torch.float64) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, local)
    speeds: list[float] = []
    for index, item in enumerate(gathered):
        tokens = float(item[0].item())
        seconds = float(item[1].item())
        value = tokens / seconds if seconds > 0 else 0.0
        if value <= 0.0 and index < len(previous):
            value = float(previous[index])
        speeds.append(max(value, 1e-9))
    return speeds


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


def sample_block_indices(
    total: int,
    *,
    limit: int | None,
    block: int = 1,
    stride: int = 0,
) -> list[int]:
    """等距抽取连续块，块内相邻、块间铺满全语料喵。

    输入:
        total: 语料总行数。
        limit: 最多抽多少行；None 表示全要。
        block: 每块连续多少行，必须为正。
        stride: 块起点之间的行距；0 表示按 total/limit 自动铺满全语料。
    输出:
        原始语料行下标列表，顺序保持升序，长度不超过 limit。
    预期:
        块内连续以保留相邻 prompt 的长度相近性，块间等距让样本覆盖
        从头到尾的长度分布；步长小于块长会重叠重复抽样，直接报错喵。
    """
    if total < 0:
        raise ValueError("total 必须非负喵")
    if block <= 0:
        raise ValueError("block 必须为正喵")
    if stride < 0:
        raise ValueError("stride 必须非负喵")
    if stride > 0 and stride < block:
        raise ValueError("stride 不能小于 block喵")
    cap = total if limit is None else max(0, min(int(limit), total))
    if cap == 0:
        return []
    if stride == 0:
        if limit is None:
            stride = block
        else:
            stride = max(block, (total * block + cap - 1) // cap)
    indices: list[int] = []
    start = 0
    while start < total and len(indices) < cap:
        take = min(block, total - start, cap - len(indices))
        indices.extend(range(start, start + take))
        start += stride
    return indices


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
        "version": 4,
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
        "limit_block": int(getattr(args, "limit_block", 1)),
        "limit_stride": int(getattr(args, "limit_stride", 0)),
        "max_batch_tokens": args.max_batch_tokens,
        "max_batch_prompts": args.max_batch_prompts,
        "max_padded_tokens": args.max_padded_tokens,
        "round_batches": int(args.round_batches),
    }


def _load_projection_state(
    state_dir: Path,
    rank: int,
    identity: dict,
    device: torch.device,
) -> tuple[RidgeAccumulator | None, int]:
    """读取单个 rank 的 Ridge 统计量与已完成批次数喵。

    输入是断点目录、rank、当前任务身份和设备。
    输出是累加器与已完成回合数；没有指针时返回 `(None, 0)`。
    预期任务身份不一致或统计文件损坏时立即失败，避免混入旧数据。
    """
    pointer = state_dir / f"rank-{rank}.json"
    if not pointer.is_file():
        return None, 0
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    if payload.get("identity") != identity:
        # 旧版本留下的断点配置不同，直接忽略并从零开始，不让作业启动就死喵。
        print(
            f"[projection] 断点配置与本次不一致，忽略旧断点：{pointer}喵",
            flush=True,
        )
        return None, 0
    completed_rounds = int(payload["completed_rounds"])
    accumulator_path = state_dir / str(payload["accumulator"])
    accumulator = load_accumulator(
        accumulator_path,
        drop_first=1,
        device=str(device),
    )
    if accumulator is None:
        raise ValueError(f"投影断点统计损坏：{accumulator_path}喵")
    return accumulator, completed_rounds


def _save_projection_state(
    state_dir: Path,
    rank: int,
    completed_rounds: int,
    accumulator: RidgeAccumulator,
    identity: dict,
) -> None:
    """原子保存单个 rank 的 Ridge 统计量和已完成回合数喵。

    输入是断点目录、rank、回合游标、累加器与任务身份。
    输出是版本化 `.npz` 和原子替换后的 `rank-<n>.json`。
    预期进程中断最多留下无人引用的临时文件，不会暴露半写统计量喵。
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    accumulator_name = f"rank-{rank}-round-{completed_rounds:04d}.npz"
    accumulator_path = state_dir / accumulator_name
    temporary_accumulator = state_dir / (
        f".rank-{rank}-round-{completed_rounds:04d}.pending.npz"
    )
    save_accumulator(temporary_accumulator, accumulator)
    os.replace(temporary_accumulator, accumulator_path)

    pointer = state_dir / f"rank-{rank}.json"
    temporary_pointer = state_dir / f".rank-{rank}.json.tmp"
    temporary_pointer.write_text(
        json.dumps(
            {
                "identity": identity,
                "completed_rounds": completed_rounds,
                "accumulator": accumulator_name,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_pointer, pointer)
    for old in state_dir.glob(f"rank-{rank}-round-*.npz"):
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
    download_state_dataset(
        handle,
        Path(state_dir),
        input_root=Path(input_root),
        label="projection",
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
    upload_state_dataset(handle, Path(state_dir), note, label="projection")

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
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "xla", "cpu"),
        default="auto",
        help="训练设备；xla 表示 TPU，auto 先探 XLA 再探 CUDA喵",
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
        "--round-batches",
        type=int,
        default=400,
        help="每回合全局批数，回合结束后按实测速度重新分活喵",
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
        "--limit-from",
        choices=("head", "tail"),
        default="head",
        help="--limit-prompts 从语料头部还是尾部取值；尾部是最短样本喵",
    )
    parser.add_argument(
        "--limit-block",
        type=int,
        default=1,
        help="等距块采样的每块连续行数，1 表示沿用 head/tail 连续切片喵",
    )
    parser.add_argument(
        "--limit-stride",
        type=int,
        default=0,
        help="等距块采样的块起点行距，0 表示按 --limit-prompts 自动铺满全语料喵",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/projection.safetensors")
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.ridge_lambda < 0:
        parser.error("--ridge-lambda 必须非负喵")
    if args.round_batches <= 0:
        parser.error("--round-batches 必须为正喵")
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
    if args.limit_block <= 0:
        parser.error("--limit-block 必须为正喵")
    if args.limit_stride < 0:
        parser.error("--limit-stride 必须非负喵")
    if args.limit_stride > 0 and args.limit_stride < args.limit_block:
        parser.error("--limit-stride 不能小于 --limit-block喵")
    if args.max_padded_tokens == 0:
        args.max_padded_tokens = 2 * args.max_batch_tokens
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """运行双卡流式闭式拟合并导出适配器喵。"""
    args = _parse_args(argv)
    forced_nproc = int(os.environ.get("PROJECTION_NPROC", "0") or 0)
    nproc = 0
    if not args.worker and "RANK" not in os.environ:
        # 显式指定优先（TPU 冒烟常用单进程），否则按可见加速器自动决定喵
        if forced_nproc > 0:
            nproc = forced_nproc
        else:
            xla_count = accelerator.device_count(args.device)
            if xla_count > 1:
                nproc = xla_count
            elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
                nproc = torch.cuda.device_count()
    if nproc > 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(nproc),
            str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else list(argv)),
            "--worker",
        ]
        return subprocess.run(command).returncode

    rank, world_size, _, device = _distributed_context(args.device)
    # TPU 没有 fp64：累加降为 fp32，求解前再整体升到主机 fp64喵
    accum_dtype = torch.float32 if accelerator.is_xla(device) else torch.float64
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
    all_rows = _load_rows(prompts_path)
    rows = all_rows
    prompt_offset = 0
    sample_indices: list[int] | None = None
    if args.limit_prompts is not None:
        if args.limit_block > 1:
            sample_indices = sample_block_indices(
                len(all_rows),
                limit=int(args.limit_prompts),
                block=int(args.limit_block),
                stride=int(args.limit_stride),
            )
            rows = [all_rows[index] for index in sample_indices]
        elif args.limit_from == "tail":
            prompt_offset = max(0, len(rows) - int(args.limit_prompts))
            rows = rows[prompt_offset:]
        else:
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
        lengths = (
            cache.lengths[sample_indices]
            if sample_indices is not None
            else cache.lengths[prompt_offset : prompt_offset + len(rows)]
        )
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
        global_batches = plan_prompt_batches(
            lengths,
            prompt_indices=None,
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
        round_size = max(1, int(args.round_batches))
        total_rounds = (len(global_batches) + round_size - 1) // round_size
        if args.checkpoint_every > 0:
            accumulator, completed_rounds = _load_projection_state(
                state_dir,
                rank,
                state_identity,
                device,
            )
        else:
            accumulator, completed_rounds = None, 0
        completed_rounds = _agree_completed_rounds(
            completed_rounds, total_rounds, world_size
        )
        if completed_rounds:
            print(
                f"[projection] rank{rank}/{world_size} 从回合断点恢复，"
                f"已完成 {completed_rounds}/{total_rounds} 回合喵",
                flush=True,
            )

        student = probe_student
        if student is None and completed_rounds < total_rounds:
            student = (
                QwenStudent(model_path, device, dtype)
                if _is_qwen35(model_path)
                else AutoStudent(model_path, device, dtype)
            )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        attention_heads_count = attention_heads(student) if student is not None else 32
        # 数组取元素可能得到 0-d 对象，先展平再逐个转 int；不依赖 numpy 导入喵
        flat_lengths = (
            lengths.reshape(-1) if hasattr(lengths, "reshape") else lengths
        )
        length_lookup = [int(value) for value in flat_lengths]

        def _report_split(size: int, width: int, elements: int) -> None:
            """打印拆批证据：真实宽度、元素数、预算喵。"""
            print(
                f"[projection] rank{rank}/{world_size} 拆批："
                f"{size} 条 × {width} token × {attention_heads_count} 头"
                f" = {elements:,} 元素超预算 {MAX_ATTENTION_ELEMENTS:,}，对半拆喵",
                flush=True,
            )
        forced_cache: dict[int, list[int]] = {}
        weights = [1.0] * world_size
        started = time.perf_counter()
        processed_tokens = 0
        last_state_upload = -1
        print(
            f"[projection] rank{rank}/{world_size} 开跑："
            f"{len(global_batches):,} 批切成 {total_rounds} 回合，"
            f"每回合 {round_size} 批，device={device}喵",
            flush=True,
        )
        for round_index in range(completed_rounds, total_rounds):
            chunk = global_batches[
                round_index * round_size : (round_index + 1) * round_size
            ]
            # 按批内 token 总量分配，避免长句批全压一个 rank 导致 all_gather 超时喵
            mine = balance_batches(chunk, length_lookup, world_size)[rank]
            round_tokens = 0
            round_started = time.perf_counter()
            if mine:
                teacher_reader = _iter_teacher_reads(
                    cache, mine, drop_first=False, offset=prompt_offset,
                    index_map=sample_indices,
                )
                prepared = _iter_bounded_batches(
                    _iter_prepared_batches(
                        mine,
                        wrapped_texts,
                        donor_tokenizer,
                        target_tokenizer,
                        alignment_mode,
                        forced_cache,
                        donor_pad_id,
                        lengths,
                    ),
                    donor_pad_id,
                    attention_heads_count,
                    MAX_ATTENTION_ELEMENTS,
                    log=_report_split,
                )
                try:
                    teacher_block = None
                    current_block = -1
                    for item in prepared:
                        (
                            batch,
                            alignments,
                            expected,
                            input_ids_cpu,
                            attention_mask_cpu,
                            donor_lengths,
                            teacher_block_index,
                            teacher_low,
                            teacher_high,
                        ) = item
                        if teacher_block_index != current_block:
                            teacher_block = next(teacher_reader)
                            current_block = teacher_block_index
                        input_ids = input_ids_cpu.to(device)
                        attention_mask = attention_mask_cpu.to(device)
                        with torch.inference_mode():
                            hidden = student.hidden(input_ids, attention_mask, taps)
                            aligned = _align_batch(hidden, alignments, donor_lengths)
                        y = teacher_block[teacher_low:teacher_high]
                        teacher = torch.from_numpy(y).to(
                            device=device, dtype=torch.float32
                        )
                        del y
                        if accumulator is None:
                            accumulator = RidgeAccumulator(
                                int(aligned.shape[1]),
                                int(teacher.shape[1]),
                                drop_first=1,
                                device=device,
                                accum_dtype=accum_dtype,
                            )
                        before = accumulator.n
                        accumulator.add_tensor(aligned, teacher, lengths=expected)
                        round_tokens += accumulator.n - before
                finally:
                    teacher_reader.close()
                    prepared.close()
            round_seconds = time.perf_counter() - round_started
            processed_tokens += round_tokens
            weights = _gather_speeds(
                round_tokens, round_seconds, world_size, weights
            )
            extras = ""
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device) / (1024**3)
                extras = f" peak={peak:.2f}GiB"
            rate = round_tokens / round_seconds if round_seconds > 0 else 0.0
            print(
                f"[projection] rank{rank}/{world_size} 回合 "
                f"{round_index + 1}/{total_rounds}：本回合 "
                f"{len(mine)} 批 / {round_tokens:,} token / "
                f"{round_seconds:.1f} s = {rate:,.0f} tok/s，"
                f"累计 {processed_tokens:,} token，各 rank 速度 "
                f"{[round(value) for value in weights]}{extras}喵",
                flush=True,
            )
            should_upload = bool(
                args.state_dataset
                and args.state_upload_every > 0
                and (round_index + 1) % args.state_upload_every == 0
            )
            if args.checkpoint_every > 0 and accumulator is not None:
                _save_projection_state(
                    state_dir,
                    rank,
                    round_index + 1,
                    accumulator,
                    state_identity,
                )
            if should_upload and world_size > 1:
                # 两个 rank 都写完本回合文件再上传，避免推上去缺一个 rank喵。
                torch.distributed.barrier()
            if should_upload and rank == 0:
                _upload_state_dataset(
                    args.state_dataset,
                    state_dir,
                    f"round {round_index + 1}",
                )
                last_state_upload = round_index + 1
        if processed_tokens:
            elapsed = time.perf_counter() - started
            print(
                f"[projection] rank{rank}/{world_size} 本 rank 结束："
                f"{processed_tokens:,} token / "
                f"{elapsed:.1f} s = {processed_tokens / elapsed:,.0f} tok/s喵",
                flush=True,
            )
        if args.state_dataset and world_size > 1:
            # 收尾前也等两个 rank 落盘，保证最后一次上传是完整的喵。
            torch.distributed.barrier()
        if (
            args.state_dataset
            and rank == 0
            and processed_tokens
            and last_state_upload != total_rounds
        ):
            _upload_state_dataset(
                args.state_dataset,
                state_dir,
                f"final {total_rounds}",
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
