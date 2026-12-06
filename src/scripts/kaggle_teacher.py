"""在 Kaggle TPU 或双 T4 上提取 Qwen3.5-9B 教师特征，并支持一键推送。

输入: Kaggle 自动挂载的 prompts.jsonl、官方 BF16 Qwen/Qwen3.5-9B 和后端选择。
输出: 若干独立 Kaggle 数据集，每片含 teacher.raw、sink_sum.npy 和忠实的 meta.json，
      全部分片完成后另有一个 done 数据集。
预期: 本地启动只查询 Kaggle 元数据；TPU/GPU 运行时逐片处理并上传，每个分片可独立恢复，
      所有教师计算和落盘都使用 BF16，检测到完整 done 数据集时立即退出喵。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Sequence

import numpy as np

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
HIDDEN_SIZE = 4096
VOCAB_SIZE = 248320
MAX_TEXT_TOKENS = 4096
CACHE_FORMAT = "potatoforge_moss_teacher_cache_v2"
KERNEL_SLUG_PREFIX = "moss-teacher"
VLLM_TPU_VERSION = "0.28.0"
VLLM_GPU_VERSION = "0.34.0"
GPU_TORCH_VERSION = "2.14.0"
GPU_TORCHVISION_VERSION = "0.29.0"
TRANSFORMERS_VERSION = "5.21.0"
CAUSAL_CONV1D_VERSION = "1.7.0"
KAGGLEHUB_VERSION = "1.0.3"
DEFAULT_SHARD_GIB = 15
KAGGLE_GPU_SESSION_HOURS = 12.0
KAGGLE_TPU_SESSION_HOURS = 9.0
DEFAULT_SESSION_HOURS = KAGGLE_GPU_SESSION_HOURS
DEFAULT_GPU_BATCH_TOKENS = 8192
GPU_ACCELERATOR = "NvidiaTeslaT4"
GPU_RUNTIME_CACHE_PREFIX = "moss-teacher-gpu-runtime-bf16"
GPU_MODEL_SLUG = "qwen3-5-9b-bf16"
GPU_MODEL_FRAMEWORK = "Transformers"
GPU_MODEL_INSTANCE = "default"
LEGACY_RUNTIME_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._/-]+")
GPU_MODEL_CACHE_FORMAT = "potatoforge_teacher_model_cache_v1"
GPU_RUNTIME_CACHE_FORMAT = "potatoforge_teacher_runtime_cache_v1"
GPU_TP_SIZE = 2
GPU_RUNTIME_PTXAS = "triton/backends/nvidia/bin/ptxas"
# 与 kaggle_teacher_cache.py 的构建格式保持一致；两脚本都被单独 staged喵。
GPU_RUNTIME_BUNDLE_NAME = "runtime.bin"
GPU_RUNTIME_BUNDLE_MAGIC = b"MOSS-RUNTIME-TAR-1\n"

# 启动器只替换这一行，源文件始终保持零账号、零路径硬编码喵。
RUNTIME_CONFIG_JSON = "{}"
EMBEDDED_OVERLAP = ""


@dataclass(frozen=True)
class RunSpec:
    """描述一次教师缓存运行。

    输入: 语料数据集、语料版本和单片大小。
    输出: 语料引用、分片规模与数据集 slug。
    预期: 账号来自调用者，同一个语料版本总是得到同一组产物名喵。
    """

    corpus: str
    corpus_version: int
    shard_bytes: int = DEFAULT_SHARD_GIB * 1024**3
    session_seconds: int = int(DEFAULT_SESSION_HOURS * 3600)
    backend: str = "tpu"
    gpu_batch_tokens: int = DEFAULT_GPU_BATCH_TOKENS
    runtime_cache: str | None = None
    model_cache: str | None = None
    runtime_kernel: str | None = None
    shard_stride: int = 1
    shard_offset: int = 0

    def __post_init__(self) -> None:
        """拒绝未知后端与无效 GPU 批次配置喵。"""
        if self.backend not in {"tpu", "gpu"}:
            raise ValueError(f"未知教师后端 {self.backend}喵")
        if self.gpu_batch_tokens <= 0:
            raise ValueError("GPU batch_tokens 必须大于 0喵")
        if self.shard_stride <= 0:
            raise ValueError("分片跨度必须大于 0喵")
        if not 0 <= self.shard_offset < self.shard_stride:
            raise ValueError("分片偏移必须落在跨度内喵")

    def owns_shard(self, index: int) -> bool:
        """判断某个全局分片是否由本会话负责喵。"""
        return index % self.shard_stride == self.shard_offset

    @property
    def corpus_ref(self) -> str:
        """返回固定版本的数据集引用，防止同名新版本悄悄换语料喵。"""
        return f"{self.corpus}/{self.corpus_version}"

    @property
    def slug(self) -> str:
        """返回教师产物 slug，版本包含在名字里，避免跨语料误用喵。"""
        backend = "-gpu" if self.backend == "gpu" else ""
        return f"{KERNEL_SLUG_PREFIX}{backend}-v{self.corpus_version}"

    @property
    def parallel_size(self) -> int:
        """返回后端设计并行数；TPU 固定 TP8，GPU 固定使用双 T4喵。"""
        return 2 if self.backend == "gpu" else 8

    @property
    def batch_tokens(self) -> int:
        """返回一次教师前向的全局 token 预算喵。"""
        return self.gpu_batch_tokens if self.backend == "gpu" else 32768


@dataclass(frozen=True)
class Row:
    """一行待编码提示词。

    输入: 稳定 ID、原始文本、语料构建时记录的 token 数。
    输出: 不可变行对象。
    预期: 读取和复核都不改变行序喵。
    """

    prompt_id: str
    text: str
    n_tokens: int


@dataclass(frozen=True)
class Shard:
    """按原行序覆盖的半开区间 [start, stop)。

    输入: 一基分片号、起止行号和 token 总数。
    输出: 不可变分片描述。
    预期: 分片边界只落在整条提示词之间喵。
    """

    index: int
    start: int
    stop: int
    tokens: int


@dataclass(frozen=True)
class Features:
    """一次教师前向覆盖的若干整行特征。

    输入: `[sum(lengths), 4096]` 隐状态与 `[4096]` 每行 token 0 向量。
    输出: 不可变特征容器。
    预期: hidden 稍后舍入成 BF16 落盘，sink 在求和前保持 FP32/FP64 精度喵。
    """

    hidden: np.ndarray
    sink: np.ndarray


def bfloat16_bits(values: np.ndarray) -> np.ndarray:
    """把数值按 round-to-nearest-even 转成 little-endian BF16 位模式喵。

    输入:
        values: 任意实数 ndarray，通常是教师 hidden 或测试 oracle喵。
    输出:
        C 连续 `<u2` ndarray，每个 uint16 保存一个 BF16 位模式喵。
    预期:
        不使用 NumPy float16 中转，NaN/Inf 应在调用方先行拒绝喵。
    """
    array = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(array).all():
        raise ValueError("BF16 落盘输入含 NaN 或 Inf喵")
    bits = array.view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray((bits + rounding_bias) >> np.uint32(16), dtype="<u2")


def bfloat16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    """把 little-endian BF16 位模式无损展开成 FP32 数值喵。

    输入:
        bits: `<u2` ndarray，值来自 ``teacher.raw``喵。
    输出:
        C 连续 `<f4` ndarray，数值与 BF16 原始值完全一致喵。
    预期:
        输入仍保持原始拍平顺序，调用方负责 reshape 成 token 行喵。
    """
    array = np.ascontiguousarray(bits)
    if array.dtype != np.dtype("<u2"):
        raise ValueError(f"BF16 位数组 dtype 必须是 <u2，得到 {array.dtype}喵")
    return np.ascontiguousarray(
        (array.astype(np.uint32) << np.uint32(16)).view("<f4")
    )


def validate_prompt_identity(
    expected: Sequence[Sequence[int]], outputs: Sequence[object]
) -> None:
    """逐项核对 vLLM 输出携带的 prompt token IDs。

    输入: 本次按行序发送的 token 序列和同长度输出对象。
    输出: 无返回值；全部一致才通过。
    预期: 输出数量、token ID 或位置任一变化都报顺序错误喵。
    """
    if len(outputs) != len(expected):
        raise ValueError(
            f"教师输出 {len(outputs)} 条，输入 {len(expected)} 条，无法确认顺序喵"
        )
    for position, (token_ids, output) in enumerate(zip(expected, outputs), 1):
        actual = getattr(output, "prompt_token_ids", None)
        if actual is None:
            raise ValueError(f"第 {position} 条输出没有 prompt_token_ids，无法确认顺序喵")
        if list(actual) != list(token_ids):
            raise ValueError(
                f"第 {position} 条输出的 prompt_token_ids 与输入顺序不一致喵"
            )


def validate_batch_parity(
    batched: Sequence[np.ndarray],
    reference: Sequence[np.ndarray],
    threshold: float,
) -> dict[str, float]:
    """比较批量与逐条前向的逐 token 余弦，防止静默错位。

    输入: 同行序的批量特征、单条参考特征与最低平均余弦。
    输出: `mean_cosine`、`min_cosine` 和 token 数。
    预期: 形状不同、零向量或平均余弦低于阈值时立即报错喵。
    """
    if len(batched) != len(reference):
        raise ValueError("批量与单条参考的行数不一致，无法验证顺序喵")
    cosine_values: list[np.ndarray] = []
    for position, (batch, single) in enumerate(zip(batched, reference), 1):
        batch_array = np.asarray(batch, dtype=np.float64)
        single_array = np.asarray(single, dtype=np.float64)
        if batch_array.shape != single_array.shape:
            raise ValueError(f"第 {position} 条批量与单条形状不同，无法验证顺序喵")
        numerator = np.sum(batch_array * single_array, axis=-1)
        denominator = np.linalg.norm(batch_array, axis=-1) * np.linalg.norm(
            single_array, axis=-1
        )
        if np.any(denominator == 0):
            raise ValueError(f"第 {position} 条含零范数特征，无法验证顺序喵")
        cosine_values.append(np.clip(numerator / denominator, -1.0, 1.0))
    combined = np.concatenate(cosine_values)
    metrics = {
        "mean_cosine": float(combined.mean()),
        "min_cosine": float(combined.min()),
        "tokens": float(combined.size),
    }
    if metrics["mean_cosine"] < threshold:
        raise ValueError(
            f"批量与单条前向平均余弦 {metrics['mean_cosine']:.6f} "
            f"低于 {threshold:.6f}，拒绝写盘喵"
        )
    return metrics


@dataclass(frozen=True)
class Job:
    """启动时已经持久化并可安全挂载的教师分片。

    输入: 本次运行规格、当前账号、已完成分片数据集引用。
    输出: 不可变续跑任务。
    预期: 已完成分片先校验再跳过，损坏分片直接报错喵。
    """

    spec: RunSpec
    account: str
    completed_parts: tuple[str, ...] = ()


def read_corpus(path: Path, limit: int | None) -> tuple[list[Row], str]:
    """读取 prompts.jsonl 并计算包含顺序、ID、文字和长度的指纹。

    输入: JSONL 路径和最多行数喵。
    输出: 保持文件顺序的行列表与 SHA-256 指纹。
    预期: 不排序、不根据 n_tokens 重排；同 ID 改文字也会换指纹喵。
    """
    rows: list[Row] = []
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            raw = line.encode("utf-8")
            digest.update(raw)
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            row = Row(
                prompt_id=str(value["id"]),
                text=str(value["text"]),
                n_tokens=int(value["n_tokens"]),
            )
            if not row.text.strip():
                raise ValueError(f"第 {line_number} 行文字为空喵")
            if not 0 < row.n_tokens <= MAX_TEXT_TOKENS:
                raise ValueError(
                    f"第 {line_number} 行 {row.prompt_id} 的 n_tokens={row.n_tokens} 越界喵"
                )
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"{path} 没有可用提示词喵")
    return rows, digest.hexdigest()


def plan_shards(rows: Sequence[Row], max_tokens: int) -> list[Shard]:
    """按 token 预算把连续整行分组，不拆分单条提示词。

    输入: 保持源顺序的行和每片最多 token 数。
    输出: 覆盖全部行且首尾相接的分片。
    预期: 单行超过预算时立即报人话错误，避免产生不可完成的任务喵。
    """
    if max_tokens <= 0:
        raise ValueError("分片 token 预算必须大于 0 喵")
    shards: list[Shard] = []
    start = 0
    tokens = 0
    for index, row in enumerate(rows):
        if row.n_tokens > max_tokens:
            raise ValueError(
                f"提示词 {row.prompt_id} 有 {row.n_tokens} token，超过分片预算 {max_tokens} 喵"
            )
        if tokens and tokens + row.n_tokens > max_tokens:
            shards.append(Shard(len(shards) + 1, start, index, tokens))
            start = index
            tokens = 0
        tokens += row.n_tokens
    if tokens:
        shards.append(Shard(len(shards) + 1, start, len(rows), tokens))
    return shards


def _validate_token_lengths(
    rows: Sequence[Row], encoded: Sequence[Sequence[int]]
) -> None:
    """复核重分词结果，任何长度或行数变化都在前向前失败喵。"""
    if len(encoded) != len(rows):
        raise ValueError(f"重分词得到 {len(encoded)} 行，预期 {len(rows)} 行喵")
    for row, token_ids in zip(rows, encoded):
        if len(token_ids) != row.n_tokens:
            raise ValueError(
                f"{row.prompt_id} 重分词为 {len(token_ids)} token，"
                f"语料记录为 {row.n_tokens} token，不能继续前向喵"
            )


def _iter_token_chunks(
    rows: Sequence[Row], encoded: Sequence[Sequence[int]], budget: int
) -> list[tuple[list[Row], list[list[int]]]]:
    """把连续行粗分到约等于给定 token 预算的前向块中喵。"""
    chunks: list[tuple[list[Row], list[list[int]]]] = []
    chunk_rows: list[Row] = []
    chunk_ids: list[list[int]] = []
    used = 0
    for row, token_ids in zip(rows, encoded):
        if chunk_rows and used + len(token_ids) > budget:
            chunks.append((chunk_rows, chunk_ids))
            chunk_rows, chunk_ids, used = [], [], 0
        chunk_rows.append(row)
        chunk_ids.append(list(token_ids))
        used += len(token_ids)
    if chunk_rows:
        chunks.append((chunk_rows, chunk_ids))
    return chunks


def _meta_matches(
    meta: dict,
    expected_rows: Sequence[Row],
    spec: RunSpec,
    fingerprint: str,
    shard: Shard,
) -> bool:
    """比较分片元数据与当前语料切片，任何字段不同都返回 False喵。"""
    frontend, frontend_version = _frontend_identity(spec)
    expected_ids = [row.prompt_id for row in expected_rows]
    expected_lengths = [row.n_tokens for row in expected_rows]
    checks = (
        meta.get("format") == CACHE_FORMAT,
        meta.get("corpus") == spec.corpus,
        int(meta.get("corpus_version", -1)) == spec.corpus_version,
        meta.get("corpus_fingerprint") == fingerprint,
        int(meta.get("shard_index", -1)) == shard.index,
        int(meta.get("row_start", -1)) == shard.start,
        int(meta.get("row_stop", -1)) == shard.stop,
        meta.get("prompt_ids") == expected_ids,
        meta.get("lengths") == expected_lengths,
        int(meta.get("n_tokens", -1)) == shard.tokens,
        int(meta.get("hidden_size", -1)) == HIDDEN_SIZE,
        meta.get("dtype") == "bfloat16",
        meta.get("dtype_storage") == "uint16_little_endian_bfloat16",
        meta.get("backend") == spec.backend,
        meta.get("frontend") == frontend,
        meta.get("frontend_version") == frontend_version,
        meta.get("raw_includes_sink") is True,
        meta.get("sink_excluded_from_fit") is True,
        meta.get("feature_order") == "corpus_row_order_then_token_order",
        meta.get("model") == MODEL_ID,
        meta.get("model_revision") == MODEL_REVISION,
        meta.get("tokenizer_sha256") == TOKENIZER_SHA256,
    )
    return all(checks)


def _frontend_identity(spec: RunSpec) -> tuple[str, str]:
    """返回缓存所属前后端与版本，供分片恢复前严格比对喵。"""
    if spec.backend == "gpu":
        return "transformers-accelerate", TRANSFORMERS_VERSION
    return "tpu-inference", VLLM_TPU_VERSION


def validate_causal_conv1d_runtime() -> dict[str, str]:
    """校验 Qwen3.5 GDN 使用的 causal_conv1d 及 CUDA 扩展喵。

    输入: 无，读取当前 runtime 已安装的 Python 分发和模块喵。
    输出: 包含版本、扩展路径和函数名的指纹喵。
    预期: 版本为 1.7.0，Python 接口和 `causal_conv1d_cuda` 均可导入喵。
    """
    import importlib
    import importlib.metadata

    distribution_version = importlib.metadata.version("causal_conv1d")
    if distribution_version.split("+", 1)[0] != CAUSAL_CONV1D_VERSION:
        raise RuntimeError(
            f"causal_conv1d={distribution_version}，"
            f"预期 {CAUSAL_CONV1D_VERSION}喵"
        )
    package = importlib.import_module("causal_conv1d")
    extension = importlib.import_module("causal_conv1d_cuda")
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        if not callable(getattr(package, name, None)):
            raise RuntimeError(f"causal_conv1d 缺少可调用接口 {name}喵")
    extension_path = getattr(extension, "__file__", "")
    if not extension_path:
        raise RuntimeError("causal_conv1d_cuda 没有扩展文件路径喵")
    return {
        "version": distribution_version,
        "extension": extension_path,
        "function": "causal_conv1d_fn",
        "update": "causal_conv1d_update",
    }


def _causal_conv1d_reference(
    x,
    weight,
    bias,
    activation: str | None = None,
):
    """用 PyTorch 原生卷积实现因果深度卷积参考输出喵。

    输入:
        x: ``[batch, dim, seqlen]`` 张量喵。
        weight: ``[dim, width]`` 深度卷积核喵。
        bias: ``[dim]`` 或 None喵。
        activation: 目前只支持 ``"silu"`` 与 None喵。
    输出: 与 ``x`` 同形状、同 dtype 的张量喵。
    预期:
        左补 ``width-1`` 后单侧卷积再截断，数学定义与 causal_conv1d 内核一致；
        不依赖上游包是否导出 ``causal_conv1d_ref``喵。
    """
    import torch.nn.functional as functional

    if x.ndim != 3:
        raise ValueError(f"参考实现只接受三维输入，实际 {tuple(x.shape)}喵")
    width = int(weight.shape[1])
    padded = functional.pad(x, (width - 1, 0))
    output = functional.conv1d(
        padded,
        weight.unsqueeze(1),
        bias,
        groups=int(x.shape[1]),
    )
    output = output[..., : int(x.shape[2])]
    if activation is None:
        return output
    if activation != "silu":
        raise ValueError(f"不支持的 causal_conv1d 激活：{activation}喵")
    return functional.silu(output)


def validate_causal_conv1d_bf16_execution(
    device: object = "cuda",
) -> dict[str, float]:
    """在目标设备上执行 BF16 causal conv 并与原生卷积参考对拍喵。

    输入:
        device: Torch 设备字符串或对象，生产环境为 ``cuda``喵。
    输出:
        最大绝对误差、平均绝对误差和展平余弦喵。
    预期:
        输入、权重、偏置和输出必须为 BF16，全部有限且满足官方 BF16 容差喵。
    """
    import torch
    import torch.nn.functional as functional
    from causal_conv1d import causal_conv1d_fn

    target = torch.device(device)
    torch.manual_seed(20261203)
    x = torch.randn(
        2,
        64,
        128,
        device=target,
        dtype=torch.bfloat16,
    )
    weight = torch.randn(
        64,
        4,
        device=target,
        dtype=torch.bfloat16,
    )
    bias = torch.randn(64, device=target, dtype=torch.bfloat16)
    output = causal_conv1d_fn(
        x,
        weight,
        bias,
        activation="silu",
    )
    reference = _causal_conv1d_reference(
        x,
        weight,
        bias,
        activation="silu",
    )
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    if output.shape != x.shape or reference.shape != x.shape:
        raise RuntimeError(
            f"causal_conv1d 输出形状={tuple(output.shape)}，"
            f"参考={tuple(reference.shape)}，预期={tuple(x.shape)}喵"
        )
    if output.dtype != torch.bfloat16 or reference.dtype != torch.bfloat16:
        raise RuntimeError(
            f"causal_conv1d dtype={output.dtype}，"
            f"参考 dtype={reference.dtype}，预期 bfloat16喵"
        )
    if not torch.isfinite(output).all() or not torch.isfinite(reference).all():
        raise RuntimeError("causal_conv1d BF16 对拍输出含 NaN 或 Inf喵")
    difference = (output.float() - reference.float()).abs()
    max_absolute = float(difference.max().item())
    mean_absolute = float(difference.mean().item())
    cosine = float(
        functional.cosine_similarity(
            output.float().flatten(),
            reference.float().flatten(),
            dim=0,
        ).item()
    )
    if not torch.allclose(
        output,
        reference,
        rtol=1e-2,
        atol=5e-2,
        equal_nan=False,
    ):
        raise RuntimeError(
            f"causal_conv1d BF16 对拍失败：max_abs={max_absolute:.6g}，"
            f"mean_abs={mean_absolute:.6g}，cos={cosine:.6f}喵"
        )
    return {
        "max_absolute": max_absolute,
        "mean_absolute": mean_absolute,
        "cosine": cosine,
    }


def validate_shard(
    directory: Path,
    all_rows: Sequence[Row],
    shard: Shard,
    spec: RunSpec,
    fingerprint: str,
) -> np.ndarray:
    """校验已完成分片并返回其 FP64 sink 累加。

    输入: 分片目录、全量行、目标分片、运行规格和语料指纹。
    输出: `[4096]` FP64 sink 向量。
    预期: 元数据、行切片、raw 字节和 sink 形状全部一致才接受喵。
    """
    meta_path = directory / "meta.json"
    raw_path = directory / "teacher.raw"
    sink_path = directory / "sink_sum.npy"
    missing = [p.name for p in (meta_path, raw_path, sink_path) if not p.is_file()]
    if missing:
        raise ValueError(f"{directory} 缺少 {', '.join(missing)}，分片元数据不完整喵")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{directory} 的分片元数据无法读取喵") from error
    expected_rows = list(all_rows[shard.start : shard.stop])
    if not _meta_matches(meta, expected_rows, spec, fingerprint, shard):
        raise ValueError(f"{directory} 的分片元数据与当前语料不一致，拒绝复用喵")
    expected_bytes = shard.tokens * HIDDEN_SIZE * 2
    actual_bytes = raw_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{directory} 的 teacher.raw 有 {actual_bytes} 字节，"
            f"预期 {expected_bytes} 字节喵"
        )
    sink = np.load(sink_path, allow_pickle=False)
    if sink.shape != (HIDDEN_SIZE,) or sink.dtype != np.float64:
        raise ValueError(f"{directory} 的 sink_sum.npy 形状或 dtype 不对喵")
    if not np.isfinite(sink).all():
        raise ValueError(f"{directory} 的 sink 含非有限值喵")
    return sink


def write_shard(
    directory: Path,
    all_rows: Sequence[Row],
    shard: Shard,
    spec: RunSpec,
    fingerprint: str,
    tokenize: Callable[[list[str]], list[list[int]]],
    encode: Callable[[list[list[int]]], list[Features]],
    batch_tokens: int,
    tensor_parallel_size: int,
) -> None:
    """流式写出一个完整教师分片，再原子替换目标目录。

    输入: 输出目录、全量行、分片、分词器和 TPU/GPU 前向回调。
    输出: teacher.raw、sink_sum.npy、meta.json。
    预期: 重分词先全量核对；前向按 batch_tokens 切块，未完成目录不带有效元数据喵。
    """
    if batch_tokens <= 0:
        raise ValueError("前向 batch_tokens 必须大于 0 喵")
    rows = list(all_rows[shard.start : shard.stop])
    encoded = tokenize([row.text for row in rows])
    _validate_token_lengths(rows, encoded)
    chunks = _iter_token_chunks(rows, encoded, batch_tokens)
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(directory.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    raw_path = staging / "teacher.raw"
    sink_sum = np.zeros(HIDDEN_SIZE, dtype=np.float64)
    written = 0
    started = time.time()
    # GPU 后端一次前向喂多个块，流水线才有多批可错开；TPU 仍逐块喂喵。
    # 输入: spec.backend 与 PIPELINE_WINDOW喵。
    # 输出: 每个窗口一次 encode，返回行数等于窗口内全部行数喵。
    # 预期: 窗口内各块的隐状态按原顺序切回来，写盘顺序与逐块调用完全一致喵。
    chunk_window = PIPELINE_WINDOW if spec.backend == "gpu" else 1
    try:
        with raw_path.open("wb") as raw:
            for window_start in range(0, len(chunks), chunk_window):
                window = chunks[window_start : window_start + chunk_window]
                window_rows = [row for chunk_rows, _ in window for row in chunk_rows]
                window_ids = [ids for _, chunk_ids in window for ids in chunk_ids]
                features = encode(window_ids)
                if len(features) != len(window_rows):
                    raise RuntimeError(
                        f"教师返回 {len(features)} 行，输入 {len(window_rows)} 行喵"
                    )
                cursor = 0
                for chunk_rows, _ in window:
                    chunk_features = features[cursor : cursor + len(chunk_rows)]
                    cursor += len(chunk_rows)
                    expected_tokens = sum(row.n_tokens for row in chunk_rows)
                    hidden_parts: list[np.ndarray] = []
                    for feature, row in zip(chunk_features, chunk_rows):
                        hidden = np.asarray(feature.hidden)
                        sink = np.asarray(feature.sink)
                        if hidden.shape != (row.n_tokens, HIDDEN_SIZE):
                            raise RuntimeError(
                                f"{row.prompt_id} 特征形状 {hidden.shape}，"
                                f"预期 {(row.n_tokens, HIDDEN_SIZE)}喵"
                            )
                        if sink.shape != (HIDDEN_SIZE,):
                            raise RuntimeError(
                                f"{row.prompt_id} sink 形状 {sink.shape}，预期 {(HIDDEN_SIZE,)}喵"
                            )
                        if hidden.dtype == np.uint16:
                            bits = hidden
                            invalid = bool(
                                np.any(
                                    (bits & np.uint16(0x7F80)) == np.uint16(0x7F80)
                                )
                            )
                        else:
                            if not np.isfinite(hidden).all():
                                raise RuntimeError(f"{row.prompt_id} 特征含 NaN 或 Inf喵")
                            bits = bfloat16_bits(hidden)
                            invalid = False
                        if invalid or not np.isfinite(sink).all():
                            raise RuntimeError(f"{row.prompt_id} 特征含 NaN 或 Inf喵")
                        hidden_parts.append(bits)
                        sink_sum += np.asarray(sink, dtype=np.float64)
                    block = np.concatenate(hidden_parts, axis=0)
                    if block.shape[0] != expected_tokens:
                        raise RuntimeError(
                            f"前向块有 {block.shape[0]} token，预期 {expected_tokens}喵"
                        )
                    block.tofile(raw)
                    written += block.shape[0]
        if written != shard.tokens:
            raise RuntimeError(f"分片写到 {written} token，预期 {shard.tokens}喵")
        np.save(staging / "sink_sum.npy", sink_sum, allow_pickle=False)
        frontend, frontend_version = _frontend_identity(spec)
        meta = {
            "format": CACHE_FORMAT,
            "corpus": spec.corpus,
            "corpus_version": spec.corpus_version,
            "corpus_fingerprint": fingerprint,
            "shard_index": shard.index,
            "row_start": shard.start,
            "row_stop": shard.stop,
            "n_prompts": len(rows),
            "n_tokens": shard.tokens,
            "lengths": [row.n_tokens for row in rows],
            "prompt_ids": [row.prompt_id for row in rows],
            "hidden_size": HIDDEN_SIZE,
            "dtype": "bfloat16",
            "dtype_storage": "uint16_little_endian_bfloat16",
            "backend": spec.backend,
            "raw_includes_sink": True,
            "sink_excluded_from_fit": True,
            "feature_order": "corpus_row_order_then_token_order",
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "max_text_tokens": MAX_TEXT_TOKENS,
            "tensor_parallel_size": tensor_parallel_size,
            "frontend": frontend,
            "frontend_version": frontend_version,
            "seconds": round(time.time() - started, 3),
        }
        (staging / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if directory.exists():
            shutil.rmtree(directory)
        staging.replace(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def mounted_dataset(input_root: Path, handle: str) -> Path:
    """定位 Kaggle 自动挂载的数据集目录。

    输入: `/kaggle/input` 根目录和 `owner/slug[/version]` 引用。
    输出: 直接目录或新版 owner/slug 布局中的目录。
    预期: 不下载数据，找不到时给出包含完整引用的错误喵。
    """
    parts = handle.split("/")
    if len(parts) < 2:
        raise ValueError(f"数据集引用 {handle} 缺少 owner/slug 喵")
    owner, slug = parts[:2]
    candidates = (input_root / slug, input_root / "datasets" / owner / slug)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    matches = [path for path in input_root.rglob(slug) if path.is_dir()]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Kaggle 没有挂载数据集 {handle}喵")


def mounted_teacher_model(input_root: Path) -> Path:
    """从挂载的私有 Model 中定位固定 revision 的模型目录喵。"""
    matches: list[Path] = []
    for manifest_path in Path(input_root).rglob("manifest.json"):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            payload.get("format") == GPU_MODEL_CACHE_FORMAT
            and payload.get("model") == MODEL_ID
            and payload.get("revision") == MODEL_REVISION
        ):
            matches.append(manifest_path.parent)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"预期挂载一个教师 Model，实际找到 {len(matches)} 个喵"
        )
    return matches[0]


def mounted_runtime_archive(
    input_root: Path,
    min_bytes: int = 1024**3,
) -> Path:
    """从 Kernel 输出中定位最大的完整 runtime.zip喵。

    输入:
        input_root: Kaggle `/kaggle/input` 根目录喵。
    输出:
        最大的非空 runtime.zip 路径喵。
    预期:
        runtime-upload 与 runtime-artifact 可能同时存在两份副本，任取完整最大一份喵。
    """
    matches: list[tuple[int, Path]] = []
    for path in Path(input_root).rglob("runtime.zip"):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > min_bytes:
            matches.append((size, path))
    if not matches:
        raise FileNotFoundError("Kernel 输入中没有完整的 runtime.zip喵")
    size, path = max(matches, key=lambda item: item[0])
    print(
        f"[teacher] runtime archive={path}，{size / 1024**3:.2f} GiB喵",
        flush=True,
    )
    return path


def mounted_runtime_bundle(
    input_root: Path,
    min_bytes: int = 1024**3,
) -> Path:
    """从 Kernel 输出中定位最大的完整 runtime.bin喵。

    输入:
        input_root: Kaggle `/kaggle/input` 根目录喵。
    输出:
        最大的非空 runtime.bin 路径喵。
    预期:
        kernel 输出与 Dataset 挂载可能同时保留两份副本，任取完整最大一份喵。
    """
    matches: list[tuple[int, Path]] = []
    for path in Path(input_root).rglob(GPU_RUNTIME_BUNDLE_NAME):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > min_bytes:
            matches.append((size, path))
    if not matches:
        raise FileNotFoundError(
            f"Kernel 输入中没有完整的 {GPU_RUNTIME_BUNDLE_NAME}喵"
        )
    size, path = max(matches, key=lambda item: item[0])
    print(
        f"[teacher] runtime bundle={path}，{size / 1024**3:.2f} GiB喵",
        flush=True,
    )
    return path


def _find_corpus(input_root: Path, spec: RunSpec) -> Path:
    """优先按引用找语料，再退回全输入树中唯一的 prompts.jsonl喵。"""
    try:
        candidate = mounted_dataset(input_root, spec.corpus_ref)
        if (candidate / "prompts.jsonl").is_file():
            return candidate
    except FileNotFoundError:
        pass
    matches = sorted(input_root.rglob("prompts.jsonl"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"预期挂载一个 prompts.jsonl，实际找到 {len(matches)} 个喵"
        )
    return matches[0].parent


def _find_completed_done(input_root: Path, spec: RunSpec) -> Path | None:
    """查找同名完成数据集，只返回带合法 done.json 的目录喵。"""
    expected = f"{spec.slug}-done"
    for path in input_root.rglob("done.json"):
        if path.parent.name != expected:
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("format") == CACHE_FORMAT and value.get("complete") is True:
            return path.parent
    return None


def validate_completed_done(
    directory: Path,
    input_root: Path,
    account: str,
    rows: Sequence[Row],
    fingerprint: str,
    spec: RunSpec,
    shards: Sequence[Shard],
) -> None:
    """复验 done 索引、全部分片和平均 sink，确认可以安全跳过喵。"""
    try:
        payload = json.loads((directory / "done.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{directory} 的 done.json 无法读取喵") from error
    parts = payload.get("parts", [])
    checks = (
        payload.get("format") == CACHE_FORMAT,
        payload.get("complete") is True,
        payload.get("corpus") == spec.corpus,
        int(payload.get("corpus_version", -1)) == spec.corpus_version,
        payload.get("corpus_fingerprint") == fingerprint,
        int(payload.get("n_prompts", -1)) == len(rows),
        int(payload.get("n_tokens", -1)) == sum(row.n_tokens for row in rows),
        payload.get("dtype") == "bfloat16",
        payload.get("dtype_storage") == "uint16_little_endian_bfloat16",
        payload.get("backend") == spec.backend,
        payload.get("sink_excluded_from_fit", True) is True,
        payload.get(
            "feature_order", "corpus_row_order_then_token_order"
        ) == "corpus_row_order_then_token_order",
        len(parts) == len(shards),
    )
    if not all(checks):
        raise ValueError(f"{directory} 的完成索引与当前语料不一致喵")
    sink_sum = np.zeros(HIDDEN_SIZE, dtype=np.float64)
    for part_meta, shard in zip(parts, shards):
        expected = {
            "dataset": _part_handle(Job(spec, account), shard),
            "shard_index": shard.index,
            "row_start": shard.start,
            "row_stop": shard.stop,
            "tokens": shard.tokens,
        }
        for key, value in expected.items():
            if part_meta.get(key) != value:
                raise ValueError(
                    f"{directory} 的完成索引第 {shard.index} 片 {key} 不匹配喵"
                )
        part_dir = mounted_dataset(input_root, str(part_meta["dataset"]))
        sink_sum += validate_shard(part_dir, rows, shard, spec, fingerprint)
    sink_path = directory / "sink.npy"
    if not sink_path.is_file():
        raise ValueError(f"{directory} 缺少全量 sink.npy喵")
    sink = np.load(sink_path, allow_pickle=False)
    if sink.shape != (HIDDEN_SIZE,) or sink.dtype != np.float32:
        raise ValueError(f"{directory} 的 sink.npy 形状或 dtype 不对喵")
    expected_sink = (sink_sum / len(rows)).astype(np.float32)
    if not np.allclose(sink, expected_sink, rtol=1e-6, atol=2e-6):
        raise ValueError(f"{directory} 的 sink.npy 与分片累加不一致喵")
    print(
        f"[teacher] 完成标记复验通过：{len(shards)} 片 / {len(rows):,} 条喵",
        flush=True,
    )


def _load_job_corpus(
    job: Job, input_root: Path
) -> tuple[list[Row], str, list[Shard]]:
    """读取源语料并生成与落盘使用完全一致的分片计划喵。"""
    corpus_dir = _find_corpus(input_root, job.spec)
    rows, fingerprint = read_corpus(corpus_dir / "prompts.jsonl", limit=None)
    bytes_per_token = HIDDEN_SIZE * 2
    reserved = max(512 * 1024**2, job.spec.shard_bytes // 8)
    max_tokens = max(1, (job.spec.shard_bytes - reserved) // bytes_per_token)
    max_tokens = min(max_tokens, MAX_TEXT_TOKENS * 4096)
    return rows, fingerprint, plan_shards(rows, max_tokens)


def verify_completed_cache(job: Job, input_root: Path) -> bool:
    """在安装教师运行时不加载任何模型地验证完成缓存喵。"""
    done = _find_completed_done(input_root, job.spec)
    if done is None:
        return False
    rows, fingerprint, shards = _load_job_corpus(job, input_root)
    validate_completed_done(
        done, input_root, job.account, rows, fingerprint, job.spec, shards
    )
    return True


def _part_handle(job: Job, shard: Shard) -> str:
    """生成当前账号下稳定的分片数据集引用喵。"""
    return f"{job.account}/{job.spec.slug}-p{shard.index:04d}"


def can_start_next_shard(
    now: float,
    deadline: float,
    previous_shard_seconds: float,
) -> bool:
    """判断剩余会话时间能否完成下一片。

    输入:
        now/deadline: 单调时钟的当前值和停止时刻喵。
        previous_shard_seconds: 上一片从写入到上传完成的实测秒数喵。
    输出:
        剩余时间达到上一片耗时 105% 加 120 秒余量时为 True喵。
    预期:
        防止会话末尾启动注定做不完的分片，避免丢失未上传的部分产物喵。
    """
    if previous_shard_seconds < 0:
        raise ValueError("上一分片耗时不能小于 0喵")
    required_seconds = previous_shard_seconds * 1.05 + 120
    return deadline - now >= required_seconds


def _publish_index(
    work_root: Path,
    job: Job,
    rows: Sequence[Row],
    fingerprint: str,
    shards: Sequence[Shard],
    sink_sum: np.ndarray,
    publish: Callable[[str, Path], None],
) -> None:
    """发布只含索引与平均 sink 的完成数据集喵。"""
    directory = work_root / f"{job.spec.slug}-done"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    count = len(rows)
    sink = (sink_sum / count).astype(np.float32)
    np.save(directory / "sink.npy", sink, allow_pickle=False)
    payload = {
        "format": CACHE_FORMAT,
        "complete": True,
        "corpus": job.spec.corpus,
        "corpus_version": job.spec.corpus_version,
        "corpus_fingerprint": fingerprint,
        "n_prompts": count,
        "n_tokens": int(sum(row.n_tokens for row in rows)),
        "hidden_size": HIDDEN_SIZE,
        "dtype": "bfloat16",
        "dtype_storage": "uint16_little_endian_bfloat16",
        "backend": job.spec.backend,
        "raw_includes_sink": True,
        "sink_excluded_from_fit": True,
        "feature_order": "corpus_row_order_then_token_order",
        "sink_count": count,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "parts": [
            {
                "dataset": _part_handle(job, shard),
                "shard_index": shard.index,
                "row_start": shard.start,
                "row_stop": shard.stop,
                "tokens": shard.tokens,
            }
            for shard in shards
        ],
    }
    (directory / "done.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    publish(f"{job.account}/{job.spec.slug}-done", directory)
    print(f"[teacher] 全量完成：{count:,} 条 / {payload['n_tokens']:,} token喵", flush=True)


def run_feature_job(
    job: Job,
    input_root: Path,
    work_root: Path,
    encoder_factory: Callable[[int], Callable[[list[list[int]]], list[Features]]],
    publish: Callable[[str, Path], None],
) -> bool:
    """校验已挂载分片，构建下一个缺失分片并尝试发布完成索引。

    输入: 续跑任务、Kaggle 输入与工作目录、教师工厂和数据集发布回调。
    输出: 本次调用后是否已有完整完成标记。
    预期: 已有分片不重算；模型只在确实存在待处理分片时初始化喵。
    """
    done = _find_completed_done(input_root, job.spec)
    rows, fingerprint, shards = _load_job_corpus(job, input_root)
    if done is not None:
        validate_completed_done(
            done, input_root, job.account, rows, fingerprint, job.spec, shards
        )
        print("[teacher] 完成标记校验通过，立即退出喵", flush=True)
        return True
    completed = set(job.completed_parts)
    sink_sum = np.zeros(HIDDEN_SIZE, dtype=np.float64)
    owned = [shard for shard in shards if job.spec.owns_shard(shard.index)]
    print(
        f"[teacher] 本会话负责 {len(owned)}/{len(shards)} 个分片，"
        f"跨度={job.spec.shard_stride} 偏移={job.spec.shard_offset}喵",
        flush=True,
    )
    missing: list[Shard] = []
    for shard in owned:
        handle = _part_handle(job, shard)
        if handle in completed:
            directory = mounted_dataset(input_root, handle)
            sink_sum += validate_shard(directory, rows, shard, job.spec, fingerprint)
            print(f"[teacher] 复用 {handle}喵", flush=True)
        else:
            missing.append(shard)
    if not missing:
        if job.spec.shard_stride != 1:
            print(
                "[teacher] 本会话负责的分片都已完成，按分段模式不发布完成索引喵",
                flush=True,
            )
            return False
        _publish_index(
            work_root, job, rows, fingerprint, shards, sink_sum, publish
        )
        return True

    tokenizer_path = _ensure_tokenizer(work_root)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def tokenize(texts: list[str]) -> list[list[int]]:
        """按 MOSS 的 chat 模板重分词，并保持输入行序喵。"""
        template = (
            "<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        encodings = tokenizer.encode_batch(
            [template.format(text=text.strip()) for text in texts],
            add_special_tokens=False,
        )
        return [encoding.ids for encoding in encodings]

    encode = None
    deadline = time.monotonic() + max(60, job.spec.session_seconds - 20 * 60)
    previous_shard_seconds = None
    for position, shard in enumerate(missing):
        now = time.monotonic()
        if (
            encode is not None
            and previous_shard_seconds is not None
            and not can_start_next_shard(now, deadline, previous_shard_seconds)
        ):
            remaining_minutes = max(0.0, deadline - now) / 60
            required_minutes = (previous_shard_seconds * 1.05 + 120) / 60
            print(
                f"[teacher] 剩余 {remaining_minutes:.1f} 分钟，不足下一片预计需要的 "
                f"{required_minutes:.1f} 分钟，保留已上传分片并停止喵",
                flush=True,
            )
            return False
        if encode is not None and now >= deadline:
            print(
                f"[teacher] 剩余时间不足，保留已上传分片，停止在 {shard.index} 号片前喵",
                flush=True,
            )
            return False
        handle = _part_handle(job, shard)
        print(
            f"[teacher] 开始 {handle}：行 {shard.start:,}..{shard.stop:,}，"
            f"{shard.tokens:,} token喵",
            flush=True,
        )
        if encode is None:
            max_length = max(row.n_tokens for row in rows[shard.start : shard.stop])
            encode = encoder_factory(max_length)
            run_model_preflight(
                encode,
                tokenize([rows[shard.start].text])[0],
            )
        target = work_root / f"{job.spec.slug}-p{shard.index:04d}"
        required_bytes = shard.tokens * HIDDEN_SIZE * 2 + 128 * 1024**2
        free_bytes = shutil.disk_usage(work_root).free
        if free_bytes < required_bytes:
            raise RuntimeError(
                f"Kaggle 临时盘只剩 {free_bytes / 1024**3:.2f} GiB，"
                f"本片至少需要 {required_bytes / 1024**3:.2f} GiB喵"
            )
        shard_started = time.monotonic()
        write_shard(
            target,
            rows,
            shard,
            job.spec,
            fingerprint,
            tokenize,
            encode,
            batch_tokens=job.spec.batch_tokens,
            tensor_parallel_size=job.spec.parallel_size,
        )
        sink_sum += validate_shard(target, rows, shard, job.spec, fingerprint)
        publish(handle, target)
        shard_seconds = time.monotonic() - shard_started
        previous_shard_seconds = (
            shard_seconds
            if previous_shard_seconds is None
            else max(previous_shard_seconds, shard_seconds)
        )
        print(f"[teacher] 已上传 {handle}喵", flush=True)
        if target.exists():
            shutil.rmtree(target)
        if position + 1 < len(missing):
            print(
                f"[teacher] 本会话进度 {position + 1}/{len(missing)} 个待处理分片喵",
                flush=True,
            )
    _publish_index(
        work_root, job, rows, fingerprint, shards, sink_sum, publish
    )
    return True


def _ensure_tokenizer(work_root: Path) -> Path:
    """获取 tokenizer.json，并校验构建语料时的 SHA256喵。

    输入:
        work_root: 可写的临时目录；仅在未挂载模型缓存时作为 Hub 缓存喵。
    输出:
        已校验 SHA256 的 tokenizer.json 路径喵。
    预期:
        GPU runtime 已设置 MOSS_TEACHER_MODEL_PATH 时，只读取挂载模型目录，
        不导入 huggingface_hub，也不触发任何网络访问喵。
    """
    model_directory = os.environ.get("MOSS_TEACHER_MODEL_PATH")
    if model_directory:
        path = Path(model_directory) / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"挂载模型缺少 tokenizer.json：{path}喵"
            )
        print(f"[teacher] 使用挂载模型 tokenizer：{path}喵", flush=True)
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                MODEL_ID,
                "tokenizer.json",
                revision=MODEL_REVISION,
                cache_dir=str(work_root / "hf"),
            )
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA256:
        raise RuntimeError(
            f"教师分词器 SHA256={digest}，与语料构建版本 {TOKENIZER_SHA256} 不同喵"
        )
    return path


def validate_cached_model_directory(directory: Path) -> None:
    """校验自有模型缓存，确保运行时完全离线且 revision 正确喵。

    输入:
        directory: 挂载的模型 Dataset 根目录喵。
    输出:
        无返回值；配置、tokenizer 与权重索引有效时通过喵。
    预期:
        tokenizer SHA256 必须等于语料构建版本，不读取任何网络资源喵。
    """
    directory = Path(directory)
    config_path = directory / "config.json"
    tokenizer_path = directory / "tokenizer.json"
    index_path = directory / "model.safetensors.index.json"
    manifest_path = directory / "manifest.json"
    for path in (config_path, tokenizer_path, index_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"模型缓存缺少 {path.name}喵")
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_hash != TOKENIZER_SHA256:
        raise RuntimeError(
            f"模型缓存 tokenizer SHA256={tokenizer_hash}，"
            f"预期 {TOKENIZER_SHA256}喵"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("format") != GPU_MODEL_CACHE_FORMAT
        or manifest.get("revision") != MODEL_REVISION
        or manifest.get("tokenizer_sha256") != TOKENIZER_SHA256
    ):
        raise RuntimeError("模型缓存 manifest 的 revision/tokenizer 不一致喵")
    if (config.get("text_config") or {}).get("dtype") != "bfloat16":
        raise RuntimeError("模型缓存不是 BF16 text_config喵")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set((index.get("weight_map") or {}).values()))
    missing = [name for name in shards if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"模型缓存缺少权重分片 {missing}喵")


def create_transformers_gpu_encoder(
    max_length: int,
    model_directory: Path,
    batch_tokens: int = DEFAULT_GPU_BATCH_TOKENS,
) -> Callable[[list[list[int]]], list[Features]]:
    """创建双 T4 BF16 Transformers 教师喵。

    输入:
        max_length: 当前分片最长 token 数喵。
        model_directory: 自有 Kaggle Dataset 中挂载的固定 revision 模型喵。
        batch_tokens: 单个微批允许的最多矩形 token 槽位喵。
    输出:
        接收 token ID 行、按原序返回逐 token hidden 的冻结回调喵。
    预期:
        Qwen3_5TextModel 先以 bfloat16 载入 CPU，再按参数规模手动切成两段分别搬到
        两张 T4；前向按微批交替下发，段 1 在算第 i 批时段 0 已在算第 i+1 批喵。
        不使用 FP16，也不经过 vLLM 的 compute-capability 检查喵。
    """
    import torch

    causal_conv1d = validate_causal_conv1d_runtime()
    print(
        f"[teacher] causal_conv1d={causal_conv1d['version']}，"
        f"CUDA 扩展={causal_conv1d['extension']}喵",
        flush=True,
    )
    from transformers import Qwen3_5TextModel

    if not 0 < max_length <= MAX_TEXT_TOKENS:
        raise ValueError(f"本片最大长度 {max_length} 超出 1..{MAX_TEXT_TOKENS}喵")
    device_count = torch.cuda.device_count()
    if device_count < GPU_TP_SIZE:
        raise RuntimeError(
            f"Transformers 教师需要 {GPU_TP_SIZE} 张 T4，"
            f"实际只有 {device_count} 张喵"
        )
    validate_cached_model_directory(model_directory)
    free_bytes = {}
    for index in range(GPU_TP_SIZE):
        free_bytes[index], _ = torch.cuda.mem_get_info(index)
        probe = torch.ones(
            (8, 8),
            device=f"cuda:{index}",
            dtype=torch.bfloat16,
        )
        torch.mm(probe, probe)
        torch.cuda.synchronize(index)
    print(
        f"[teacher] 双 T4 BF16 单卡运算预检通过，"
        f"空闲显存={free_bytes}喵",
        flush=True,
    )
    print(
        f"[teacher] 加载 Transformers 文本主干：{model_directory}，"
        f"dtype=bfloat16，先落 CPU 再按层手动切分喵",
        flush=True,
    )
    model = Qwen3_5TextModel.from_pretrained(
        str(model_directory),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model.dtype != torch.bfloat16:
        raise RuntimeError(f"模型 dtype={model.dtype}，预期 bfloat16喵")
    build_stages, run_pipeline, _run_synchronized, stage_boundary = _overlap_helpers()
    costs = [
        sum(parameter.numel() for parameter in layer.parameters())
        for layer in model.layers
    ]
    costs[0] += sum(
        parameter.numel() for parameter in model.embed_tokens.parameters()
    )
    split = stage_boundary(costs)
    print(f"[teacher] 手动两段切分：split={split}喵", flush=True)
    stage0, stage1 = build_stages(model, split, "cuda:0", "cuda:1")
    device_types = {parameter.device.type for parameter in model.parameters()}
    if device_types != {"cuda"}:
        raise RuntimeError(
            f"模型参数没有全部留在 GPU，实际设备类型={device_types}喵"
        )
    used_devices = {
        parameter.device.index for parameter in model.parameters()
    }
    if used_devices != set(range(GPU_TP_SIZE)):
        raise RuntimeError(
            f"模型没有覆盖双 T4，实际设备={used_devices}喵"
        )
    fp16_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype == torch.float16
    ]
    if fp16_parameters:
        raise RuntimeError(
            f"模型出现 FP16 参数，拒绝运行：{fp16_parameters[:5]}喵"
        )
    input_device = next(model.parameters()).device
    pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(model.config, "eos_token_id", 0)
    if isinstance(pad_token_id, list):
        pad_token_id = pad_token_id[0]
    pad_token_id = int(pad_token_id or 0)
    placement = {
        index: sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.device.index == index
        )
        for index in range(GPU_TP_SIZE)
    }
    print(
        f"[teacher] Transformers BF16 模型已上双卡："
        f"参数数={placement}喵",
        flush=True,
    )
    order_verified = False
    processed_tokens = 0
    session_started = time.monotonic()

    def forward_indices(token_batches: list[list[int]], indices: list[int]):
        """按 padding token 预算分组下发给两段流水，保持 indices 对应顺序喵。

        输入: 全部 token 行与本次要算的下标喵。
        输出: 与 indices 同序的 BF16 比特矩阵列表喵。
        预期: 分组只决定批形状；组内仍单线程顺序排进各自设备的流，
              段 1 处理第 i 组时段 0 可以处理第 i+1 组喵。
        """
        matrices: dict[int, np.ndarray] = {}
        ordered = sorted(indices, key=lambda index: len(token_batches[index]), reverse=True)
        prepared: list[tuple[torch.Tensor, torch.Tensor]] = []
        groups: list[list[int]] = []
        position = 0
        while position < len(ordered):
            group: list[int] = []
            used_padded_tokens = 0
            width = 0
            while position + len(group) < len(ordered):
                candidate = ordered[position + len(group)]
                candidate_width = max(width, len(token_batches[candidate]))
                candidate_used = candidate_width * (len(group) + 1)
                if group and candidate_used > batch_tokens:
                    break
                group.append(candidate)
                width = candidate_width
                used_padded_tokens = candidate_used
            if not group:
                group = [ordered[position]]
                width = len(token_batches[group[0]])
                used_padded_tokens = width
            input_ids = torch.full(
                (len(group), width),
                pad_token_id,
                dtype=torch.long,
                device=input_device,
            )
            attention_mask = torch.zeros(
                (len(group), width),
                dtype=torch.long,
                device=input_device,
            )
            for local_index, batch_index in enumerate(group):
                length = len(token_batches[batch_index])
                input_ids[local_index, :length] = torch.tensor(
                    token_batches[batch_index],
                    dtype=torch.long,
                    device=input_device,
                )
                attention_mask[local_index, :length] = 1
            prepared.append((input_ids, attention_mask))
            groups.append(group)
            position += len(group)
            effective_tokens = sum(len(token_batches[index]) for index in group)
            print(
                f"[teacher] Transformers 微批："
                f"{len(group)} 条 / 有效 token {effective_tokens:,} / "
                f"计算槽位 {used_padded_tokens:,} / "
                f"padding {used_padded_tokens - effective_tokens:,}喵",
                flush=True,
            )
        with torch.inference_mode():
            for start in range(0, len(prepared), PIPELINE_WINDOW):
                window = prepared[start : start + PIPELINE_WINDOW]
                window_started = time.monotonic()
                states = run_pipeline(window, stage0, stage1)
                torch.cuda.synchronize()
                window_seconds = max(time.monotonic() - window_started, 1e-6)
                window_slots = sum(int(item[0].numel()) for item in window)
                print(
                    f"[teacher] 窗口 {start // PIPELINE_WINDOW}："
                    f"{len(window)} 批 / {window_slots:,} 槽位 / "
                    f"{window_seconds:.1f} 秒 / "
                    f"{window_slots / window_seconds:.1f} token/s喵",
                    flush=True,
                )
                for group, state in zip(groups[start : start + len(window)], states):
                    if state.dtype == torch.float16:
                        raise RuntimeError("教师前向返回了 FP16 hidden，拒绝继续喵")
                    # 先按 BF16 回传可将 PCIe 数据量减半，再在 CPU 精确展开到 FP32喵。
                    host = state.cpu()
                    for local_index, batch_index in enumerate(group):
                        length = len(token_batches[batch_index])
                        matrices[batch_index] = (
                            host[local_index, :length].view(torch.uint16).numpy()
                        )
        return [matrices[index] for index in indices]

    def encode(token_batches: list[list[int]]) -> list[Features]:
        """执行双卡 BF16 前向并立即报告块吞吐喵。"""
        nonlocal order_verified, processed_tokens
        started = time.monotonic()
        if not token_batches or any(not token_ids for token_ids in token_batches):
            raise ValueError("教师前向输入不能包含空 token 序列喵")
        indices = list(range(len(token_batches)))
        matrices = forward_indices(token_batches, indices)
        for token_ids, hidden in zip(token_batches, matrices):
            if hidden.shape != (len(token_ids), HIDDEN_SIZE):
                raise RuntimeError(
                    f"Transformers 返回 {hidden.shape}，"
                    f"预期 {(len(token_ids), HIDDEN_SIZE)}喵"
                )
        if not order_verified and len(token_batches) > 1:
            single = forward_indices(token_batches, [0])
            metrics = validate_batch_parity(
                [bfloat16_bits_to_float32(matrices[0])],
                [bfloat16_bits_to_float32(single[0])],
                threshold=0.995,
            )
            print(
                f"[teacher] 双卡批次/单条对拍通过："
                f"{int(metrics['tokens'])} token，"
                f"平均余弦 {metrics['mean_cosine']:.6f}喵",
                flush=True,
            )
            order_verified = True
        features = [
            Features(
                hidden=hidden,
                sink=bfloat16_bits_to_float32(hidden[0].copy()),
            )
            for hidden in matrices
        ]
        batch_tokens = sum(len(token_ids) for token_ids in token_batches)
        processed_tokens += batch_tokens
        elapsed = max(time.monotonic() - started, 1e-6)
        session_elapsed = max(time.monotonic() - session_started, 1e-6)
        print(
            f"[teacher] 批次完成：{batch_tokens:,} token，"
            f"本批 {batch_tokens / elapsed:.1f} token/s，"
            f"累计 {processed_tokens:,} token，"
            f"会话 {processed_tokens / session_elapsed:.1f} token/s喵",
            flush=True,
        )
        return features

    return encode


def create_vllm_encoder(max_length: int) -> Callable[[list[list[int]]], list[Features]]:
    """构建 TP8、BF16、无归一化的最后一层 token embedding 引擎。

    输入: 本片最长 token 数。
    输出: 接收 token ID 行并返回 Features 的冻结前向回调。
    预期: vLLM 在 8 颗 TPU 上做变长连续批处理，只取文本主干和最后一层喵。
    """
    import torch
    from vllm import LLM, PoolingParams
    from vllm.config import PoolerConfig

    if not 0 < max_length <= MAX_TEXT_TOKENS:
        raise ValueError(f"本片最大长度 {max_length} 超出 1..{MAX_TEXT_TOKENS}喵")
    pooler = PoolerConfig(task="token_embed", use_activation=False)
    model = LLM(
        model=MODEL_ID,
        revision=MODEL_REVISION,
        runner="pooling",
        convert="embed",
        tensor_parallel_size=8,
        dtype="bfloat16",
        max_model_len=MAX_TEXT_TOKENS,
        max_num_batched_tokens=32768,
        max_num_seqs=64,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        language_model_only=True,
        skip_tokenizer_init=True,
        trust_remote_code=False,
        pooler_config=pooler,
    )
    order_verified = False
    processed_tokens = 0
    started = time.monotonic()
    next_report = 262_144

    def hidden_matrix(output: object) -> np.ndarray:
        """把单个 vLLM pooling 输出转成 FP32 CPU 矩阵喵。"""
        data = output.outputs.data
        if not isinstance(data, torch.Tensor):
            data = torch.as_tensor(data)
        return data.detach().to(device="cpu", dtype=torch.float32).numpy()

    def encode(batches: list[list[int]]) -> list[Features]:
        """执行一次教师前向，按提示词顺序返回待 BF16 落盘的 FP32 数值喵。"""
        nonlocal order_verified, processed_tokens, next_report
        prompts = [{"prompt_token_ids": token_ids} for token_ids in batches]
        pooling_params = PoolingParams(task="token_embed", use_activation=False)
        outputs = model.encode(
            prompts,
            pooling_params=pooling_params,
            pooling_task="token_embed",
            use_tqdm=False,
        )
        validate_prompt_identity(batches, outputs)
        matrices = [hidden_matrix(output) for output in outputs]
        for token_ids, hidden in zip(batches, matrices):
            if hidden.shape != (len(token_ids), HIDDEN_SIZE):
                raise RuntimeError(
                    f"vLLM 返回 {hidden.shape}，预期 {(len(token_ids), HIDDEN_SIZE)}喵"
                )
        if not order_verified and len(batches) > 1:
            probes = min(3, len(batches))
            single_outputs = model.encode(
                [
                    {"prompt_token_ids": token_ids}
                    for token_ids in batches[:probes]
                ],
                pooling_params=PoolingParams(
                    task="token_embed", use_activation=False
                ),
                pooling_task="token_embed",
                use_tqdm=False,
            )
            validate_prompt_identity(batches[:probes], single_outputs)
            single_matrices = [hidden_matrix(output) for output in single_outputs]
            metrics = validate_batch_parity(
                matrices[:probes], single_matrices, threshold=0.995
            )
            print(
                "[teacher] 批次顺序对拍通过："
                f"{probes} 条 / {int(metrics['tokens'])} token，"
                f"平均余弦 {metrics['mean_cosine']:.6f}，"
                f"最小 {metrics['min_cosine']:.6f}喵",
                flush=True,
            )
        order_verified = True
        processed_tokens += sum(len(token_ids) for token_ids in batches)
        if processed_tokens >= next_report:
            elapsed = max(time.monotonic() - started, 1e-6)
            print(
                f"[teacher] 已处理 {processed_tokens:,} token，"
                f"会话平均 {processed_tokens / elapsed:.0f} token/s喵",
                flush=True,
            )
            next_report += 262_144
        result: list[Features] = []
        for hidden in matrices:
            result.append(
                Features(
                    hidden=hidden.astype(np.float32, copy=False),
                    sink=hidden[0].astype(np.float32, copy=True),
                )
            )
        return result

    return encode


def validate_preflight_features(
    features: Sequence[Features],
    expected_tokens: int,
) -> None:
    """验证模型预检输出的形状、维度和有限值喵。

    Args:
        features: 预检前向返回的单行特征喵。
        expected_tokens: 发送给模型的 token 数喵。

    Returns:
        None喵。

    Raises:
        RuntimeError: 形状、维度、sink 或数值不合法喵。
    """
    if len(features) != 1:
        raise RuntimeError(f"模型预检返回 {len(features)} 行，预期 1 行喵")
    feature = features[0]
    if feature.hidden.shape != (expected_tokens, HIDDEN_SIZE):
        raise RuntimeError(
            f"模型预检 hidden={feature.hidden.shape}，"
            f"预期 {(expected_tokens, HIDDEN_SIZE)}喵"
        )
    if feature.sink.shape != (HIDDEN_SIZE,):
        raise RuntimeError(
            f"模型预检 sink={feature.sink.shape}，预期 {(HIDDEN_SIZE,)}喵"
        )
    if not np.isfinite(feature.hidden).all() or not np.isfinite(feature.sink).all():
        raise RuntimeError("模型预检输出含 NaN 或 Inf喵")


def run_model_preflight(
    encode: Callable[[list[list[int]]], list[Features]],
    token_ids: Sequence[int],
) -> None:
    """在写正式分片前执行一次短前向喵。

    Args:
        encode: 已加载教师的单行编码回调喵。
        token_ids: 至少两个真实 token ID喵。

    Returns:
        None喵。

    Raises:
        ValueError: 预检 token 不足喵。
        RuntimeError: 模型输出形状或数值异常喵。
    """
    probe = list(token_ids[: min(16, len(token_ids))])
    if len(probe) < 2:
        raise ValueError("教师模型预检需要至少两个 token喵")
    print(f"[teacher] 开始模型预检：{len(probe)} token喵", flush=True)
    features = encode([probe])
    validate_preflight_features(features, len(probe))
    print("[teacher] 模型预检通过：形状与数值有限喵", flush=True)


def _runtime_fingerprint() -> None:
    """打印 TPU 运行时和设备信息，供失败日志定位喵。"""
    import importlib.metadata
    import torch

    versions = {}
    for package in ("torch", "torch-xla", "vllm-tpu", "jax", "jaxlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    print(f"[teacher] runtime versions={versions}喵", flush=True)
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()
    print(f"[teacher] torch={torch.__version__} xla_device={device}喵", flush=True)


def _gpu_runtime_fingerprint() -> None:
    """打印 CUDA、BF16 支持与双卡指纹喵。"""
    import importlib.metadata
    import torch

    versions = {}
    for package in (
        "torch",
        "torchvision",
        "vllm",
        "transformers",
        "accelerate",
        "huggingface-hub",
        "tokenizers",
        "safetensors",
        "kagglehub",
        "causal_conv1d",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    print(f"[teacher] GPU runtime versions={versions}喵", flush=True)
    expected_versions = {
        "torch": GPU_TORCH_VERSION,
        "torchvision": GPU_TORCHVISION_VERSION,
        "vllm": VLLM_GPU_VERSION,
        "transformers": TRANSFORMERS_VERSION,
    }
    mismatches = {
        name: (versions.get(name), expected)
        for name, expected in expected_versions.items()
        if str(versions.get(name, "")).split("+", 1)[0] != expected
    }
    if mismatches:
        raise RuntimeError(f"GPU runtime 缓存版本不匹配：{mismatches}喵")
    causal_conv1d = validate_causal_conv1d_runtime()
    print(
        f"[teacher] causal_conv1d runtime={causal_conv1d}喵",
        flush=True,
    )
    execution = validate_causal_conv1d_bf16_execution()
    print(
        f"[teacher] causal_conv1d BF16 对拍通过："
        f"max_abs={execution['max_absolute']:.6g}，"
        f"mean_abs={execution['mean_absolute']:.6g}，"
        f"cos={execution['cosine']:.6f}喵",
        flush=True,
    )
    count = torch.cuda.device_count()
    if count < 2:
        raise RuntimeError(f"GPU 教师需要双 T4，实际看到 {count} 张 CUDA 设备喵")
    capabilities = [
        torch.cuda.get_device_capability(index) for index in range(count)
    ]
    bf16_mode = "supported" if torch.cuda.is_bf16_supported() else "unsupported"
    devices = []
    for index in range(count):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        devices.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": ".".join(str(value) for value in capabilities[index]),
                "free_gib": round(free_bytes / 1024**3, 2),
                "total_gib": round(total_bytes / 1024**3, 2),
            }
        )
    print(
        f"[teacher] cuda={torch.version.cuda} bf16={bf16_mode} "
        f"devices={devices}喵",
        flush=True,
    )
    try:
        from transformers import Qwen3_5TextModel
    except Exception as error:
        raise RuntimeError(
            "Transformers GPU runtime 导入预检失败："
            f"{type(error).__name__}: {error}喵"
        ) from error
    print(
        f"[teacher] runtime 导入预检通过："
        f"Qwen3_5TextModel={Qwen3_5TextModel.__name__}喵",
        flush=True,
    )


def _runtime_install_and_restart() -> None:
    """在 Kaggle 临时盘建独立 venv、固定引擎版本后重启当前脚本喵。"""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"vllm-tpu {VLLM_TPU_VERSION} 需要 Python 3.12，"
            f"当前是 {sys.version.split()[0]}喵"
        )
    root = Path("/kaggle/tmp/moss-teacher-runtime")
    venv = root / "venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        root.mkdir(parents=True, exist_ok=True)
        install_env = os.environ.copy()
        install_env["UV_CACHE_DIR"] = str(root / "uv-cache")
        install_env["PIP_CACHE_DIR"] = str(root / "pip-cache")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "uv"],
            check=True,
            env=install_env,
        )
        subprocess.run(
            [sys.executable, "-m", "uv", "venv", str(venv), "--python", sys.executable],
            check=True,
            env=install_env,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--torch-backend=cpu",
                f"vllm-tpu=={VLLM_TPU_VERSION}",
                f"kagglehub=={KAGGLEHUB_VERSION}",
                "tokenizers==0.23.3",
            ],
            check=True,
            env=install_env,
        )
    environment = os.environ.copy()
    environment["MOSS_TEACHER_RUNTIME_VENV"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["HF_HOME"] = str(root / "hf")
    environment["HF_HUB_CACHE"] = str(root / "hf" / "hub")
    environment["VLLM_CACHE_ROOT"] = str(root / "vllm-cache")
    os.execve(str(python), [str(python), str(Path(__file__).resolve()), "--runtime"], environment)


def restore_sanitized_runtime_paths(directory: Path) -> int:
    """按 dist-info/RECORD 恢复旧 archive 中被替换的包文件路径喵。

    输入:
        directory: 已完整解压到本地盘的 GPU runtime 根目录喵。
    输出:
        实际恢复的普通文件数量喵。
    预期:
        先关闭全部 RECORD 文件再重命名，最后删除空目录，避免空 dist-info
        被 importlib.metadata 识别为无版本发行版喵。
    """
    directory = Path(directory)
    pairs: list[tuple[Path, Path]] = []
    for record in sorted(directory.rglob("*.dist-info/RECORD")):
        with record.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                original = row[0]
                path = PurePosixPath(original)
                if (
                    not original
                    or path.is_absolute()
                    or ".." in path.parts
                    or "\\" in original
                ):
                    continue
                sanitized = LEGACY_RUNTIME_UNSAFE_NAME.sub("_", original)
                if sanitized == original:
                    continue
                source = directory / PurePosixPath(sanitized)
                target = directory / path
                if not source.is_file():
                    continue
                if target.exists():
                    raise FileExistsError(
                        f"恢复 runtime 路径时目标已存在：{target}喵"
                    )
                pairs.append((source, target))
    restored = 0
    for source, target in pairs:
        if not source.is_file():
            raise FileNotFoundError(f"待恢复 runtime 路径已消失：{source}喵")
        if target.exists():
            raise FileExistsError(
                f"恢复 runtime 路径时目标已存在：{target}喵"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        restored += 1
    directories = sorted(
        (path for path in directory.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in directories:
        try:
            path.rmdir()
        except OSError:
            pass
    print(
        f"[teacher] runtime 原始包路径恢复完成：{restored} 个文件喵",
        flush=True,
    )
    return restored


def validate_runtime_executable_metadata(members: Sequence[zipfile.ZipInfo]) -> int:
    """检查 runtime 归档中可执行文件的 Unix 权限元数据喵。

    输入:
        members: runtime.zip 的中央目录成员喵。
    输出:
        带 Unix 可执行权限位的普通文件数量喵。
    预期:
        ptxas 必须存在且至少允许文件所有者执行，否则在 GPU 模型加载前失败喵。
    """
    ptxas = next(
        (member for member in members if member.filename == GPU_RUNTIME_PTXAS),
        None,
    )
    if ptxas is None:
        raise RuntimeError(
            f"runtime archive 缺少 {GPU_RUNTIME_PTXAS}，拒绝进入 GPU 模型加载喵"
        )
    ptxas_mode = (ptxas.external_attr >> 16) & 0o777
    if ptxas_mode & 0o100 == 0:
        raise RuntimeError(
            f"runtime archive 的 {GPU_RUNTIME_PTXAS} 缺少 Unix 执行位，"
            "需要先修复 runtime archive喵"
        )
    return sum(
        1
        for member in members
        if not member.is_dir()
        and ((member.external_attr >> 16) & 0o111)
    )


def validate_runtime_ptxas(runtime_directory: Path) -> str:
    """在加载 9B 权重前实际执行 runtime 自带的 ptxas喵。

    输入:
        runtime_directory: 已解压并恢复执行权限的 GPU runtime 根目录喵。
    输出:
        ptxas 版本输出的第一行非空文本喵。
    预期:
        文件缺失、无执行权限、ABI 不兼容或返回非零时立即抛错喵。
    """
    ptxas = Path(runtime_directory) / GPU_RUNTIME_PTXAS
    if not ptxas.is_file():
        raise FileNotFoundError(f"GPU runtime 缺少 ptxas：{ptxas}喵")
    result = subprocess.run(
        [str(ptxas), "--version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    output = (result.stdout or result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(
            f"GPU runtime 的 ptxas --version 失败，exit={result.returncode}："
            f"{output[-2000:]}喵"
        )
    version = next((line.strip() for line in output.splitlines() if line.strip()), "")
    if not version:
        raise RuntimeError("GPU runtime 的 ptxas --version 没有输出喵")
    print(f"[teacher] ptxas 预检通过：{version}喵", flush=True)
    return version


def extract_runtime_archive(
    archive: Path,
    destination: Path | None = None,
    *,
    report_seconds: float = 5.0,
) -> Path:
    """把单文件 runtime archive 顺序解压到本地盘并报告进度喵。

    输入:
        archive: Kernel 输出中挂载的 runtime.zip喵。
        destination: 本地目标目录；默认使用 Kaggle 临时盘喵。
        report_seconds: 进度报告的最大时间间隔喵。
    输出:
        包含 manifest.json 的本地 runtime 根目录喵。
    预期:
        拒绝绝对路径与父目录跳转，压缩成员按顺序读取，不经过展开 Dataset FUSE喵。
    """
    archive = Path(archive)
    destination = Path(
        destination or "/kaggle/tmp/moss-teacher-runtime-extracted"
    )
    completed = destination / ".extract-complete"
    if completed.is_file() and (destination / "manifest.json").is_file():
        print(f"[teacher] 复用本地 runtime archive：{destination}喵", flush=True)
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    copied = 0
    files = 0
    last_report_time = started
    with zipfile.ZipFile(archive) as payload:
        members = payload.infolist()
        executable_files = validate_runtime_executable_metadata(members)
        total_bytes = sum(
            member.file_size for member in members if not member.is_dir()
        )
        print(
            f"[teacher] 解压 runtime archive：{archive}，"
            f"{total_bytes / 1024**3:.2f} GiB，{len(members)} 项，"
            f"{executable_files} 个可执行文件喵",
            flush=True,
        )
        for member in members:
            relative = Path(member.filename)
            if (
                not member.filename
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError(
                    f"runtime archive 含非法路径：{member.filename!r}喵"
                )
            target = destination / relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                mode = (member.external_attr >> 16) & 0o777
                if mode:
                    target.chmod(mode)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with payload.open(member) as input_file, target.open("wb") as output_file:
                while True:
                    block = input_file.read(8 * 1024**2)
                    if not block:
                        break
                    output_file.write(block)
                    copied += len(block)
                    now = time.monotonic()
                    if now - last_report_time >= report_seconds:
                        print(
                            f"[teacher] runtime 解压进度："
                            f"{copied / 1024**3:.2f}/"
                            f"{total_bytes / 1024**3:.2f} GiB，"
                            f"{files} 个文件喵",
                            flush=True,
                        )
                        last_report_time = now
            mode = (member.external_attr >> 16) & 0o777
            if mode:
                target.chmod(mode)
            files += 1
    restored = restore_sanitized_runtime_paths(destination)
    if not (destination / "manifest.json").is_file():
        raise RuntimeError("runtime archive 解压后缺少 manifest.json喵")
    completed.write_text(
        json.dumps(
            {
                "bytes": copied,
                "files": files,
                "restored_paths": restored,
                "seconds": round(time.monotonic() - started, 3),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[teacher] runtime archive 解压完成："
        f"{copied / 1024**3:.2f} GiB，{files} 个文件喵",
        flush=True,
    )
    return destination


def extract_runtime_bundle(
    bundle: Path,
    destination: Path | None = None,
    *,
    report_seconds: float = 5.0,
) -> Path:
    """把 runtime.bin 头部之后的 tar 流顺序解压到本地盘喵。

    输入:
        bundle: Dataset 或 Kernel 输出中挂载的 runtime.bin喵。
        destination: 本地目标目录；默认使用 Kaggle 临时盘喵。
        report_seconds: 进度报告的最大时间间隔喵。
    输出:
        包含 manifest.json 的本地 runtime 根目录喵。
    预期:
        只读一次单文件流；头部之后按 tar 成员原样恢复路径与权限位，
        拒绝绝对路径、父目录跳转、符号链接和硬链接喵。
    """
    bundle = Path(bundle)
    destination = Path(
        destination or "/kaggle/tmp/moss-teacher-runtime-extracted"
    )
    completed = destination / ".extract-complete"
    if completed.is_file() and (destination / "manifest.json").is_file():
        print(f"[teacher] 复用本地 runtime bundle：{destination}喵", flush=True)
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    copied = 0
    files = 0
    executables = 0
    last_report_time = started
    with bundle.open("rb") as raw:
        magic = raw.read(len(GPU_RUNTIME_BUNDLE_MAGIC))
        if magic != GPU_RUNTIME_BUNDLE_MAGIC:
            raise RuntimeError(f"{bundle} 缺少 runtime.bin 固定头部喵")
        print(f"[teacher] 解压 runtime bundle：{bundle}喵", flush=True)
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (
                    not member.name
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or "\\" in member.name
                ):
                    raise ValueError(
                        f"runtime bundle 含非法路径：{member.name!r}喵"
                    )
                target = destination / relative
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    mode = member.mode & 0o777
                    if mode:
                        target.chmod(mode)
                    continue
                if member.issym() or member.islnk():
                    raise RuntimeError(
                        f"runtime bundle 含链接成员：{member.name}喵"
                    )
                if not member.isfile():
                    raise RuntimeError(
                        f"runtime bundle 含非普通文件成员：{member.name}喵"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(
                        f"runtime bundle 成员无法读取：{member.name}喵"
                    )
                with source, target.open("wb") as output_file:
                    while True:
                        block = source.read(8 * 1024**2)
                        if not block:
                            break
                        output_file.write(block)
                        copied += len(block)
                        now = time.monotonic()
                        if now - last_report_time >= report_seconds:
                            print(
                                f"[teacher] runtime 解压进度："
                                f"{copied / 1024**3:.2f} GiB，"
                                f"{files} 个文件喵",
                                flush=True,
                            )
                            last_report_time = now
                mode = member.mode & 0o777
                if mode:
                    target.chmod(mode)
                if mode & 0o111:
                    executables += 1
                files += 1
    if not (destination / "manifest.json").is_file():
        raise RuntimeError("runtime bundle 解压后缺少 manifest.json喵")
    completed.write_text(
        json.dumps(
            {
                "bytes": copied,
                "files": files,
                "executables": executables,
                "seconds": round(time.monotonic() - started, 3),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[teacher] runtime bundle 解压完成：{copied / 1024**3:.2f} GiB，"
        f"{files} 个文件，{executables} 个可执行喵",
        flush=True,
    )
    return destination


def materialize_runtime(
    source: Path,
    destination: Path | None = None,
    *,
    report_seconds: float = 5.0,
) -> Path:
    """把只读 Dataset 中的 runtime 树复制到本地盘并持续报告进度喵。

    输入:
        source: 已展开的 runtime 根目录喵。
        destination: 本地目标目录；默认使用 Kaggle 临时盘喵。
        report_seconds: 每经过多少秒至少报告一次喵。
    输出:
        复制完成并含有 manifest.json 的本地 runtime 根目录喵。
    预期:
        使用系统快速复制，并由后台线程按目标文件大小持续报告进度喵。
    """
    source = Path(source)
    destination = Path(
        destination or "/kaggle/tmp/moss-teacher-runtime-local"
    )
    manifest = source / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"runtime 源目录缺少 {manifest}喵")
    completed = destination / ".copy-complete"
    if completed.is_file() and (destination / "manifest.json").is_file():
        print(f"[teacher] 复用本地 runtime：{destination}喵", flush=True)
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    copied = 0
    files = 0
    current_target = ""
    state_lock = threading.Lock()
    stop_reporter = threading.Event()
    print(f"[teacher] 复制 runtime 到本地盘：{source} -> {destination}喵", flush=True)

    def report_progress() -> None:
        """每 5 秒报告已完成字节与当前文件大小喵。"""
        last_reported = -1
        while not stop_reporter.wait(report_seconds):
            with state_lock:
                completed = copied
                active = current_target
                count = files
            active_bytes = 0
            if active:
                try:
                    active_bytes = Path(active).stat().st_size
                except OSError:
                    pass
            total = completed + active_bytes
            if total != last_reported:
                print(
                    f"[teacher] runtime 复制进度："
                    f"{total / 1024**3:.2f} GiB，{count} 个文件喵",
                    flush=True,
                )
                last_reported = total

    reporter = threading.Thread(
        target=report_progress,
        name="runtime-copy-progress",
        daemon=True,
    )
    reporter.start()
    try:
        for current_root, directory_names, file_names in os.walk(source):
            directory_names.sort()
            file_names.sort()
            current_root = Path(current_root)
            relative_root = current_root.relative_to(source)
            target_root = destination / relative_root
            target_root.mkdir(parents=True, exist_ok=True)
            for file_name in file_names:
                path = current_root / file_name
                target = target_root / file_name
                with state_lock:
                    current_target = str(target)
                shutil.copyfile(path, target)
                copied_bytes = target.stat().st_size
                with state_lock:
                    copied += copied_bytes
                    files += 1
                    current_target = ""
                try:
                    target.chmod(path.stat().st_mode)
                except OSError:
                    pass
    finally:
        stop_reporter.set()
        reporter.join(timeout=1)
    if not (destination / "manifest.json").is_file():
        raise RuntimeError("runtime 复制完成但缺少 manifest.json喵")
    completed.write_text(
        json.dumps(
            {
                "bytes": copied,
                "files": files,
                "seconds": round(time.monotonic() - started, 3),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[teacher] runtime 本地复制完成：{copied / 1024**3:.2f} GiB，"
        f"{files} 个文件喵",
        flush=True,
    )
    return destination


def _gpu_runtime_mount_and_restart(
    runtime_directory: Path,
    model_directory: Path,
) -> None:
    """挂载自有运行时与模型 Dataset 后重启，不执行 pip喵。"""
    runtime_directory = Path(runtime_directory)
    model_directory = Path(model_directory)
    if runtime_directory.is_file():
        if runtime_directory.name == GPU_RUNTIME_BUNDLE_NAME:
            runtime_directory = extract_runtime_bundle(runtime_directory)
        else:
            runtime_directory = extract_runtime_archive(runtime_directory)
    else:
        manifest_path = runtime_directory / "manifest.json"
        if not manifest_path.is_file():
            archives = [
                path
                for path in (
                    runtime_directory / GPU_RUNTIME_BUNDLE_NAME,
                    runtime_directory / "runtime.zip",
                    runtime_directory / "archive.zip",
                )
                if path.is_file()
            ]
            if len(archives) != 1:
                raise FileNotFoundError(
                    f"runtime Dataset 应包含唯一 {GPU_RUNTIME_BUNDLE_NAME}，"
                    f"实际 {[path.name for path in archives]}喵"
                )
            if archives[0].name == GPU_RUNTIME_BUNDLE_NAME:
                runtime_directory = extract_runtime_bundle(archives[0])
            else:
                runtime_directory = extract_runtime_archive(archives[0])
    manifest = runtime_directory / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"运行时缓存缺少 {manifest}喵")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    probe = payload.get("probe") or {}
    expected = {
        "torch": GPU_TORCH_VERSION,
        "torchvision": GPU_TORCHVISION_VERSION,
        "vllm": VLLM_GPU_VERSION,
        "transformers": TRANSFORMERS_VERSION,
    }
    mismatches = {
        name: (probe.get(name), version)
        for name, version in expected.items()
        if str(probe.get(name, "")).split("+", 1)[0] != version
    }
    if payload.get("format") != GPU_RUNTIME_CACHE_FORMAT or mismatches:
        raise RuntimeError(
            f"运行时缓存 manifest 不匹配：format="
            f"{payload.get('format')}，versions={mismatches}喵"
        )
    if str(runtime_directory).startswith("/kaggle/input/"):
        runtime_directory = materialize_runtime(runtime_directory)
    validate_runtime_ptxas(runtime_directory)
    validate_cached_model_directory(model_directory)
    environment = os.environ.copy()
    prior_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(runtime_directory)
        if not prior_pythonpath
        else str(runtime_directory) + os.pathsep + prior_pythonpath
    )
    library_paths = [
        str(path)
        for path in sorted((runtime_directory / "nvidia").glob("*/lib"))
        if path.is_dir()
    ]
    torch_lib = runtime_directory / "torch" / "lib"
    if torch_lib.is_dir():
        library_paths.insert(0, str(torch_lib))
    triton_lib = runtime_directory / "triton" / "backends" / "nvidia" / "lib"
    if triton_lib.is_dir():
        library_paths.insert(0, str(triton_lib))
    prior_library_path = environment.get("LD_LIBRARY_PATH")
    if prior_library_path:
        library_paths.append(prior_library_path)
    if library_paths:
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)
    environment["MOSS_TEACHER_GPU_RUNTIME"] = "1"
    environment["MOSS_TEACHER_MODEL_PATH"] = str(model_directory)
    environment["TRITON_PTXAS_PATH"] = str(
        runtime_directory / GPU_RUNTIME_PTXAS
    )
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    environment["VLLM_CACHE_ROOT"] = "/kaggle/tmp/moss-teacher-vllm-cache"
    environment["TRITON_CACHE_DIR"] = "/kaggle/tmp/moss-teacher-triton-cache"
    environment["TORCHINDUCTOR_CACHE_DIR"] = "/kaggle/tmp/moss-teacher-inductor-cache"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    environment["PYTHONUNBUFFERED"] = "1"
    print(
        f"[teacher] 挂载自有缓存重启：runtime={runtime_directory}，"
        f"model={model_directory}喵",
        flush=True,
    )
    os.execve(
        sys.executable,
        [sys.executable, str(Path(__file__).resolve()), "--runtime"],
        environment,
    )


def _publish_dataset(handle: str, directory: Path) -> None:
    """创建或更新私有教师分片 Dataset喵。

    输入:
        handle: 当前账号下的 owner/slug，不带版本号喵。
        directory: 只含 teacher.raw、sink_sum.npy 和 meta.json 的目录喵。
    输出:
        无返回值；Kaggle 返回非空 ref 时视为调用成功喵。
    预期:
        使用缓存构建器已经验证可用的 Kaggle API，而不是另写上传协议喵。
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import HTTPError

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"待上传目录不存在：{directory}喵")
    metadata = {
        "title": directory.name,
        "id": handle,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (directory / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    api = KaggleApi()
    api.authenticate()
    try:
        api.dataset_status(handle)
        exists = True
    except HTTPError as error:
        if error.response is None or error.response.status_code not in (403, 404):
            raise
        exists = False
    version_notes = f"{CACHE_FORMAT}: {directory.name}"
    if exists:
        response = api.dataset_create_version(
            str(directory),
            version_notes=version_notes,
            quiet=False,
            convert_to_csv=False,
            dir_mode="skip",
        )
    else:
        response = api.dataset_create_new(
            str(directory),
            public=False,
            quiet=False,
            convert_to_csv=False,
            dir_mode="skip",
        )
    if response.error:
        raise RuntimeError(f"创建教师 Dataset 失败：{response.error}喵")
    if not response.ref:
        raise RuntimeError(
            f"创建教师 Dataset 未返回引用：{response.status}喵"
        )
    print(
        f"[teacher] Dataset 创建响应：{response.ref}，"
        f"status={response.status}，notes={version_notes}喵",
        flush=True,
    )


def runtime_preflight(input_root: Path | None = None) -> int:
    """在 CPU 上解压挂载的 runtime.bin 并校验清单、版本与 ptxas喵。

    输入:
        input_root: Kaggle `/kaggle/input` 根目录喵。
    输出: 成功返回 0，失败抛出包含具体阶段的人话异常喵。
    预期:
        不导入教师权重、不启动 GPU；只验证单文件流可解、manifest 指纹一致、
        ptxas 可执行，作为 GPU 任务前的独立门禁喵。
    """
    bundle = mounted_runtime_bundle(Path(input_root or "/kaggle/input"))
    destination = extract_runtime_bundle(
        bundle,
        Path("/kaggle/tmp/moss-runtime-preflight"),
    )
    manifest_path = destination / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    probe = payload.get("probe") or {}
    expected = {
        "torch": GPU_TORCH_VERSION,
        "torchvision": GPU_TORCHVISION_VERSION,
        "vllm": VLLM_GPU_VERSION,
        "transformers": TRANSFORMERS_VERSION,
    }
    mismatches = {
        name: (probe.get(name), version)
        for name, version in expected.items()
        if str(probe.get(name, "")).split("+", 1)[0] != version
    }
    if payload.get("format") != GPU_RUNTIME_CACHE_FORMAT or mismatches:
        raise RuntimeError(
            f"runtime.bin manifest 不匹配：format={payload.get('format')}，"
            f"versions={mismatches}喵"
        )
    ptxas_version = validate_runtime_ptxas(destination)
    print(
        "[teacher] RUNTIME_PREFLIGHT_RESULT="
        + json.dumps(
            {
                "bundle": str(bundle),
                "bundle_bytes": bundle.stat().st_size,
                "runtime_dir": str(destination),
                "format": payload.get("format"),
                "probe": probe,
                "ptxas": ptxas_version,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def _cpu_bench(model_path: Path) -> int:
    """在 CPU 上量 9B 文本主干的单会话吞吐喵。

    输入: 挂载好的教师模型目录喵。
    输出: 进程退出码；结果以 ``CPU_BENCH_RESULT=`` 单行 JSON 打印喵。
    预期: 载入 BF16 9B（约 15.87 GB）后跑两次 256 token 前向，报每秒 token 数喵。
    """
    import time

    import torch
    from transformers import Qwen3_5TextModel

    threads = os.cpu_count() or 4
    torch.set_num_threads(threads)
    print(f"[teacher] CPU 线程数={threads}喵", flush=True)
    model = Qwen3_5TextModel.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    import transformers.models.qwen3_5.modeling_qwen3_5 as modeling

    for kernel_name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        decorated = getattr(modeling, kernel_name, None)
        reference = getattr(decorated, "__wrapped__", None)
        if reference is not None:
            setattr(modeling, kernel_name, reference)

    generator = torch.Generator().manual_seed(20261205)
    ids = torch.randint(0, VOCAB_SIZE, (1, 256), generator=generator)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    started = time.monotonic()
    with torch.inference_mode():
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    seconds = max(time.monotonic() - started, 1e-6)
    result = {
        "tokens": int(ids.numel()),
        "seconds": seconds,
        "tokens_per_second": ids.numel() / seconds,
        "threads": threads,
    }
    print(
        "CPU_BENCH_RESULT=" + json.dumps(result, ensure_ascii=False),
        flush=True,
    )
    return 0


def cpu_bench_kernel_metadata(account: str, runtime_cache: str, model_cache: str) -> dict:
    """返回纯 CPU 基准 Kernel 的元数据喵。"""
    return {
        "id": f"{account}/moss-cpu-bench",
        "title": "MOSS cpu bench",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [runtime_cache],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [model_cache],
    }


BATCH_GATE_ROWS = 16
BATCH_GATE_SHORT = 512
BATCH_GATE_LONG = 768
BATCH_GATE_REPEATS = 2


def batch_gate_kernel_metadata(account: str, runtime_cache: str, model_cache: str) -> dict:
    """返回批大小门禁 Kernel 的元数据喵。"""
    return {
        "id": f"{account}/moss-batch-gate",
        "title": "MOSS batch gate",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": GPU_ACCELERATOR,
        "dataset_sources": [runtime_cache],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [model_cache],
    }


def _batch_gate(model_path: Path) -> int:
    """在双 T4 上比较 8,192 与 12,288 两种批形状的吞吐与一致性喵。

    输入: 挂载好的教师模型目录喵。
    输出: 进程退出码；结果以 ``BATCH_GATE_RESULT=`` 单行 JSON 打印喵。
    预期: 同一批 token 右补零到较长形状，短形状输出应与长形状前段一致喵。
    """
    import time

    import torch
    from transformers import Qwen3_5TextModel

    max_memory = {}
    for index in range(GPU_TP_SIZE):
        free_bytes, _ = torch.cuda.mem_get_info(index)
        max_memory[index] = int(free_bytes * 0.90)
    model = Qwen3_5TextModel.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    device = next(model.parameters()).device

    generator = torch.Generator().manual_seed(20261205)
    short_ids = torch.randint(0, VOCAB_SIZE, (BATCH_GATE_ROWS, BATCH_GATE_SHORT), generator=generator)
    pad_ids = torch.full(
        (BATCH_GATE_ROWS, BATCH_GATE_LONG - BATCH_GATE_SHORT), pad_id, dtype=torch.long
    )
    long_ids = torch.cat([short_ids, pad_ids], dim=1).to(device)
    short_ids = short_ids.to(device)
    short_mask = torch.ones(BATCH_GATE_ROWS, BATCH_GATE_SHORT, dtype=torch.long, device=device)
    long_mask = torch.cat(
        [
            short_mask,
            torch.zeros(
                BATCH_GATE_ROWS,
                BATCH_GATE_LONG - BATCH_GATE_SHORT,
                dtype=torch.long,
                device=device,
            ),
        ],
        dim=1,
    )

    def run(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """执行一次前向并返回最后层隐状态。"""
        with torch.inference_mode():
            return model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

    reference = run(short_ids, short_mask)
    long_out = run(long_ids, long_mask)[:, :BATCH_GATE_SHORT]
    cosine = float(
        torch.nn.functional.cosine_similarity(
            reference.flatten().float(), long_out.flatten().float(), dim=0
        )
    )
    max_abs = float((reference.float() - long_out.float()).abs().max())

    timings = {}
    for name, ids, mask, tokens in (
        ("short", short_ids, short_mask, BATCH_GATE_ROWS * BATCH_GATE_SHORT),
        ("long", long_ids, long_mask, BATCH_GATE_ROWS * BATCH_GATE_LONG),
    ):
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(BATCH_GATE_REPEATS):
            run(ids, mask)
        torch.cuda.synchronize()
        elapsed = max(time.monotonic() - started, 1e-6)
        timings[name] = tokens * BATCH_GATE_REPEATS / elapsed

    result = {
        "short_tokens_per_second": timings["short"],
        "long_tokens_per_second": timings["long"],
        "speedup": timings["long"] / max(timings["short"], 1e-6),
        "cosine": cosine,
        "max_absolute": max_abs,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 1024**3,
    }
    print("BATCH_GATE_RESULT=" + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


OVERLAP_GATE_ROWS = 16
OVERLAP_GATE_WIDTH = 512
OVERLAP_GATE_BATCHES = 12
PIPELINE_WINDOW = 8


def overlap_gate_kernel_metadata(
    account: str,
    runtime_cache: str,
    model_cache: str,
    corpus: str,
) -> dict:
    """返回重叠测速 Kernel 的元数据喵。"""
    return {
        "id": f"{account}/moss-overlap-gate",
        "title": "MOSS overlap gate",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": GPU_ACCELERATOR,
        "dataset_sources": [runtime_cache, corpus],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [model_cache],
    }


def _overlap_helpers():
    """加载两段流水模块，单文件上传时用内嵌源码喵。"""
    try:
        from .overlap import (
            build_stages,
            run_pipeline,
            run_synchronized,
            stage_boundary,
        )

        return build_stages, run_pipeline, run_synchronized, stage_boundary
    except ImportError:
        if not EMBEDDED_OVERLAP:
            raise
        import sys as _sys
        import types as _types

        module = _types.ModuleType("overlap")
        exec(compile(EMBEDDED_OVERLAP, "<overlap>", "exec"), module.__dict__)
        _sys.modules["overlap"] = module
        return (
            module.build_stages,
            module.run_pipeline,
            module.run_synchronized,
            module.stage_boundary,
        )


def _overlap_gate_real(model_path: Path, corpus_dir: Path) -> int:
    """用真实语料块比较窗口 8 与窗口 32 的教师吞吐喵。

    输入: 挂载的模型目录、挂载的语料目录喵。
    输出: 退出码；结果以 ``REAL_GATE_RESULT=`` 单行 JSON 打印喵。
    预期: 同一组 16 个真实块各跑一遍，只改窗口大小，其余完全一致喵。
    """
    import torch
    from tokenizers import Tokenizer

    global PIPELINE_WINDOW

    texts: list[str] = []
    with (corpus_dir / "prompts.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(texts) >= 400:
                break
            payload = json.loads(line)
            text = payload.get("text") or payload.get("prompt")
            if text:
                texts.append(text)
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    encoded = [tokenizer.encode(text).ids[:MAX_TEXT_TOKENS] for text in texts]
    encoded = [ids for ids in encoded if ids]
    rows = [Row(str(index), "", len(ids)) for index, ids in enumerate(encoded)]
    chunks = _iter_token_chunks(rows, encoded, DEFAULT_GPU_BATCH_TOKENS)[:16]
    ids = [seq for _, chunk in chunks for seq in chunk]
    tokens = sum(len(seq) for seq in ids)
    print(
        f"[teacher] 真语料门禁：{len(chunks)} 块 / {tokens:,} token喵",
        flush=True,
    )
    encode = create_transformers_gpu_encoder(
        max(len(seq) for seq in ids), model_path, DEFAULT_GPU_BATCH_TOKENS
    )
    result: dict[str, float] = {}
    with torch.inference_mode():
        for window in (8, 32):
            PIPELINE_WINDOW = window
            torch.cuda.synchronize()
            started = time.monotonic()
            encode(ids)
            torch.cuda.synchronize()
            seconds = max(time.monotonic() - started, 1e-6)
            result[str(window)] = tokens / seconds
            print(
                f"[teacher] 窗口 {window}：{seconds:.1f} 秒 / "
                f"{tokens / seconds:.1f} token/s喵",
                flush=True,
            )
    print("REAL_GATE_RESULT=" + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


def _overlap_gate(model_path: Path, corpus_dir: Path | None = None) -> int:
    """比较「一次只算一批」与「两段流水」的吞吐喵。

    输入: 挂载好的教师模型目录，可选真实语料目录喵。
    输出: 进程退出码；结果以 ``OVERLAP_GATE_RESULT=`` 单行 JSON 打印喵。
    预期: 有真实语料时改走真实块对照，没有时才退回合成等长数据喵。
    """
    if corpus_dir is not None:
        return _overlap_gate_real(model_path, corpus_dir)
    import time

    import torch
    from transformers import Qwen3_5TextModel

    build_stages, run_pipeline, run_synchronized, stage_boundary = _overlap_helpers()

    print("[teacher] 流水门禁：CPU 加载开始喵", flush=True)
    model = Qwen3_5TextModel.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    costs = [sum(p.numel() for p in layer.parameters()) for layer in model.layers]
    costs[0] += sum(p.numel() for p in model.embed_tokens.parameters())
    split = stage_boundary(costs)
    print(f"[teacher] 切点 split={split}喵", flush=True)
    stage0, stage1 = build_stages(model, split, "cuda:0", "cuda:1")

    generator = torch.Generator().manual_seed(20261205)
    batches = [
        (
            torch.randint(
                0,
                VOCAB_SIZE,
                (OVERLAP_GATE_ROWS, OVERLAP_GATE_WIDTH),
                generator=generator,
            ),
            torch.ones(OVERLAP_GATE_ROWS, OVERLAP_GATE_WIDTH, dtype=torch.long),
        )
        for _ in range(OVERLAP_GATE_BATCHES)
    ]
    tokens = OVERLAP_GATE_ROWS * OVERLAP_GATE_WIDTH

    with torch.inference_mode():
        reference = stage1(stage0(batches[0])).float().cpu()
    torch.cuda.synchronize()

    with torch.inference_mode():
        started = time.monotonic()
        serial_outputs = run_synchronized(batches, stage0, stage1)
        serial_seconds = time.monotonic() - started

        started = time.monotonic()
        piped_outputs = run_pipeline(batches, stage0, stage1)
        torch.cuda.synchronize()
        piped_seconds = time.monotonic() - started

    windows = (4, 6)
    window_tokens_per_second: dict[str, float] = {
        "12": tokens * len(batches) / max(piped_seconds, 1e-6)
    }
    for window_size in windows:
        with torch.inference_mode():
            started = time.monotonic()
            for start in range(0, len(batches), window_size):
                run_pipeline(batches[start : start + window_size], stage0, stage1)
            torch.cuda.synchronize()
        window_tokens_per_second[str(window_size)] = tokens * len(batches) / max(
            time.monotonic() - started, 1e-6
        )
    print(
        "WINDOW_SWEEP_RESULT="
        + json.dumps(window_tokens_per_second, ensure_ascii=False),
        flush=True,
    )

    max_abs = max(
        float((piped.float().cpu() - serial).abs().max())
        for piped, serial in zip(piped_outputs, serial_outputs)
    )
    max_abs_first = float((piped_outputs[0].float().cpu() - reference).abs().max())
    result = {
        "micro_batches": len(batches),
        "serial_tokens_per_second": tokens * len(batches) / max(serial_seconds, 1e-6),
        "pipeline_tokens_per_second": tokens * len(batches) / max(piped_seconds, 1e-6),
        "speedup": (tokens * len(batches) / max(piped_seconds, 1e-6))
        / max(tokens * len(batches) / max(serial_seconds, 1e-6), 1e-6),
        "max_absolute": max_abs,
        "max_absolute_first": max_abs_first,
        "split": split,
    }
    print("OVERLAP_GATE_RESULT=" + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


def runtime_main() -> int:
    """解析启动器写入的运行配置并恢复教师缓存任务喵。"""
    config = json.loads(RUNTIME_CONFIG_JSON)
    if not config:
        raise RuntimeError("运行配置为空，请用本地启动器推送脚本喵")
    if config.get("runtime_preflight"):
        return runtime_preflight()
    if config.get("overlap_gate"):
        gate_root = Path("/kaggle/input")
        if os.environ.get("MOSS_TEACHER_GPU_RUNTIME") != "1":
            gate_model = mounted_teacher_model(gate_root)
            gate_runtime = mounted_runtime_bundle(gate_root)
            _gpu_runtime_mount_and_restart(gate_runtime, gate_model)
            raise AssertionError("os.execve 没有替换进程喵")
        gate_model_path = Path(os.environ["MOSS_TEACHER_MODEL_PATH"])
        print("[teacher] GPU runtime import 开始喵", flush=True)
        _gpu_runtime_fingerprint()
        print("[teacher] GPU runtime import 完成喵", flush=True)
        corpus_ref = str(config.get("corpus") or "")
        gate_corpus = (
            mounted_dataset(Path("/kaggle/input"), corpus_ref) if corpus_ref else None
        )
        return _overlap_gate(gate_model_path, gate_corpus)
    if config.get("batch_gate"):
        gate_root = Path("/kaggle/input")
        if os.environ.get("MOSS_TEACHER_GPU_RUNTIME") != "1":
            gate_model = mounted_teacher_model(gate_root)
            gate_runtime = mounted_runtime_bundle(gate_root)
            _gpu_runtime_mount_and_restart(gate_runtime, gate_model)
            raise AssertionError("os.execve 没有替换进程喵")
        gate_model_path = Path(os.environ["MOSS_TEACHER_MODEL_PATH"])
        print("[teacher] GPU runtime import 开始喵", flush=True)
        _gpu_runtime_fingerprint()
        print("[teacher] GPU runtime import 完成喵", flush=True)
        return _batch_gate(gate_model_path)
    if config.get("cpu_bench"):
        bench_root = Path("/kaggle/input")
        if os.environ.get("MOSS_TEACHER_GPU_RUNTIME") != "1":
            bench_model = mounted_teacher_model(bench_root)
            bench_runtime = mounted_runtime_bundle(bench_root)
            _gpu_runtime_mount_and_restart(bench_runtime, bench_model)
            raise AssertionError("os.execve 没有替换进程喵")
        bench_model_path = Path(os.environ["MOSS_TEACHER_MODEL_PATH"])
        return _cpu_bench(bench_model_path)
    print(
        f"[teacher] 读取运行配置：backend={config.get('backend', 'tpu')}，"
        f"corpus={config.get('corpus')}，"
        f"version={config.get('corpus_version')}喵",
        flush=True,
    )
    started = time.time()
    spec = RunSpec(
        corpus=str(config["corpus"]),
        corpus_version=int(config["corpus_version"]),
        shard_bytes=int(config["shard_bytes"]),
        session_seconds=int(config["session_seconds"]),
        backend=str(config.get("backend", "tpu")),
        gpu_batch_tokens=int(
            config.get("gpu_batch_tokens", DEFAULT_GPU_BATCH_TOKENS)
        ),
        runtime_cache=config.get("runtime_cache"),
        model_cache=config.get("model_cache"),
        runtime_kernel=config.get("runtime_kernel"),
        shard_stride=int(config.get("shard_stride", 1)),
        shard_offset=int(config.get("shard_offset", 0)),
    )
    job = Job(spec, str(config["account"]), tuple(config.get("completed_parts", [])))
    input_root = Path("/kaggle/input")
    print("[teacher] 检查已完成分片与完成索引喵", flush=True)
    if verify_completed_cache(job, input_root):
        print("[teacher] 全量缓存已完成，结束且未安装教师运行时喵", flush=True)
        return 0
    if spec.backend == "gpu":
        if os.environ.get("MOSS_TEACHER_GPU_RUNTIME") != "1":
            model_root = mounted_teacher_model(input_root)
            if spec.runtime_kernel:
                runtime_source = mounted_runtime_bundle(input_root)
            else:
                runtime_source = mounted_dataset(
                    input_root,
                    str(spec.runtime_cache),
                )
            _gpu_runtime_mount_and_restart(runtime_source, model_root)
            raise AssertionError("os.execve 没有替换进程喵")
        model_path = Path(os.environ["MOSS_TEACHER_MODEL_PATH"])
        print("[teacher] GPU runtime import 开始喵", flush=True)
        _gpu_runtime_fingerprint()
        print("[teacher] GPU runtime import 完成喵", flush=True)
        if config.get("gpu_preflight"):
            print(
                "[teacher] GPU 门禁通过，按配置在加载 9B 权重前退出喵",
                flush=True,
            )
            return 0

        def encoder_factory(
            max_length: int,
        ) -> Callable[[list[list[int]]], list[Features]]:
            """把自有模型缓存绑定进双 T4 BF16 前向工厂喵。"""
            print(
                f"[teacher] Transformers 双卡模型加载开始："
                f"max_length={max_length}喵",
                flush=True,
            )
            return create_transformers_gpu_encoder(
                max_length,
                model_path,
                batch_tokens=spec.gpu_batch_tokens,
            )
    else:
        if os.environ.get("MOSS_TEACHER_RUNTIME_VENV") != "1":
            _runtime_install_and_restart()
            raise AssertionError("os.execve 没有替换进程喵")
        _runtime_fingerprint()
        encoder_factory = create_vllm_encoder
    work_root = Path("/kaggle/tmp/moss-teacher-work")
    work_root.mkdir(parents=True, exist_ok=True)
    # 一片失败时仍保留现有已上传产物，下一版本会从已挂载分片继续喵。
    complete = run_feature_job(
        job,
        input_root,
        work_root,
        encoder_factory,
        _publish_dataset,
    )
    elapsed = (time.time() - started) / 60
    print(
        f"[teacher] 本会话结束：complete={complete}，用时 {elapsed:.1f} 分钟喵",
        flush=True,
    )
    return 0


def current_username() -> str:
    """读取当前 Kaggle CLI 登录账号，不写死任何用户名喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value(api.CONFIG_NAME_USER)
    if not user:
        raise RuntimeError("Kaggle CLI 没有用户名，请先登录喵")
    return str(user)


def _dataset_status(api, ref: str) -> tuple[str, int]:
    """读取数据集状态和当前版本号，供启动前校验喵。"""
    payload = json.loads(api.dataset_status(ref, format="json"))
    return str(payload["status"]).lower(), int(payload["current_version_number"])


def discover_owned_datasets(api, account: str, prefix: str) -> list[str]:
    """分页读取当前账号全部数据集并筛选指定前缀喵。"""
    refs: list[str] = []
    page_token = None
    while True:
        response = api.dataset_list_with_response(
            mine=True,
            page_size=200,
            page_token=page_token,
        )
        for item in response.datasets or []:
            ref = str(item.ref)
            owner, slug = ref.split("/", 1)
            if owner == account and slug.startswith(prefix):
                refs.append(ref)
        page_token = response.next_page_token or None
        if not page_token:
            break
    return sorted(set(refs))


def require_owned_dataset(
    api,
    account: str,
    slug: str,
    label: str,
) -> str:
    """定位一个固定版本且已有非零文件的自有缓存 Dataset喵。"""
    handle = f"{account}/{slug}"
    page_token = None
    while True:
        response = api.dataset_list_with_response(
            mine=True,
            search=slug,
            page_size=200,
            page_token=page_token,
        )
        for item in response.datasets or []:
            if str(item.ref) != handle:
                continue
            size = int(
                getattr(item, "total_bytes", None)
                or getattr(item, "totalBytes", 0)
            )
            version = int(
                getattr(item, "current_version_number", None)
                or getattr(item, "currentVersionNumber", 0)
            )
            if size <= 0 or version <= 0:
                raise RuntimeError(
                    f"{label} Dataset {handle} 尚未生成可用文件喵"
                )
            return f"{handle}/{version}"
        page_token = response.next_page_token or None
        if not page_token:
            break
    raise RuntimeError(
        f"缺少{label} Dataset {handle}；"
        "请先运行 kaggle_teacher_cache.py 喵"
    )


def require_owned_model(api, account: str) -> str:
    """确认账号自有私有教师 Model 存在并返回实例引用喵。"""
    model_ref = f"{account}/{GPU_MODEL_SLUG}"
    model = api.model_get(model_ref)
    for instance in model.instances or []:
        framework = str(getattr(instance, "framework", ""))
        slug = str(getattr(instance, "slug", ""))
        if "TRANSFORMERS" not in framework.upper() or slug != GPU_MODEL_INSTANCE:
            continue
        version = int(
            getattr(instance, "version_number", None)
            or getattr(instance, "versionNumber", 0)
        )
        if version <= 0:
            continue
        return (
            f"{model_ref}/{GPU_MODEL_FRAMEWORK}/"
            f"{GPU_MODEL_INSTANCE}/{version}"
        )
    raise RuntimeError(
        f"缺少教师私有 Model {model_ref}/"
        f"{GPU_MODEL_FRAMEWORK}/{GPU_MODEL_INSTANCE}喵"
    )


def validate_complete_registry(
    api,
    account: str,
    slug: str,
    parts: Sequence[str],
    done: str,
) -> int:
    """只查 Kaggle 文件清单，确认完成索引与连续分片文件齐全喵。"""
    part_pattern = re.compile(rf"^{re.escape(slug)}-p(\d{{4}})$")
    indices: list[int] = []
    for ref in parts:
        owner, part_slug = ref.split("/", 1)
        match = part_pattern.fullmatch(part_slug)
        if owner != account or match is None:
            raise ValueError(f"分片引用 {ref} 不属于当前完成集合喵")
        indices.append(int(match.group(1)))
        response = api.dataset_list_files(ref, page_size=200)
        names = {str(item.name) for item in (response.dataset_files or [])}
        missing = {"teacher.raw", "sink_sum.npy", "meta.json"} - names
        if missing:
            raise ValueError(f"分片 {ref} 缺少 {sorted(missing)}喵")
    indices.sort()
    if indices != list(range(1, len(parts) + 1)):
        raise ValueError(f"完成分片不是从 p0001 开始的连续序列：{indices}喵")
    done_response = api.dataset_list_files(done, page_size=200)
    done_names = {str(item.name) for item in (done_response.dataset_files or [])}
    missing_done = {"done.json", "sink.npy"} - done_names
    if missing_done:
        raise ValueError(f"完成索引 {done} 缺少 {sorted(missing_done)}喵")
    return len(parts)


def preflight_kernel_metadata(account: str, runtime_dataset: str) -> dict:
    """返回纯 CPU 运行时挂载预检 Kernel 元数据喵。

    输入:
        account: 当前 Kaggle 用户名喵。
        runtime_dataset: 只含 runtime.bin 的 Dataset handle喵。
    输出: Kaggle Kernel 元数据字典喵。
    预期:
        强制 CPU、关闭 GPU/TPU 与联网，只挂载目标 Dataset喵。
    """
    return {
        "id": f"{account}/moss-runtime-mount-preflight",
        "title": "MOSS Runtime Mount Preflight",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "docker_image_pinning_type": "latest",
        "dataset_sources": [runtime_dataset],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def gpu_preflight_kernel_metadata(
    account: str,
    runtime_cache: str,
    model_cache: str,
) -> dict:
    """返回双 T4 运行时门禁 Kernel 元数据喵。

    输入:
        account: 当前 Kaggle 用户名喵。
        runtime_cache: 钉死版本的 Runtime Dataset 引用喵。
        model_cache: 钉死版本的教师 Model 引用喵。
    输出: Kaggle Kernel 元数据字典喵。
    预期:
        只挂运行时与教师模型；跑完 BF16 与 causal_conv1d 对拍后在加载 9B
        权重前退出，不生成任何教师特征喵。
    """
    return {
        "id": f"{account}/moss-gpu-runtime-gate",
        "title": "MOSS GPU Runtime Gate",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": GPU_ACCELERATOR,
        "docker_image_pinning_type": "latest",
        "dataset_sources": [runtime_cache],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [model_cache],
    }


def kernel_metadata(
    account: str, spec: RunSpec, parts: Sequence[str], done: str | None = None
) -> dict:
    """生成 TPU/GPU 脚本内核元数据并自动挂载语料与续跑分片喵。"""
    sources = [spec.corpus_ref, *parts]
    if spec.runtime_cache:
        sources.append(spec.runtime_cache)
    if done:
        sources.append(done)
    model_sources = [spec.model_cache] if spec.model_cache else []
    kernel_sources = [spec.runtime_kernel] if spec.runtime_kernel else []
    return {
        "id": f"{account}/{spec.slug}",
        "title": (
            f"MOSS Teacher GPU V{spec.corpus_version}"
            if spec.backend == "gpu"
            else f"MOSS Teacher V{spec.corpus_version}"
        ),
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec.backend == "gpu",
        "enable_tpu": spec.backend == "tpu",
        "enable_internet": True,
        "machine_shape": GPU_ACCELERATOR if spec.backend == "gpu" else "TpuV5E8",
        "docker_image_pinning_type": "latest",
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": kernel_sources,
        "model_sources": model_sources,
    }


def stage_kernel(
    directory: Path, source: Path, metadata: dict, runtime_config: dict
) -> None:
    """把脚本与本次运行时配置写入临时目录，源文件本身不变喵。"""
    text = source.read_text(encoding="utf-8")
    marker = re.compile(r'^RUNTIME_CONFIG_JSON = "\{\}"$', re.MULTILINE)
    if len(marker.findall(text)) != 1:
        raise RuntimeError("教师脚本的运行配置占位符数量不对喵")
    embedded = json.dumps(
        json.dumps(runtime_config, ensure_ascii=False, separators=(",", ":")),
        ensure_ascii=False,
    )
    text = marker.sub(f"RUNTIME_CONFIG_JSON = {embedded}", text)
    helper_source = source.with_name("overlap.py")
    if helper_source.is_file():
        helper_marker = re.compile(r'^EMBEDDED_OVERLAP = ""$', re.MULTILINE)
        if len(helper_marker.findall(text)) != 1:
            raise RuntimeError("重叠源码占位符数量不对喵")
        helper_text = helper_source.read_text(encoding="utf-8")
        text = helper_marker.sub(
            lambda _match: "EMBEDDED_OVERLAP = "
            + json.dumps(helper_text, ensure_ascii=False),
            text,
        )
    (directory / "kaggle_teacher.py").write_text(text, encoding="utf-8")
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def launch(args: argparse.Namespace) -> int:
    """准备并推送 TPU 教师任务；完成数据集已存在时直接返回喵。"""
    from kaggle.api.kaggle_api_extended import KaggleApi

    if args.shard_gib <= 0:
        raise ValueError("--shard-gib 必须大于 0喵")
    if args.session_hours <= 0:
        raise ValueError("--session-hours 必须大于 0喵")
    api = KaggleApi()
    api.authenticate()
    account = current_username()
    if args.runtime_preflight:
        metadata = preflight_kernel_metadata(
            account,
            args.runtime_preflight,
        )
        runtime_config = {"runtime_preflight": True}
        with tempfile.TemporaryDirectory(prefix="moss-runtime-preflight-") as temporary:
            stage = Path(temporary)
            stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
            if args.dry_run:
                print(json.dumps(metadata, ensure_ascii=False, indent=2))
                return 0
            response = api.kernels_push(str(stage), timeout=str(3 * 3600), no_run=False)
        print(
            f"已推送 {account}/moss-runtime-mount-preflight "
            f"v{response.version_number}：{response.url}喵",
            flush=True,
        )
        return 0
    if args.overlap_gate:
        runtime_cache = require_owned_dataset(
            api,
            account,
            GPU_RUNTIME_CACHE_PREFIX,
            "GPU 运行时缓存",
        )
        model_cache = require_owned_model(api, account)
        gate_corpus = args.corpus or f"{account}/moss-corpus"
        if "/" not in gate_corpus:
            gate_corpus = f"{account}/{gate_corpus}"
        metadata = overlap_gate_kernel_metadata(
            account, runtime_cache, model_cache, gate_corpus
        )
        runtime_config = {
            "account": account,
            "overlap_gate": True,
            "corpus": gate_corpus,
            "runtime_cache": runtime_cache,
            "model_cache": model_cache,
        }
        with tempfile.TemporaryDirectory(prefix="moss-overlap-gate-") as temporary:
            stage = Path(temporary)
            stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
            if args.dry_run:
                print(json.dumps(metadata, ensure_ascii=False, indent=2))
                return 0
            response = api.kernels_push(
                str(stage),
                timeout=str(3600),
                acc=GPU_ACCELERATOR,
                no_run=False,
            )
        print(
            f"已推送 {account}/moss-overlap-gate "
            f"v{response.version_number}：{response.url}喵",
            flush=True,
        )
        return 0
    if args.batch_gate:
        runtime_cache = require_owned_dataset(
            api,
            account,
            GPU_RUNTIME_CACHE_PREFIX,
            "GPU 运行时缓存",
        )
        model_cache = require_owned_model(api, account)
        metadata = batch_gate_kernel_metadata(account, runtime_cache, model_cache)
        runtime_config = {
            "account": account,
            "batch_gate": True,
            "runtime_cache": runtime_cache,
            "model_cache": model_cache,
        }
        with tempfile.TemporaryDirectory(prefix="moss-batch-gate-") as temporary:
            stage = Path(temporary)
            stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
            if args.dry_run:
                print(json.dumps(metadata, ensure_ascii=False, indent=2))
                return 0
            response = api.kernels_push(
                str(stage),
                timeout=str(3600),
                acc=GPU_ACCELERATOR,
                no_run=False,
            )
        print(
            f"已推送 {account}/moss-batch-gate "
            f"v{response.version_number}：{response.url}喵",
            flush=True,
        )
        return 0
    if args.cpu_bench:
        runtime_cache = require_owned_dataset(
            api,
            account,
            GPU_RUNTIME_CACHE_PREFIX,
            "GPU 运行时缓存",
        )
        model_cache = require_owned_model(api, account)
        metadata = cpu_bench_kernel_metadata(account, runtime_cache, model_cache)
        runtime_config = {
            "account": account,
            "cpu_bench": True,
            "runtime_cache": runtime_cache,
            "model_cache": model_cache,
        }
        with tempfile.TemporaryDirectory(prefix="moss-cpu-bench-") as temporary:
            stage = Path(temporary)
            stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
            if args.dry_run:
                print(json.dumps(metadata, ensure_ascii=False, indent=2))
                return 0
            response = api.kernels_push(
                str(stage),
                timeout=str(3600),
                no_run=False,
            )
        print(
            f"已推送 {account}/moss-cpu-bench "
            f"v{response.version_number}：{response.url}喵",
            flush=True,
        )
        return 0
    if args.gpu_preflight:
        runtime_cache = require_owned_dataset(
            api,
            account,
            GPU_RUNTIME_CACHE_PREFIX,
            "GPU 运行时缓存",
        )
        model_cache = require_owned_model(api, account)
        metadata = gpu_preflight_kernel_metadata(
            account,
            runtime_cache,
            model_cache,
        )
        runtime_config = {
            "account": account,
            "corpus": f"{account}/moss-corpus",
            "corpus_version": 1,
            "shard_bytes": 1,
            "session_seconds": 1800,
            "completed_parts": [],
            "backend": "gpu",
            "gpu_batch_tokens": DEFAULT_GPU_BATCH_TOKENS,
            "runtime_cache": runtime_cache,
            "model_cache": model_cache,
            "gpu_preflight": True,
        }
        with tempfile.TemporaryDirectory(prefix="moss-gpu-gate-") as temporary:
            stage = Path(temporary)
            stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
            if args.dry_run:
                print(json.dumps(metadata, ensure_ascii=False, indent=2))
                return 0
            response = api.kernels_push(
                str(stage),
                timeout=str(1800),
                acc=GPU_ACCELERATOR,
                no_run=False,
            )
        print(
            f"已推送 {account}/moss-gpu-runtime-gate "
            f"v{response.version_number}：{response.url}喵",
            flush=True,
        )
        return 0
    corpus = args.corpus or f"{account}/moss-corpus"
    if "/" not in corpus:
        corpus = f"{account}/{corpus}"
    status, current_version = _dataset_status(api, corpus)
    if status != "ready":
        raise RuntimeError(f"语料 {corpus} 状态是 {status}，需要 ready喵")
    version = args.corpus_version or current_version
    backend = "gpu" if args.gpu else args.backend
    session_limit_hours = (
        KAGGLE_GPU_SESSION_HOURS
        if backend == "gpu"
        else KAGGLE_TPU_SESSION_HOURS
    )
    spec = RunSpec(
        corpus=corpus,
        corpus_version=version,
        shard_bytes=max(1, int(args.shard_gib * 1024**3)),
        session_seconds=min(
            int(session_limit_hours * 3600),
            max(600, int(args.session_hours * 3600)),
        ),
        backend=backend,
        gpu_batch_tokens=args.gpu_batch_tokens,
        runtime_kernel=args.runtime_kernel,
        shard_stride=args.shard_stride,
        shard_offset=args.shard_offset,
    )
    owned = discover_owned_datasets(api, account, spec.slug)
    done = next((ref for ref in owned if ref == f"{account}/{spec.slug}-done"), None)
    parts = [ref for ref in owned if re.fullmatch(rf".*-p\d{{4}}", ref.split("/", 1)[1])]
    for part in parts:
        part_status, _ = _dataset_status(api, part)
        if part_status != "ready":
            raise RuntimeError(
                f"续跑分片 {part} 当前是 {part_status}，等它 ready 后重跑即可喵"
            )
    if done:
        done_status, _ = _dataset_status(api, done)
        if done_status != "ready":
            raise RuntimeError(f"完成数据集 {done} 当前是 {done_status}喵")
        count = validate_complete_registry(api, account, spec.slug, parts, done)
        print(
            f"教师缓存已经完成：{done}，{count} 片文件清单齐全，"
            f"本次不启动 {spec.backend.upper()}喵"
        )
        return 0
    if backend == "gpu":
        runtime_cache = (
            None
            if args.runtime_kernel
            else require_owned_dataset(
                api,
                account,
                GPU_RUNTIME_CACHE_PREFIX,
                "GPU 运行时缓存",
            )
        )
        model_cache = require_owned_model(api, account)
        spec = RunSpec(
            corpus=spec.corpus,
            corpus_version=spec.corpus_version,
            shard_bytes=spec.shard_bytes,
            session_seconds=spec.session_seconds,
            backend=spec.backend,
            gpu_batch_tokens=spec.gpu_batch_tokens,
            runtime_cache=runtime_cache,
            model_cache=model_cache,
            runtime_kernel=args.runtime_kernel,
            shard_stride=spec.shard_stride,
            shard_offset=spec.shard_offset,
        )
    metadata = kernel_metadata(account, spec, parts, done)
    runtime_config = {
        "account": account,
        "corpus": corpus,
        "corpus_version": version,
        "shard_bytes": spec.shard_bytes,
        "session_seconds": spec.session_seconds,
        "completed_parts": parts,
        "backend": spec.backend,
        "gpu_batch_tokens": spec.gpu_batch_tokens,
        "runtime_cache": spec.runtime_cache,
        "model_cache": spec.model_cache,
        "runtime_kernel": spec.runtime_kernel,
        "shard_stride": spec.shard_stride,
        "shard_offset": spec.shard_offset,
    }
    # 平台硬上限：GPU 12 小时、TPU 9 小时喵。
    # 输入: spec.backend 已定；输出: 推送给 Kaggle 的最大运行秒数喵。
    # 预期: 超过平台上限会被平台在边界处直接杀掉，因此这里按后端分别取上限喵。
    platform_limit_hours = (
        KAGGLE_GPU_SESSION_HOURS
        if spec.backend == "gpu"
        else KAGGLE_TPU_SESSION_HOURS
    )
    timeout = min(int(args.session_hours * 3600), int(platform_limit_hours * 3600))
    with tempfile.TemporaryDirectory(prefix="moss-teacher-kernel-") as temporary:
        stage = Path(temporary)
        stage_kernel(stage, Path(__file__).resolve(), metadata, runtime_config)
        if args.dry_run:
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
            print(f"已挂载分片：{len(parts)}；运行配置已生成喵")
            return 0
        response = api.kernels_push(
            str(stage),
            timeout=str(timeout),
            acc=GPU_ACCELERATOR if spec.backend == "gpu" else "TpuV5E8",
            no_run=False,
        )
    invalid = getattr(response, "invalidDatasetSources", None)
    if invalid:
        raise RuntimeError(f"Kaggle 拒绝挂载数据集：{invalid}喵")
    print(
        f"已推送 {account}/{spec.slug} v{response.version_number}：{response.url}喵",
        flush=True,
    )
    print(
        f"本次自动挂载语料和 {len(parts)} 个已完成分片，"
        f"{spec.backend.upper()} 会在后台继续喵",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造本地一键启动器参数；默认使用当前账号的 moss-corpus 最新版本喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", help="语料数据集 handle，默认 <当前账号>/moss-corpus")
    parser.add_argument("--corpus-version", type=int, help="固定语料版本，默认当前版本")
    parser.add_argument("--shard-gib", type=float, default=DEFAULT_SHARD_GIB)
    parser.add_argument("--session-hours", type=float, default=DEFAULT_SESSION_HOURS)
    parser.add_argument("--backend", choices=("tpu", "gpu"), default="tpu")
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="等价于 --backend gpu，使用 Kaggle T4 x2 喵",
    )
    parser.add_argument(
        "--gpu-batch-tokens",
        type=int,
        default=DEFAULT_GPU_BATCH_TOKENS,
        help="GPU 单次前向的全局 token 预算喵",
    )
    parser.add_argument(
        "--shard-stride",
        type=int,
        default=1,
        help="本会话负责的分片跨度，多个会话按跨度切分片喵",
    )
    parser.add_argument(
        "--shard-offset",
        type=int,
        default=0,
        help="本会话在跨度内的偏移喵",
    )
    parser.add_argument("--runtime-kernel",
        help=(
            "缓存构建器输出的单文件 runtime Kernel，"
            "格式 <owner>/<kernel>/<version>"
        ),
    )
    parser.add_argument(
        "--runtime-preflight",
        metavar="DATASET",
        help=(
            "只挂载该 Dataset 的 runtime.bin 做纯 CPU 解压与指纹预检，"
            "不启动 GPU喵"
        ),
    )
    parser.add_argument(
        "--gpu-preflight",
        action="store_true",
        help=(
            "双 T4 上只跑运行时指纹、双卡与 causal_conv1d BF16 对拍，"
            "加载 9B 权重前退出喵"
        ),
    )
    parser.add_argument(
        "--cpu-bench",
        action="store_true",
        help="纯 CPU 会话上量 9B 文本主干的单会话 token/s喵",
    )
    parser.add_argument(
        "--batch-gate",
        action="store_true",
        help="双 T4 上比较 8,192 与 12,288 批形状的吞吐与一致性喵",
    )
    parser.add_argument(
        "--overlap-gate",
        action="store_true",
        help="双 T4 上比较串行与两段重叠的吞吐与一致性喵",
    )
    parser.add_argument("--dry-run", action="store_true", help="只显示生成元数据，不推送")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """区分本地一键推送和 Kaggle 内运行时入口喵。"""
    arguments = list(argv if argv is not None else sys.argv[1:])
    if "--runtime" in arguments or RUNTIME_CONFIG_JSON != "{}":
        return runtime_main()
    return launch(build_parser().parse_args(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
