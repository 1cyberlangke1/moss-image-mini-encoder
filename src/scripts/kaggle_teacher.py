"""在 Kaggle TPU v5e-8 上提取 Qwen3.5-9B 教师特征，并支持一键推送。

输入: Kaggle 自动挂载的 prompts.jsonl，以及官方 BF16 Qwen/Qwen3.5-9B。
输出: 若干独立 Kaggle 数据集，每片含 teacher.raw、sink_sum.npy 和忠实的 meta.json，
      全部分片完成后另有一个 done 数据集。
预期: 本地启动只查询 Kaggle 元数据；TPU 运行时逐片处理并上传，每个分片可独立恢复，
      检测到完整 done 数据集时立即退出，不下载、不加载教师模型喵。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
HIDDEN_SIZE = 4096
MAX_TEXT_TOKENS = 4096
CACHE_FORMAT = "potatoforge_moss_teacher_cache_v1"
KERNEL_SLUG_PREFIX = "moss-teacher"
VLLM_TPU_VERSION = "0.28.0"
KAGGLEHUB_VERSION = "1.0.3"
DEFAULT_SHARD_GIB = 15
DEFAULT_SESSION_HOURS = 8.25

# 启动器只替换这一行，源文件始终保持零账号、零路径硬编码喵。
RUNTIME_CONFIG_JSON = "{}"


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

    @property
    def corpus_ref(self) -> str:
        """返回固定版本的数据集引用，防止同名新版本悄悄换语料喵。"""
        return f"{self.corpus}/{self.corpus_version}"

    @property
    def slug(self) -> str:
        """返回教师产物 slug，版本包含在名字里，避免跨语料误用喵。"""
        return f"{KERNEL_SLUG_PREFIX}-v{self.corpus_version}"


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
    预期: hidden 稍后按 FP16 落盘，sink 在求和前保持浮点精度喵。
    """

    hidden: np.ndarray
    sink: np.ndarray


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
        meta.get("dtype") == "float16",
        meta.get("raw_includes_sink") is True,
        meta.get("sink_excluded_from_fit") is True,
        meta.get("feature_order") == "corpus_row_order_then_token_order",
        meta.get("model") == MODEL_ID,
        meta.get("model_revision") == MODEL_REVISION,
        meta.get("tokenizer_sha256") == TOKENIZER_SHA256,
    )
    return all(checks)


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

    输入: 输出目录、全量行、分片、分词器和 TPU 前向回调。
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
    try:
        with raw_path.open("wb") as raw:
            for chunk_rows, chunk_ids in chunks:
                features = encode(chunk_ids)
                if len(features) != len(chunk_rows):
                    raise RuntimeError(
                        f"教师返回 {len(features)} 行，输入 {len(chunk_rows)} 行喵"
                    )
                expected_tokens = sum(row.n_tokens for row in chunk_rows)
                hidden_parts: list[np.ndarray] = []
                for feature, row in zip(features, chunk_rows):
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
                    hidden_parts.append(np.asarray(hidden, dtype="<f2"))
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
            "dtype": "float16",
            "raw_includes_sink": True,
            "sink_excluded_from_fit": True,
            "feature_order": "corpus_row_order_then_token_order",
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "max_text_tokens": MAX_TEXT_TOKENS,
            "tensor_parallel_size": tensor_parallel_size,
            "frontend": "tpu-inference",
            "frontend_version": VLLM_TPU_VERSION,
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
        "dtype": "float16",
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
    missing: list[Shard] = []
    for shard in shards:
        handle = _part_handle(job, shard)
        if handle in completed:
            directory = mounted_dataset(input_root, handle)
            sink_sum += validate_shard(directory, rows, shard, job.spec, fingerprint)
            print(f"[teacher] 复用 {handle}喵", flush=True)
        else:
            missing.append(shard)
    if not missing:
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
    for position, shard in enumerate(missing):
        if encode is not None and time.monotonic() >= deadline:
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
        write_shard(
            target,
            rows,
            shard,
            job.spec,
            fingerprint,
            tokenize,
            encode,
            batch_tokens=32768,
            tensor_parallel_size=8,
        )
        sink_sum += validate_shard(target, rows, shard, job.spec, fingerprint)
        publish(handle, target)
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
    """从固定 revision 只取 tokenizer.json，并校验构建语料时的 SHA256喵。"""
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
        """执行一次教师前向，按提示词顺序返回 FP16 隐状态与 FP32 sink喵。"""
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
                    hidden=hidden.astype(np.float16, copy=False),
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


def _publish_dataset(handle: str, directory: Path) -> None:
    """上传一个只含教师缓存文件的私有 Kaggle 数据集版本喵。"""
    import kagglehub

    kagglehub.dataset_upload(
        handle,
        str(directory),
        version_notes=f"{CACHE_FORMAT}: {directory.name}",
    )


def runtime_main() -> int:
    """解析启动器写入的运行配置并恢复教师缓存任务喵。"""
    config = json.loads(RUNTIME_CONFIG_JSON)
    if not config:
        raise RuntimeError("运行配置为空，请用本地启动器推送脚本喵")
    started = time.time()
    spec = RunSpec(
        corpus=str(config["corpus"]),
        corpus_version=int(config["corpus_version"]),
        shard_bytes=int(config["shard_bytes"]),
        session_seconds=int(config["session_seconds"]),
    )
    job = Job(spec, str(config["account"]), tuple(config.get("completed_parts", [])))
    input_root = Path("/kaggle/input")
    if verify_completed_cache(job, input_root):
        print("[teacher] 全量缓存已完成，结束且未安装教师运行时喵", flush=True)
        return 0
    if os.environ.get("MOSS_TEACHER_RUNTIME_VENV") != "1":
        _runtime_install_and_restart()
        raise AssertionError("os.execve 没有替换进程喵")
    _runtime_fingerprint()
    work_root = Path("/kaggle/tmp/moss-teacher-work")
    work_root.mkdir(parents=True, exist_ok=True)
    # 一片失败时仍保留现有已上传产物，下一版本会从已挂载分片继续喵。
    complete = run_feature_job(
        job,
        input_root,
        work_root,
        create_vllm_encoder,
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


def kernel_metadata(
    account: str, spec: RunSpec, parts: Sequence[str], done: str | None = None
) -> dict:
    """生成 TPU v5e-8 脚本内核元数据并自动挂载语料与续跑分片喵。"""
    sources = [spec.corpus_ref, *parts]
    if done:
        sources.append(done)
    return {
        "id": f"{account}/{spec.slug}",
        "title": f"MOSS Teacher V{spec.corpus_version}",
        "code_file": "kaggle_teacher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": True,
        "machine_shape": "TpuV5E8",
        "docker_image_pinning_type": "latest",
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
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
    corpus = args.corpus or f"{account}/moss-corpus"
    if "/" not in corpus:
        corpus = f"{account}/{corpus}"
    status, current_version = _dataset_status(api, corpus)
    if status != "ready":
        raise RuntimeError(f"语料 {corpus} 状态是 {status}，需要 ready喵")
    version = args.corpus_version or current_version
    spec = RunSpec(
        corpus=corpus,
        corpus_version=version,
        shard_bytes=max(1, int(args.shard_gib * 1024**3)),
        session_seconds=min(9 * 3600, max(600, int(args.session_hours * 3600))),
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
            f"教师缓存已经完成：{done}，{count} 片文件清单齐全，本次不启动 TPU喵"
        )
        return 0
    metadata = kernel_metadata(account, spec, parts, done)
    runtime_config = {
        "account": account,
        "corpus": corpus,
        "corpus_version": version,
        "shard_bytes": spec.shard_bytes,
        "session_seconds": spec.session_seconds,
        "completed_parts": parts,
    }
    timeout = min(int(args.session_hours * 3600), 9 * 3600)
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
            acc="TpuV5E8",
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
        f"本次自动挂载语料和 {len(parts)} 个已完成分片，TPU 会在后台继续喵",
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
    parser.add_argument("--dry-run", action="store_true", help="只显示生成元数据，不推送")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """区分本地一键推送和 Kaggle 内运行时入口喵。"""
    if "--runtime" in (argv if argv is not None else sys.argv[1:]):
        return runtime_main()
    return launch(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
