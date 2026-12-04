"""读取 Kaggle 分片教师缓存，并把任意 prompt 切成顺序稳定的目标特征喵。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np

TEACHER_FORMAT = "potatoforge_moss_teacher_cache_v2"
TEACHER_DTYPE = "bfloat16"
TEACHER_DTYPE_STORAGE = "uint16_little_endian_bfloat16"


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    """分块哈希文件，避免把 226 MB 语料一次性物化成额外字节串喵。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _resolve_dataset(root: Path, handle: str) -> Path:
    """在 Kaggle 新旧挂载布局和直接分片目录中定位数据集喵。"""
    direct = Path(handle)
    if direct.is_dir():
        return direct
    parts = handle.split("/")
    if len(parts) < 2:
        raise ValueError(f"数据集引用 {handle} 缺少 owner/slug喵")
    owner, slug = parts[:2]
    candidates = (root / slug, root / "datasets" / owner / slug)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    matches = [path for path in root.rglob(slug) if path.is_dir()]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"找不到挂载的数据集 {handle}喵")


@dataclass(frozen=True)
class PromptLocation:
    """描述一条 prompt 在某个分片 raw 中的位置喵。"""

    part_index: int
    start_token: int
    length: int


class TeacherShardCache:
    """经过 done、meta、指纹和字节数校验的教师分片缓存喵。

    输入是 Kaggle 输入根与 prompts.jsonl。
    输出可按任意 prompt 下标读取 BF16 目标并展开成 FP32，逐条可选丢弃 token 0 sink。
    预期是全局 prompt 顺序与 done 索引完全一致，任何错位在选择拟合前失败喵。
    """

    def __init__(
        self,
        *,
        prompt_ids: list[str],
        lengths: np.ndarray,
        sink: np.ndarray,
        d_out: int,
        corpus_fingerprint: str,
        locations: list[PromptLocation],
        raw_files: list[BinaryIO],
    ) -> None:
        """保存已打开的分片文件与只读索引喵。"""
        self.prompt_ids = prompt_ids
        self.lengths = lengths
        self.sink = sink
        self.d_out = d_out
        self.corpus_fingerprint = corpus_fingerprint
        self._locations = locations
        self._raw_files = raw_files

    @classmethod
    def open(cls, input_root: Path, prompts_path: Path) -> "TeacherShardCache":
        """校验并打开唯一完成缓存与全部分片喵。"""
        input_root = Path(input_root)
        prompts_path = Path(prompts_path)
        done_dirs = sorted({path.parent for path in input_root.rglob("done.json")})
        if len(done_dirs) != 1:
            raise FileNotFoundError(
                f"预期挂载一个教师 done 数据集，实际找到 {len(done_dirs)} 个喵"
            )
        done_dir = done_dirs[0]
        try:
            done = json.loads((done_dir / "done.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"{done_dir} 的 done.json 无法读取喵") from error
        if done.get("format") != TEACHER_FORMAT or done.get("complete") is not True:
            raise ValueError(f"{done_dir} 不是完整的教师缓存喵")

        prompt_rows = [
            json.loads(line)
            for line in prompts_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        prompt_ids = [str(row["id"]) for row in prompt_rows]
        lengths = np.asarray([int(row["n_tokens"]) for row in prompt_rows], dtype=np.int64)
        fingerprint = _sha256_file(prompts_path)
        if done.get("corpus_fingerprint") != fingerprint:
            raise ValueError(f"{done_dir} 的完成索引指纹与 prompts.jsonl 不一致喵")
        if int(done.get("n_prompts", -1)) != len(prompt_rows):
            raise ValueError(f"{done_dir} 的 n_prompts 与 prompts.jsonl 不一致喵")
        if int(done.get("n_tokens", -1)) != int(lengths.sum()):
            raise ValueError(f"{done_dir} 的 n_tokens 与 prompts.jsonl 不一致喵")

        d_out = int(done.get("hidden_size", -1))
        if d_out <= 0 or done.get("dtype") != TEACHER_DTYPE:
            raise ValueError(
                f"{done_dir} 的 hidden_size/dtype 不合法，必须使用 bfloat16喵"
            )
        if done.get("dtype_storage") != TEACHER_DTYPE_STORAGE:
            raise ValueError(f"{done_dir} 的 BF16 存储格式不受支持喵")
        sink = np.load(done_dir / "sink.npy", allow_pickle=False)
        if sink.shape != (d_out,) or sink.dtype != np.float32:
            raise ValueError(f"{done_dir}/sink.npy 形状或 dtype 不对喵")
        if not np.isfinite(sink).all():
            raise ValueError(f"{done_dir}/sink.npy 含非有限值喵")

        locations: list[PromptLocation] = []
        raw_files: list[BinaryIO] = []
        try:
            parts = done.get("parts") or []
            expected_start = 0
            for expected_index, part in enumerate(parts, 1):
                if int(part.get("shard_index", -1)) != expected_index:
                    raise ValueError(f"done 分片序号在 {expected_index} 处不连续喵")
                start = int(part["row_start"])
                stop = int(part["row_stop"])
                if start != expected_start or stop <= start:
                    raise ValueError(f"done 分片 {expected_index} 的行区间不连续喵")
                directory = _resolve_dataset(input_root, str(part["dataset"]))
                meta = json.loads(
                    (directory / "meta.json").read_text(encoding="utf-8")
                )
                if meta.get("corpus_fingerprint") != fingerprint:
                    raise ValueError(f"{directory} 的语料指纹不一致喵")
                if int(meta.get("shard_index", -1)) != expected_index:
                    raise ValueError(f"{directory} 的分片序号不一致喵")
                if int(meta.get("row_start", -1)) != start:
                    raise ValueError(f"{directory} 的起始行不一致喵")
                if int(meta.get("row_stop", -1)) != stop:
                    raise ValueError(f"{directory} 的结束行不一致喵")
                if meta.get("prompt_ids") != prompt_ids[start:stop]:
                    raise ValueError(f"{directory} 的 prompt_ids 顺序不一致喵")
                if meta.get("lengths") != lengths[start:stop].tolist():
                    raise ValueError(f"{directory} 的 lengths 顺序不一致喵")
                if int(meta.get("hidden_size", -1)) != d_out:
                    raise ValueError(f"{directory} 的 hidden_size 不一致喵")
                if meta.get("dtype") != TEACHER_DTYPE:
                    raise ValueError(f"{directory} 的教师 dtype 必须是 bfloat16喵")
                if meta.get("dtype_storage") != TEACHER_DTYPE_STORAGE:
                    raise ValueError(f"{directory} 的 BF16 存储格式不一致喵")
                token_count = int(lengths[start:stop].sum())
                if int(meta.get("n_tokens", -1)) != token_count:
                    raise ValueError(f"{directory} 的 n_tokens 不一致喵")
                raw_path = directory / "teacher.raw"
                expected_bytes = token_count * d_out * 2
                if not raw_path.is_file() or raw_path.stat().st_size != expected_bytes:
                    actual = raw_path.stat().st_size if raw_path.exists() else 0
                    raise ValueError(
                        f"{raw_path} 有 {actual} 字节，预期 {expected_bytes}喵"
                    )
                location_start = 0
                for length in lengths[start:stop].tolist():
                    locations.append(
                        PromptLocation(expected_index - 1, location_start, int(length))
                    )
                    location_start += int(length)
                raw_files.append(raw_path.open("rb"))
                expected_start = stop
            if expected_start != len(prompt_rows):
                raise ValueError("done 分片没有覆盖全部 prompts喵")
        except BaseException:
            for handle in raw_files:
                handle.close()
            raise
        return cls(
            prompt_ids=prompt_ids,
            lengths=lengths,
            sink=sink,
            d_out=d_out,
            corpus_fingerprint=fingerprint,
            locations=locations,
            raw_files=raw_files,
        )

    @property
    def n_prompts(self) -> int:
        """返回 prompt 数喵。"""
        return len(self.prompt_ids)

    @property
    def n_tokens(self) -> int:
        """返回包含 sink 的全部 token 数喵。"""
        return int(self.lengths.sum())

    def read_prompts(
        self, prompt_indices: Sequence[int] | np.ndarray, drop_first: bool = False
    ) -> np.ndarray:
        """按请求顺序读取多条 prompt，并逐条可选丢弃 token 0喵。"""
        valid_lengths: list[int] = []
        for value in prompt_indices:
            index = int(value)
            if not 0 <= index < self.n_prompts:
                raise IndexError(f"prompt 下标 {index} 越界喵")
            keep = int(self.lengths[index]) - (1 if drop_first else 0)
            valid_lengths.append(max(0, keep))
        output = np.empty((sum(valid_lengths), self.d_out), dtype=np.float32)
        written = 0
        stride = self.d_out * 2
        for value, keep in zip(prompt_indices, valid_lengths):
            index = int(value)
            if keep == 0:
                continue
            location = self._locations[index]
            offset = location.start_token + (1 if drop_first else 0)
            handle = self._raw_files[location.part_index]
            handle.seek(offset * stride)
            raw = handle.read(keep * stride)
            if len(raw) != keep * stride:
                raise ValueError(f"prompt {self.prompt_ids[index]} 读取越界喵")
            bits = np.frombuffer(raw, dtype="<u2")
            output[written : written + keep] = (
                bits.astype(np.uint32) << np.uint32(16)
            ).view("<f4").reshape(keep, self.d_out)
            written += keep
        return output

    def close(self) -> None:
        """关闭全部分片文件，重复调用保持幂等喵。"""
        for handle in self._raw_files:
            handle.close()
        self._raw_files.clear()

    def __enter__(self) -> "TeacherShardCache":
        """支持 `with TeacherShardCache.open(...)`喵。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """退出上下文时关闭分片喵。"""
        self.close()
