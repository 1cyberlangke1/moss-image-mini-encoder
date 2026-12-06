"""从 HuggingFace MOSS 原始分片按字节范围提取 text_embedder喵。

输入:
    `OpenMOSS-Team/MOSS-Image-SFT` 的 transformer 分片索引与三个 bf16 分片，
    以及官方 `transformer/pipeline_moss_image.py`。
输出:
    `<output-dir>/pipeline_moss_image.py`、`<output-dir>/transformer/config.json`、
    `<output-dir>/transformer/model.safetensors`（只含 `text_embedder.*`）。
预期:
    只下载 479 MB 左右的 text_embedder 张量，不落整个 10 GB DiT；
    配置由张量形状反推，避免硬编码维度喵。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import save_file

TEXT_PREFIX = "text_embedder."
DEFAULT_MODEL_REPO = "OpenMOSS-Team/MOSS-Image-SFT"
DEFAULT_INDEX_FILE = "transformer/diffusion_pytorch_model.safetensors.index.json"
DEFAULT_CODE_FILE = "transformer/pipeline_moss_image.py"
CODE_MARKER = "class _TextProjection"


def huggingface_url(repo: str, file: str, revision: str = "main") -> str:
    """拼出 HuggingFace 单文件下载地址喵。"""
    return f"https://huggingface.co/{repo}/resolve/{revision}/{file}"


def _auth_headers(token: str | None) -> dict[str, str]:
    """有 token 时带上 Bearer 头喵。"""
    return {"Authorization": f"Bearer {token}"} if token else {}


def _range_get(
    session, url: str, start: int, end: int, headers: Mapping[str, str]
) -> bytes:
    """读取闭区间字节范围，长度不符直接失败喵。"""
    response = session.get(
        url,
        headers={**headers, "Range": f"bytes={start}-{end}"},
        timeout=120,
    )
    response.raise_for_status()
    payload = response.content
    if len(payload) != end - start + 1:
        raise ValueError(
            f"范围 {start}-{end} 返回 {len(payload)} 字节，预期 {end - start + 1}喵"
        )
    return payload


def read_safetensors_header(
    session, url: str, headers: Mapping[str, str] | None = None
):
    """读取 safetensors 头，返回 (header, 数据区起始偏移)喵。"""
    headers = dict(headers or {})
    length_bytes = _range_get(session, url, 0, 7, headers)
    header_length = struct.unpack("<Q", length_bytes)[0]
    if not 0 < header_length < 1 << 30:
        raise ValueError(f"头长度 {header_length} 不合理喵")
    header = json.loads(_range_get(session, url, 8, 8 + header_length - 1, headers))
    return header, 8 + header_length


def read_weight_index(
    session, url: str, headers: Mapping[str, str] | None = None
) -> dict[str, str]:
    """读取分片索引，返回 `张量名 -> 分片文件名`喵。"""
    response = session.get(url, headers=dict(headers or {}), timeout=120)
    response.raise_for_status()
    payload = response.json()
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{url} 缺少非空 weight_map喵")
    return {str(key): str(value) for key, value in weight_map.items()}


def resolve_shard_paths(
    weight_map: Mapping[str, str], index_file: str
) -> dict[str, str]:
    """把索引里的裸分片名补成仓库内完整路径喵。

    输入:
        weight_map: `张量名 -> 分片名`。
        index_file: 索引在仓库里的路径，例如 `transformer/xxx.index.json`。
    输出:
        分片名已补上索引所在目录；带 `/` 的值原样保留喵。
    """
    prefix = index_file.rsplit("/", 1)[0] if "/" in index_file else ""
    if not prefix:
        return {str(key): str(value) for key, value in weight_map.items()}
    return {
        str(key): (
            str(value) if "/" in str(value) else f"{prefix}/{value}"
        )
        for key, value in weight_map.items()
    }


def select_prefixed_tensors(
    header: Mapping[str, Mapping], prefix: str = TEXT_PREFIX
) -> list[dict]:
    """选出指定前缀的张量，按数据偏移排序喵。"""
    rows: list[dict] = []
    for name, info in header.items():
        if name == "__metadata__" or not name.startswith(prefix):
            continue
        start, stop = info["data_offsets"]
        rows.append(
            {
                "name": name,
                "dtype": info["dtype"],
                "shape": [int(value) for value in info["shape"]],
                "start": int(start),
                "stop": int(stop),
            }
        )
    if not rows:
        raise ValueError(f"头里没有 {prefix} 张量喵")
    return sorted(rows, key=lambda row: row["start"])


def required_shards(weight_map: Mapping[str, str], prefix: str = TEXT_PREFIX) -> list[str]:
    """从索引里找出包含目标前缀的分片，升序去重喵。"""
    shards = {
        shard for name, shard in weight_map.items() if name.startswith(prefix)
    }
    if not shards:
        raise ValueError(f"索引里没有 {prefix} 张量喵")
    return sorted(shards)


def collect_shard_tensors(
    headers: Mapping[str, Mapping], prefix: str = TEXT_PREFIX
) -> list[dict]:
    """跨分片收集目标张量，并记录所属分片喵。"""
    rows: list[dict] = []
    for shard, header in headers.items():
        for row in select_prefixed_tensors(header, prefix):
            row["shard"] = shard
            rows.append(row)
    if not rows:
        raise ValueError(f"分片头里没有 {prefix} 张量喵")
    return rows


def derive_config(rows: Sequence[Mapping]) -> dict:
    """从 text_embedder 张量形状反推投影配置喵。"""
    by_name = {row["name"]: row for row in rows}
    proj = by_name[f"{TEXT_PREFIX}proj.weight"]["shape"]
    dim, text_dim = int(proj[0]), int(proj[1])
    ffn_dim = int(by_name[f"{TEXT_PREFIX}blocks.0.ffn_up.weight"]["shape"][0])
    head_dim = int(by_name[f"{TEXT_PREFIX}blocks.0.q_norm.weight"]["shape"][0])
    if head_dim <= 0 or dim % head_dim != 0:
        raise ValueError(f"dim={dim} 不能整除 head_dim={head_dim}喵")
    return {
        "text_dim": text_dim,
        "dim": dim,
        "ffn_dim": ffn_dim,
        "num_heads": dim // head_dim,
    }


def tensor_from_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> torch.Tensor:
    """把原始字节还原成指定形状的 torch 张量喵。"""
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").copy()
        tensor = torch.from_numpy(bits).view(torch.bfloat16)
    elif dtype == "F16":
        tensor = torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy())
    elif dtype == "F32":
        tensor = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
    else:
        raise ValueError(f"不支持的 dtype {dtype}喵")
    expected = int(np.prod(shape))
    if tensor.numel() != expected:
        raise ValueError(
            f"字节数 {tensor.numel()} 与形状 {tuple(shape)} 不符喵"
        )
    return tensor.reshape(tuple(int(value) for value in shape)).contiguous()


def download_prefixed_tensors(
    session,
    repo: str,
    rows: Sequence[Mapping],
    revision: str,
    output_path: Path,
    headers: Mapping[str, str] | None = None,
) -> int:
    """按分片逐张量下载并写成 safetensors，返回总字节数喵。"""
    headers = dict(headers or {})
    by_shard: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        by_shard[str(row["shard"])].append(row)
    tensors: dict[str, torch.Tensor] = {}
    total = 0
    for shard in sorted(by_shard):
        url = huggingface_url(repo, shard, revision)
        _, data_start = read_safetensors_header(session, url, headers)
        for row in by_shard[shard]:
            start = data_start + int(row["start"])
            stop = data_start + int(row["stop"]) - 1
            raw = _range_get(session, url, start, stop, headers)
            tensors[row["name"]] = tensor_from_bytes(raw, row["dtype"], row["shape"])
            total += len(raw)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path))
    return total


def fetch_pipeline_code(session, url: str, output_path: Path, headers=None) -> int:
    """下载并校验 MOSS pipeline 源码喵。"""
    response = session.get(url, headers=dict(headers or {}), timeout=120)
    response.raise_for_status()
    text = response.text
    if CODE_MARKER not in text:
        raise ValueError(f"{url} 里找不到 {CODE_MARKER}喵")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return len(text)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("moss_text_embedder"))
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--index-file", default=DEFAULT_INDEX_FILE)
    parser.add_argument("--code-file", default=DEFAULT_CODE_FILE)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """下载源码、提取 text_embedder 并写配置喵。"""
    import requests

    args = _parse_args(argv)
    session = requests.Session()
    headers = _auth_headers(args.token)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_url = huggingface_url(args.model_repo, args.index_file, args.revision)
    weight_map = resolve_shard_paths(
        read_weight_index(session, index_url, headers), args.index_file
    )
    shards = required_shards(weight_map)
    shard_headers: dict[str, Mapping] = {}
    for shard in shards:
        url = huggingface_url(args.model_repo, shard, args.revision)
        shard_headers[shard], _ = read_safetensors_header(session, url, headers)
    rows = collect_shard_tensors(shard_headers)
    config = derive_config(rows)
    code_url = huggingface_url(args.model_repo, args.code_file, args.revision)
    code_bytes = fetch_pipeline_code(
        session, code_url, output_dir / "pipeline_moss_image.py", headers
    )
    transformer = output_dir / "transformer"
    transformer.mkdir(parents=True, exist_ok=True)
    (transformer / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total = download_prefixed_tensors(
        session,
        args.model_repo,
        rows,
        args.revision,
        transformer / "model.safetensors",
        headers,
    )
    print(
        f"[moss] shards={shards} config={config} tensors={len(rows)} "
        f"bytes={total:,} code={code_bytes:,} -> {output_dir}喵",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
