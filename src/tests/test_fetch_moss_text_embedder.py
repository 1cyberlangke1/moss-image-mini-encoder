"""MOSS text_embedder 取件的纯逻辑测试喵。"""

from __future__ import annotations

import numpy as np
import pytest
import torch


def _header() -> dict:
    """构造只含必要键的 safetensors 头喵。"""
    return {
        "__metadata__": {"format": "pt"},
        "text_embedder.proj.weight": {
            "dtype": "BF16",
            "shape": [3072, 4096],
            "data_offsets": [0, 25165824],
        },
        "text_embedder.blocks.0.ffn_up.weight": {
            "dtype": "BF16",
            "shape": [8192, 3072],
            "data_offsets": [25165824, 75497472],
        },
        "text_embedder.blocks.0.q_norm.weight": {
            "dtype": "BF16",
            "shape": [128],
            "data_offsets": [75497472, 75500288],
        },
        "layers.0.weight": {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [75500288, 75500290],
        },
    }


def test_select_prefixed_tensors_filters_and_sorts() -> None:
    """只保留 text_embedder 前缀，并按偏移排序喵。"""
    from scripts.fetch_moss_text_embedder import select_prefixed_tensors

    rows = select_prefixed_tensors(_header())
    assert [row["name"] for row in rows] == [
        "text_embedder.proj.weight",
        "text_embedder.blocks.0.ffn_up.weight",
        "text_embedder.blocks.0.q_norm.weight",
    ]
    assert rows[0]["start"] == 0
    assert rows[-1]["stop"] == 75500288


def test_select_prefixed_tensors_rejects_empty() -> None:
    """没有目标前缀时必须失败，不能静默写空文件喵。"""
    from scripts.fetch_moss_text_embedder import select_prefixed_tensors

    with pytest.raises(ValueError, match="text_embedder"):
        select_prefixed_tensors({"other.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})


def test_derive_config_from_shapes() -> None:
    """维度必须从张量形状反推，得到 4096/3072/8192/24喵。"""
    from scripts.fetch_moss_text_embedder import derive_config, select_prefixed_tensors

    config = derive_config(select_prefixed_tensors(_header()))
    assert config == {
        "text_dim": 4096,
        "dim": 3072,
        "ffn_dim": 8192,
        "num_heads": 24,
    }


def test_resolve_shard_paths_prefixes_index_directory() -> None:
    """裸分片名必须补上索引目录，带目录的值保持原样喵。"""
    from scripts.fetch_moss_text_embedder import resolve_shard_paths

    weight_map = {
        "a": "diffusion_pytorch_model-00001-of-00003.safetensors",
        "b": "sub/shard.safetensors",
    }
    got = resolve_shard_paths(weight_map, "transformer/model.safetensors.index.json")
    assert got == {
        "a": "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
        "b": "sub/shard.safetensors",
    }


def test_required_shards_filters_by_prefix() -> None:
    """索引里只有 text_embedder 所在分片才算必需喵。"""
    from scripts.fetch_moss_text_embedder import required_shards

    weight_map = {
        "text_embedder.proj.weight": "transformer/a.safetensors",
        "text_embedder.blocks.0.qkv.weight": "transformer/b.safetensors",
        "layers.0.weight": "transformer/c.safetensors",
    }
    assert required_shards(weight_map) == [
        "transformer/a.safetensors",
        "transformer/b.safetensors",
    ]


def test_collect_shard_tensors_records_shard() -> None:
    """跨分片收集时必须保留所属分片名喵。"""
    from scripts.fetch_moss_text_embedder import collect_shard_tensors

    headers = {
        "a": {
            "text_embedder.proj.weight": {
                "dtype": "BF16",
                "shape": [3072, 4096],
                "data_offsets": [0, 10],
            }
        },
        "b": {
            "text_embedder.blocks.0.ffn_up.weight": {
                "dtype": "BF16",
                "shape": [8192, 3072],
                "data_offsets": [0, 20],
            },
            "layers.0.weight": {
                "dtype": "BF16",
                "shape": [1],
                "data_offsets": [20, 22],
            },
        },
    }
    rows = collect_shard_tensors(headers)
    assert {row["shard"] for row in rows} == {"a", "b"}
    assert len(rows) == 2


def test_tensor_from_bytes_roundtrips_dtypes() -> None:
    """BF16 与 F32 的字节往返必须逐位一致喵。"""
    from scripts.fetch_moss_text_embedder import tensor_from_bytes

    values = torch.tensor([[1.5, -2.0], [0.25, 3.0]], dtype=torch.bfloat16)
    raw = values.view(torch.uint16).numpy().astype("<u2").tobytes()
    got = tensor_from_bytes(raw, "BF16", [2, 2])
    assert torch.equal(got, values)

    floats = np.asarray([[1.25, -0.5]], dtype="<f4")
    got_float = tensor_from_bytes(floats.tobytes(), "F32", [1, 2])
    assert torch.equal(got_float, torch.from_numpy(floats.copy()))


def test_huggingface_url() -> None:
    """URL 拼接必须带 revision 和文件路径喵。"""
    from scripts.fetch_moss_text_embedder import huggingface_url

    assert (
        huggingface_url("Comfy-Org/MOSS-Image", "a/b.safetensors", "main")
        == "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/a/b.safetensors"
    )
