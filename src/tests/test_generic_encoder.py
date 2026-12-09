"""通用 HF 编码器的单元测试：用现场造的小 Llama 跑完整链路喵。

输入：临时目录里生成的 4 层 Llama 与三抽头适配器。
输出：投影形状、token 0 sink、身体与零权重的一致性。
预期：不联网、不依赖 ComfyUI，纯 CPU 跑完喵。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from comfyui_node.generic import GenericHFEncoder, resolve_taps

OUT_DIM = 4096
HIDDEN = 32
TAPS = "0,-2,-4"
D_IN = 3 * HIDDEN


def _write_tiny_model(root: Path) -> Path:
    """在 `root` 下生成一个 4 层小 Llama 与配套分词器喵。

    输入：目标目录。
    输出：模型目录路径。
    预期：词表只含 8 个词，够编码一句短提示喵。
    """
    from tokenizers import Tokenizer
    from tokenizers import models as tok_models
    from tokenizers import pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {
        "[UNK]": 0,
        "<bos>": 1,
        "<eos>": 2,
        "a": 3,
        "girl": 4,
        "with": 5,
        "silver": 6,
        "hair": 7,
    }
    backend = Tokenizer(tok_models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<eos>",
    )
    model_dir = root / "tiny-llama"
    model_dir.mkdir(parents=True)
    tokenizer.save_pretrained(str(model_dir))

    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config)
    model.save_pretrained(str(model_dir))
    return model_dir


def _write_adapter(root: Path) -> Path:
    """写一个零权重适配器：输出应等于 mean_out，token 0 应等于 sink喵。"""
    path = root / "projection.safetensors"
    tensors = {
        "weight": torch.zeros(D_IN, OUT_DIM, dtype=torch.float16),
        "mean_in": torch.zeros(D_IN, dtype=torch.float32),
        "std_in": torch.ones(D_IN, dtype=torch.float32),
        "mean_out": torch.zeros(OUT_DIM, dtype=torch.float32),
        "std_out": torch.ones(OUT_DIM, dtype=torch.float32),
        "sink": torch.arange(OUT_DIM, dtype=torch.float32),
    }
    metadata = {
        "format": "potatoforge_moss_encoder_projection_v1",
        "taps": TAPS,
        "sink_included": "true",
    }
    save_file(tensors, str(path), metadata=metadata)
    (root / "projection.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def test_resolve_taps_normalizes_negative_and_rejects_out_of_range():
    """负下标按层数换算，越界必须报错喵。"""
    assert resolve_taps([0, -1, -2], 5) == [0, 4, 3]
    with pytest.raises(ValueError):
        resolve_taps([5], 5)
    with pytest.raises(ValueError):
        resolve_taps([], 5)


def test_generic_encoder_projects_taps_and_keeps_sink(tmp_path):
    """完整链路：加载小 Llama → 三抽头拼接 → 投影 → token 0 为 sink喵。"""
    model_dir = _write_tiny_model(tmp_path)
    adapter = _write_adapter(tmp_path)

    encoder = GenericHFEncoder(
        str(model_dir),
        str(adapter),
        device="cpu",
        dtype="float32",
        offload_to_cpu=False,
    )
    assert len(encoder.backbone.layers) == 4
    assert encoder.taps == [0, -2, -4]

    cond = encoder.encode_texts(["a girl with silver hair"])[0]
    assert cond.shape[1] == OUT_DIM
    assert cond.shape[0] > 1
    assert bool(torch.isfinite(cond).all())

    expected_sink = torch.arange(OUT_DIM, dtype=torch.float32)
    assert torch.equal(cond[0], expected_sink)
    assert torch.equal(cond[1:], torch.zeros_like(cond[1:]))


def test_generic_encoder_rejects_adapter_width_mismatch(tmp_path):
    """抽头宽度与适配器不符时必须在编码阶段失败喵。"""
    model_dir = _write_tiny_model(tmp_path)
    adapter_path = tmp_path / "narrow.safetensors"
    save_file(
        {
            "weight": torch.zeros(D_IN // 3, OUT_DIM, dtype=torch.float16),
            "mean_in": torch.zeros(D_IN // 3, dtype=torch.float32),
            "std_in": torch.ones(D_IN // 3, dtype=torch.float32),
            "mean_out": torch.zeros(OUT_DIM, dtype=torch.float32),
            "std_out": torch.ones(OUT_DIM, dtype=torch.float32),
        },
        str(adapter_path),
        metadata={"format": "potatoforge_moss_encoder_projection_v1", "taps": TAPS},
    )

    encoder = GenericHFEncoder(
        str(model_dir),
        str(adapter_path),
        device="cpu",
        dtype="float32",
        offload_to_cpu=False,
    )
    with pytest.raises(ValueError):
        encoder.encode_texts(["a girl"])
