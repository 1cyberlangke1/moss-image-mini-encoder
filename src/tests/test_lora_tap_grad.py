"""回归测试：checkpointing 开启时 tap 必须把梯度传回主干 LoRA喵。

输入：两层随机 Gemma3 主干 + PEFT LoRA，默认 checkpointing。
输出：tap 的 requires_grad 与每个 LoRA 参数的梯度状态。
预期：tap 带梯度，28/28 个 LoRA 参数全部拿到有限梯度；
      tap 取 `(0, -1)` 覆盖最后一层，避免「只验到前几层」的假通过喵。
"""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from transformers import Gemma3TextConfig, Gemma3TextModel

from moss_small_encoder.train.lora import capture_taps

TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _tiny_lora() -> torch.nn.Module:
    """构造两层 Gemma3 + LoRA，并启用默认 checkpointing喵。"""
    torch.manual_seed(11)
    config = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
        hidden_activation="gelu_pytorch_tanh",
    )
    model = Gemma3TextModel(config)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=TARGETS,
            init_lora_weights="gaussian",
        ),
    )


def test_checkpointing_keeps_tap_gradients_for_all_layers() -> None:
    """tap 带梯度，且两层所有 LoRA 参数都拿到有限梯度喵。"""
    model = _tiny_lora()
    ids = torch.randint(0, 64, (1, 6))
    mask = torch.ones_like(ids, dtype=torch.bool)
    with capture_taps(model, (0, -1)) as captured:
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    features = torch.cat([captured[0], captured[-1]], dim=-1)
    assert features.requires_grad, "checkpointing 下 tap 不应被 detach喵"
    features.float().sum().backward()
    parameters = dict(model.named_parameters())
    names = [name for name in parameters if ".lora_" in name]
    missing = []
    for name in names:
        grad = parameters[name].grad
        if grad is None or not torch.isfinite(grad).all():
            missing.append(name)
    assert names, "模型里没有 LoRA 参数喵"
    assert not missing, f"这些 LoRA 参数没拿到梯度：{missing[:5]}喵"
