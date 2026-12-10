"""LoRA 训练的两处显存防护测试喵。

输入: 合成的 prompt 长度与一个小型 block 模块。
输出: 无（断言失败即失败）。
预期: 超注意力预算的批必须对半拆；激活检查点只在需要梯度时生效喵。
"""

from __future__ import annotations

import torch

from moss_small_encoder.train.lora import enable_block_checkpointing
from scripts.train_lora import _clamp_groups_by_attention


def test_clamp_splits_batches_over_attention_budget() -> None:
    """长提示词成批时必须被拆到单条，短提示词保持原样喵。"""
    lengths = [3200, 3100, 3000, 20, 21]
    groups = [[0, 1, 2], [3, 4]]
    clamped = _clamp_groups_by_attention(groups, lengths)
    assert [item for group in clamped for item in group] == [0, 1, 2, 3, 4]
    assert all(len(group) == 1 for group in clamped[:3])
    assert clamped[-1] == [3, 4]


def test_clamp_keeps_single_long_prompt_alone() -> None:
    """单条自身超预算也要保留，不能产生空批或死循环喵。"""
    clamped = _clamp_groups_by_attention([[0], [1]], [4000, 11], budget=1)
    assert clamped == [[0], [1]]


def test_checkpoint_wrapper_skips_no_grad() -> None:
    """`no_grad` 下必须走原实现，训练态下返回同样形状喵。"""

    class _Block(torch.nn.Module):
        """最小 block：线性加激活喵。"""

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, x):  # noqa: ANN001
            """简单前向喵。"""
            return torch.relu(self.linear(x))

    class _Holder(torch.nn.Module):
        """挂一个 block 列表的假嵌入器喵。"""

        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(), _Block()])

    holder = _Holder()
    assert enable_block_checkpointing(holder) == 2
    x = torch.randn(2, 3, 4, requires_grad=True)
    with torch.no_grad():
        out = holder.blocks[0](x.detach())
    assert out.shape == (2, 3, 4)
    out = holder.blocks[1](x)
    assert out.shape == (2, 3, 4)
    out.square().mean().backward()
    assert x.grad is not None
