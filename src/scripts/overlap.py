"""双卡两段流水：单线程交替下发，让两张卡同时有活干喵。

每个微批仍按原来的层序走完，算子与顺序都不变，所以输出与串行逐位一致喵。
线程版把跨线程张量交给分配器，会插入额外同步、把两张卡重新串起来；这里改成
单线程下发，段 0 只往 cuda:0 的流里排队，段 1 只往 cuda:1 的流里排队喵。
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import torch


class PipelineError(RuntimeError):
    """流水线无法继续时抛出的统一错误喵。"""


def stage_boundary(costs: Sequence[float]) -> int:
    """按每层成本选切点，让较重的一段尽量轻喵。

    输入: 每层成本列表，第一个元素可包含 embedding 喵。
    输出: 切点 k，段 0 为 [0,k)，段 1 为 [k,len)喵。
    预期: max(段0, 段1) 最小；层数小于 2 时抛错喵。
    """
    if len(costs) < 2:
        raise ValueError("至少需要两层才能切分喵")
    total = float(sum(costs))
    best_index = 1
    best_worst = float("inf")
    running = 0.0
    for index in range(1, len(costs)):
        running += float(costs[index - 1])
        worst = max(running, total - running)
        if worst < best_worst:
            best_worst = worst
            best_index = index
    return best_index


def build_stages(model: Any, split: int, device0: str, device1: str, log=None):
    """把文本主干按层切成两段，返回 (stage0, stage1)喵。

    输入: 已载入 CPU/GPU 的 Qwen3_5TextModel、切点、两张卡的设备名，
          可选 log(msg) 回调用于报告搬运进度喵。
    输出: 两个纯函数；stage0(payload)->payload2，stage1(payload2)->末层隐状态喵。
    预期: 模块搬到各自设备后不再移动；段 0 末尾用 non_blocking 跨卡拷贝并记录事件，
          段 1 在自己的流上等待该事件，因此两段可以在不同卡上同时执行喵。
    """
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    layers = model.layers
    if not 0 < split < len(layers):
        raise ValueError(f"切点 {split} 越界喵")

    if log is not None:
        log(f"[stage] 搬 embedding 到 {device0}喵")
    model.embed_tokens.to(device0)
    model.rotary_emb.to(device0)
    for index, layer in enumerate(layers):
        layer.to(device0 if index < split else device1)
    model.norm.to(device1)
    if log is not None:
        log(f"[stage] 搬完 {len(layers)} 层：段0={split}，段1={len(layers) - split}喵")

    def make_masks(hidden, attention_mask, position_ids):
        """按原始 forward 的参数创建两类掩码喵。"""
        kwargs = {
            "config": model.config,
            "inputs_embeds": hidden,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        return {
            "full_attention": create_causal_mask(**kwargs),
            "linear_attention": create_recurrent_attention_mask(**kwargs),
        }

    def stage0(payload):
        """段 0：embedding、位置编码、掩码与前 split 层喵。"""
        input_ids, attention_mask = payload
        source = torch.device(device0)
        input_ids = input_ids.to(source)
        attention_mask = attention_mask.to(source)
        hidden = model.embed_tokens(input_ids)
        batch, sequence = input_ids.shape
        position_ids = torch.arange(sequence, device=source).view(1, 1, -1).expand(
            4, batch, -1
        )
        text_ids = position_ids[0]
        created = make_masks(hidden, attention_mask, text_ids)
        cos, sin = model.rotary_emb(hidden, position_ids[1:])
        for index in range(split):
            hidden = layers[index](
                hidden,
                position_embeddings=(cos, sin),
                attention_mask=created[model.config.layer_types[index]],
                position_ids=text_ids,
                past_key_values=None,
                use_cache=False,
            )
        target = torch.device(device1)
        hidden = hidden.to(target, non_blocking=True)
        cos = cos.to(target, non_blocking=True)
        sin = sin.to(target, non_blocking=True)
        text_ids = text_ids.to(target, non_blocking=True)
        attention_mask = attention_mask.to(target, non_blocking=True)
        event = None
        if source.type == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(source))
        return hidden, cos, sin, text_ids, attention_mask, event

    def stage1(payload):
        """段 1：等待搬运、重建掩码、跑剩余层与 norm喵。"""
        hidden, cos, sin, text_ids, attention_mask, event = payload
        target = torch.device(device1)
        if event is not None:
            torch.cuda.current_stream(target).wait_event(event)
        created = make_masks(hidden, attention_mask, text_ids)
        for offset, layer in enumerate(layers[split:]):
            index = split + offset
            hidden = layer(
                hidden,
                position_embeddings=(cos, sin),
                attention_mask=created[model.config.layer_types[index]],
                position_ids=text_ids,
                past_key_values=None,
                use_cache=False,
            )
        return model.norm(hidden)

    return stage0, stage1


def run_pipeline(
    batches: Sequence[Any],
    stage0: Callable[[Any], Any],
    stage1: Callable[[Any], Any],
    progress: Callable[[int, float], None] | None = None,
) -> list[Any]:
    """单线程交替下发两段，返回按输入顺序排列的输出张量喵。

    输入: 微批序列、段 0、段 1，可选 progress(已完成批数, 已用秒) 回调喵。
    输出: 与 batches 等长的输出张量列表，此时计算可能尚未完成喵。
    预期: 不插入任何跨批同步，段 1 处理第 i 批时段 0 已在处理第 i+1 批喵。
    """
    started = time.monotonic()
    outputs: list[Any] = []
    for index, item in enumerate(batches):
        outputs.append(stage1(stage0(item)))
        if progress is not None:
            progress(index + 1, time.monotonic() - started)
    return outputs


def run_synchronized(
    batches: Sequence[Any],
    stage0: Callable[[Any], Any],
    stage1: Callable[[Any], Any],
    progress: Callable[[int, float], None] | None = None,
) -> list[Any]:
    """逐批跑完并立刻拷回主机，作为「一次只算一批」的基准喵。

    输入: 微批序列、段 0、段 1，可选 progress(已完成批数, 已用秒) 回调喵。
    输出: 与 batches 等长的 CPU 张量列表喵。
    预期: 每批结束都等 GPU 算完，因此两张卡不会同时工作喵。
    """
    started = time.monotonic()
    outputs: list[Any] = []
    for index, item in enumerate(batches):
        outputs.append(stage1(stage0(item)).float().cpu())
        if progress is not None:
            progress(index + 1, time.monotonic() - started)
    return outputs
