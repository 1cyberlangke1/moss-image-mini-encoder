"""ComfyUI 文本编码器 LoRA 读取与临时挂载喵。"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import folder_paths
import torch
import torch.nn.functional as F
from safetensors import safe_open

LORA_FOLDER = "moss_encoder_loras"
NONE = "none"
_SKIP_PARTS = (
    "vision_model",
    "vision_tower",
    "visual",
    "audio_model",
    "audio_tower",
)


def lora_choices() -> list[str]:
    """返回 `none` 和 LoRA 文件夹中的 safetensors 文件名喵。"""
    try:
        names = folder_paths.get_filename_list(LORA_FOLDER)
    except Exception:
        names = []
    return [NONE] + [
        name for name in names if str(name).lower().endswith(".safetensors")
    ]


def _normalize_module_name(name: str) -> str:
    """去掉 PEFT/导出包装前缀和参数后缀，返回模块相对名喵。

    训练导出的紧凑文件使用 `te_lora.layers...` 键名，而 ComfyUI 实际模块路径
    形如 `<encoder>.transformer.model.layers...`；先剥掉 `te_lora.` 才能按
    `layers...` 后缀与真实模块对齐喵。
    """
    for marker in (".lora_A", ".lora_B"):
        if marker in name:
            name = name.split(marker, 1)[0]
            break
    for prefix in ("te_lora.", "base_model.model.", "base_model.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name


@functools.lru_cache(maxsize=16)
def _load_text_lora_cached(
    resolved: str,
    mtime_ns: int,
    size: int,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """按路径、mtime 和大小读取 LoRA 权重喵。"""
    tensors: dict[str, torch.Tensor] = {}
    metadata: dict[str, str]
    with safe_open(resolved, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        for key in handle.keys():
            if ".lora_A" in key or ".lora_B" in key:
                tensors[key] = handle.get_tensor(key)

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key, tensor in tensors.items():
        module = _normalize_module_name(key)
        if ".lora_A" in key:
            a_map[module] = tensor.float()
        elif ".lora_B" in key:
            b_map[module] = tensor.float()
    pairs = {
        module: (a_map[module], b_map[module])
        for module in a_map.keys() & b_map.keys()
    }
    if not pairs:
        raise ValueError(f"{resolved} 没有成对的 lora_A / lora_B 张量喵")

    rank_value = metadata.get("lora_rank") or metadata.get("rank")
    alpha_value = metadata.get("lora_alpha") or metadata.get("alpha")
    if rank_value is not None:
        rank = float(rank_value)
    else:
        rank = float(next(iter(pairs.values()))[0].shape[0])
    alpha = float(alpha_value) if alpha_value is not None else rank
    if rank <= 0:
        raise ValueError(f"{resolved} 的 LoRA rank 必须为正数喵")
    return pairs, alpha / rank


def load_text_lora(
    path: str | Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """读取紧凑 `te_lora.*` 或 PEFT safetensors喵。

    Args:
        path: LoRA `.safetensors` 路径喵。

    Returns:
        `(模块名 -> (lora_A, lora_B), alpha/rank)`喵。

    Raises:
        FileNotFoundError: 文件不存在喵。
        ValueError: 没有成对 LoRA 张量喵。
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到 LoRA：{resolved}喵")
    stat = resolved.stat()
    return _load_text_lora_cached(
        str(resolved),
        stat.st_mtime_ns,
        stat.st_size,
    )


def _name_matches(full_name: str, target: str) -> bool:
    """判断模块全名是否与 LoRA 模块名对应喵。"""
    normalized = _normalize_module_name(full_name)
    normalized_target = _normalize_module_name(target)
    return (
        normalized == normalized_target
        or normalized.endswith("." + normalized_target)
        or normalized_target.endswith("." + normalized)
    )


@contextmanager
def apply_text_lora_hooks(
    root_module: Any,
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale: float,
) -> Iterator[None]:
    """在文本语言层临时应用 LoRA，退出时移除全部 hooks喵。

    Args:
        root_module: 包含文本线性层的 CLIP 条件模型喵。
        pairs: `load_text_lora` 返回的 A/B 权重喵。
        scale: `alpha / rank`喵。

    Yields:
        None，调用方在上下文内执行文本编码喵。

    Raises:
        RuntimeError: 没有任何文本模块匹配 LoRA 键喵。
    """
    if root_module is None or not hasattr(root_module, "named_modules"):
        raise ValueError("LoRA 挂载根模块不支持 named_modules喵")

    handles = []
    for full_name, module in root_module.named_modules():
        if any(part in full_name for part in _SKIP_PARTS):
            continue
        matched = next(
            (
                pair
                for target, pair in pairs.items()
                if _name_matches(full_name, target)
            ),
            None,
        )
        if matched is None:
            continue
        a_cpu, b_cpu = matched

        def hook(_module, inputs, output, a=a_cpu, b=b_cpu):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return output
            x = inputs[0]
            a_dev = a.to(device=x.device, dtype=x.dtype)
            b_dev = b.to(device=x.device, dtype=x.dtype)
            delta = F.linear(F.linear(x, a_dev), b_dev) * scale
            if isinstance(output, torch.Tensor):
                return output + delta.to(dtype=output.dtype)
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                return (output[0] + delta.to(dtype=output[0].dtype), *output[1:])
            return output

        handles.append(module.register_forward_hook(hook))
    if not handles:
        raise RuntimeError("LoRA 没有任何层匹配到文本编码器喵")
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
