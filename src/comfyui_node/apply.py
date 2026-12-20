"""把学习到的逐 token 投影挂到一个 CLIP 上。

只提供内部实现 `_ProjectedClip`：包装官方 CLIP，覆写编码入口，在返回前做投影。
对外只有一个节点 `MossCLIPLoader`（见 `loader.py`）。
"""

from __future__ import annotations

from contextlib import nullcontext

import folder_paths
import torch

from .adapter import (
    comfy_tap_permutation,
    load_adapter,
    project_features,
    to_comfy_taps,
)
from .lora import apply_text_lora_hooks, load_text_lora

ADAPTER_FOLDER = "moss_encoder_adapters"
NONE = "none"


def _adapter_choices() -> list[str]:
    """下拉框：`none` 加上目录里所有 `.safetensors`。

    Returns:
        选项列表；目录为空时只有 `none`，此时节点等价于直通喵。
    """
    try:
        names = folder_paths.get_filename_list(ADAPTER_FOLDER)
    except Exception:  # noqa: BLE001 - 注册阶段异常不该拖垮 ComfyUI
        names = []
    return [NONE] + [name for name in names if name.endswith(".safetensors")]


def _find_num_layers(clip) -> int:
    """从 ComfyUI CLIP 对象递归定位文本主干层数喵。"""
    root = getattr(clip, "cond_stage_model", clip)
    clip_key = getattr(root, "clip", None)
    preferred = getattr(root, clip_key, None) if isinstance(clip_key, str) else None
    candidates = [preferred, root]
    candidates.extend(root.modules() if hasattr(root, "modules") else [])
    for candidate in candidates:
        value = getattr(candidate, "num_layers", None)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError("无法从 CLIP 文本编码器定位 num_layers喵")


class _ProjectedClip:
    """包装 CLIP，在编码期间临时挂 LoRA，结束后按需投影喵。"""

    def __init__(
        self,
        clip,
        adapter_path: str | None,
        lora_path: str | None = None,
    ) -> None:
        """保存底层 CLIP、可选投影和可选 LoRA 喵。"""
        self._clip = clip
        self._adapter_path = adapter_path
        self._lora_path = lora_path
        if adapter_path is None:
            self._loaded = None
            self._taps: list[int] = []
            self._layer_idx: list[int] | None = None
            self._tap_permutation: list[int] = []
        else:
            loaded = load_adapter(adapter_path)
            self._loaded = loaded
            self._taps = list(loaded["taps"])
            self._layer_idx = to_comfy_taps(
                self._taps,
                _find_num_layers(clip),
            )
            self._tap_permutation = comfy_tap_permutation(self._layer_idx)
        self._lora_pairs, self._lora_scale = (
            load_text_lora(lora_path) if lora_path else ({}, 1.0)
        )
        self._lora_root = getattr(clip, "cond_stage_model", clip)

    def __getattr__(self, name: str):
        return getattr(self._clip, name)

    def _project(self, cond: torch.Tensor) -> torch.Tensor:
        """把 `[B, taps, T, H]` 投影成 `[B, T, 4096]`。

        输入: ComfyUI 编码器在多抽头模式下返回的 4 维张量
        输出: 投影后的条件张量，dtype 与输入一致
        预期: 宽度与适配器匹配；token 0 换回 teacher 的 sink
        """
        if self._loaded is None:
            return cond
        if cond.ndim != 4:
            raise ValueError(
                f"期望多抽头输出 [B, taps, T, H]，实际 {tuple(cond.shape)}；"
                "确认 adapter 的 taps 与模型层数匹配"
            )
        if cond.shape[1] != len(self._tap_permutation):
            raise ValueError(
                f"ComfyUI 返回 {int(cond.shape[1])} 个抽头，"
                f"适配器需要 {len(self._tap_permutation)} 个喵"
            )
        # ComfyUI 固定按层号升序拼接抽头；适配器权重按 metadata taps 顺序训练，
        # 必须先重排再展平，否则各 1024 维特征块会整块错位喵。
        if self._tap_permutation != list(range(len(self._tap_permutation))):
            order = torch.tensor(self._tap_permutation, device=cond.device)
            cond = cond.index_select(1, order)
        batch, n_taps, n_tok, hidden = cond.shape
        feats = cond.permute(0, 2, 1, 3).reshape(batch, n_tok, n_taps * hidden)
        return project_features(self._loaded, feats)

    def _lora_context(self):
        """返回本次文本编码使用的 LoRA 上下文管理器喵。"""
        if not self._lora_pairs:
            return nullcontext()
        return apply_text_lora_hooks(
            self._lora_root,
            self._lora_pairs,
            self._lora_scale,
        )

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        """覆写编码入口；三种返回形态分别投影后再交回 ComfyUI。

        Args:
            tokens: ComfyUI 的 token 字典。
            return_pooled: 是否同时返回 pooled。
            return_dict: True 时返回 dict（含 cond / pooled_output）。

        Returns:
            与底层 `CLIP.encode_from_tokens` 同构，只是 cond 已被投影喵。
        """
        previous = getattr(self._clip, "layer_idx", None)
        if self._layer_idx is not None:
            self._clip.layer_idx = self._layer_idx
        try:
            with self._lora_context():
                encoded = self._clip.encode_from_tokens(
                    tokens,
                    return_pooled=return_pooled,
                    return_dict=return_dict,
                )
        finally:
            if self._layer_idx is not None:
                self._clip.layer_idx = previous

        if return_dict:
            out = dict(encoded)
            out["cond"] = self._project(out["cond"])
            return out
        if return_pooled:
            cond, pooled = encoded
            return self._project(cond), pooled
        return self._project(encoded)

    def encode_from_tokens_scheduled(
        self, tokens, unprojected=False, add_dict: dict | None = None, show_pbar=True
    ):
        """新版 ComfyUI 的编码入口；CLIPTextEncode 走这条。

        Args:
            tokens: token 字典。
            unprojected: 由上游决定是否要未投影的 pooled。
            add_dict: 追加到每个条件上的元数据。
            show_pbar: 是否显示进度条。

        Returns:
            `[[cond, meta], ...]`，cond 已投影成 `[B, T, 4096]`喵。
        """
        previous = getattr(self._clip, "layer_idx", None)
        if self._layer_idx is not None:
            self._clip.layer_idx = self._layer_idx
        try:
            with self._lora_context():
                out = self._clip.encode_from_tokens_scheduled(
                    tokens,
                    unprojected=unprojected,
                    add_dict=add_dict or {},
                    show_pbar=show_pbar,
                )
        finally:
            if self._layer_idx is not None:
                self._clip.layer_idx = previous
        return [[self._project(cond), meta] for cond, meta in out]

    def clone(self, *args, **kwargs):
        """深拷贝底层 clip，并用同样的参数重新包一层。"""
        return _ProjectedClip(
            self._clip.clone(*args, **kwargs),
            self._adapter_path,
            self._lora_path,
        )
