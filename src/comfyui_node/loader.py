"""一个节点替代官方 CLIPLoader：选权重的同时选投影。

    MossCLIPLoader(clip_name, type=moss_image, adapter) → CLIP
                                                            ↓
                                                    CLIPTextEncode（官方节点）

输出对象和官方 `CLIPLoader` 完全同类，下游不认识我们，也不需要认识。
`adapter` 选 `none` 时直接返回官方加载结果。
"""

from __future__ import annotations

import os

import folder_paths
import nodes as comfy_nodes

from .apply import NONE, _ProjectedClip, _adapter_choices
from .lora import lora_choices

ADAPTER_FOLDER = "moss_encoder_adapters"


def _clip_types() -> list[str]:
    """返回官方 CLIPLoader 支持的文本编码器类型喵。"""
    try:
        values = comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
        result = [str(value) for value in values]
    except Exception:
        result = []
    return list(dict.fromkeys(["moss_image", *result]))


class MossCLIPLoader:
    """加载 Qwen3.5 学生权重并可选地装上投影。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_name": (
                    folder_paths.get_filename_list("text_encoders"),
                    {"tooltip": "Qwen3.5 学生权重（0.8B / 2B / 4B），9B 请用官方 CLIPLoader"},
                ),
                "type": (
                    _clip_types(),
                    {"tooltip": "选择 ComfyUI 支持的学生文本编码器类型"},
                ),
                "adapter": (_adapter_choices(), {"tooltip": "选 none 表示不投影，等价于官方用法"}),
            },
            "optional": {
                "device": (["default", "cpu"], {"advanced": True}),
                "lora": (
                    lora_choices(),
                    {
                        "advanced": True,
                        "tooltip": "可选文本 LoRA 文件；放在 moss_encoder_loras 目录",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "Load a Qwen3.5 student as a MOSS text encoder and optionally attach the learned "
        "projection, so a standard CLIP Text Encode returns 4096-dim conditions."
    )

    def load(self, clip_name, type, adapter, device="default", lora="none"):
        """加载 CLIP 并按需包装投影。

        Args:
            clip_name: `models/text_encoders` 下的文件名。
            type: 固定 `moss_image`。
            adapter: 适配器文件名，或 `none`。
            device: `default` 或 `cpu`。
            lora: 可选文本 LoRA 文件名，或 `none`喵。

        Returns:
            `(clip,)`，官方 CLIP 对象或装好投影的包装对象喵。

        Raises:
            ValueError: 适配器文件找不到。
        """
        clip = comfy_nodes.CLIPLoader().load_clip(clip_name, type, device)[0]
        adapter_name = adapter.strip()
        lora_name = lora.strip()
        adapter_path = None
        lora_path = None
        if adapter_name.lower() != NONE:
            adapter_path = (
                folder_paths.get_full_path(ADAPTER_FOLDER, adapter_name)
                or adapter_name
            )
            if not os.path.isfile(adapter_path):
                raise ValueError(f"找不到适配器：{adapter_name}")
        if lora_name.lower() != NONE:
            from .lora import LORA_FOLDER

            lora_path = (
                folder_paths.get_full_path(LORA_FOLDER, lora_name)
                or lora_name
            )
            if not os.path.isfile(lora_path):
                raise ValueError(f"找不到 LoRA：{lora_name}")
        if adapter_path is None and lora_path is None:
            return (clip,)
        return (_ProjectedClip(clip, adapter_path, lora_path),)


NODE_CLASS_MAPPINGS = {"MossCLIPLoader": MossCLIPLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"MossCLIPLoader": "Load CLIP (MOSS + projection)"}
