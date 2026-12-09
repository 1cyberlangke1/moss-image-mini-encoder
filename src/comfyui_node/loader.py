"""一个节点替代官方 CLIPLoader：选权重的同时选投影。

    MossCLIPLoader(clip_name, type=moss_image, adapter) → CLIP
                                                            ↓
                                                    CLIPTextEncode（官方节点）

输出对象和官方 `CLIPLoader` 完全同类，下游不认识我们，也不需要认识。
`adapter` 选 `none` 时直接返回官方加载结果。
"""

from __future__ import annotations

import os
from pathlib import Path

import folder_paths
import nodes as comfy_nodes

from .apply import NONE, _ProjectedClip, _adapter_choices
from .lora import lora_choices

ADAPTER_FOLDER = "moss_encoder_adapters"
# 仓库自带的模型目录：`src/comfyui_node/loader.py` 往上两层是仓库根喵
REPO_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _student_choices() -> list[str]:
    """列出可以用通用路径装载的本地模型目录喵。

    输入：无，扫描 ComfyUI 的 `text_encoders` 各搜索路径与仓库 `models/`。
    输出：`none` 加上每个含 `config.json` 的子目录绝对路径。
    预期行为：目录缺失或不可读时跳过，不抛异常，注册阶段必须能安全调用喵。
    """
    roots: list[Path] = []
    try:
        roots.extend(Path(path) for path in folder_paths.get_folder_paths("text_encoders"))
    except Exception:  # noqa: BLE001 - 注册阶段异常不该拖垮 ComfyUI
        pass
    roots.append(REPO_MODELS_DIR)

    found: list[str] = []
    seen: set[str] = set()
    for root in roots:
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or not (child / "config.json").is_file():
                continue
            key = str(child.resolve())
            if key not in seen:
                seen.add(key)
                found.append(key)
    return [NONE, *found]


def _clip_types() -> list[str]:
    """返回官方 CLIPLoader 支持的文本编码器类型喵。"""
    try:
        values = comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
        result = [str(value) for value in values]
    except Exception:
        result = []
    return list(dict.fromkeys(["moss_image", *result]))


def _grid_choices() -> list[str]:
    """列出可当教师网格的 `tokenizer.json` 喵。

    输入：无。
    输出：`none` 加上仓库 `models/*/tokenizer.json` 与 `text_encoders` 子目录里的同名文件。
    预期：缺失时安静跳过；这些文件定义 MOSS 的 token 网格，不是学生自己的分词喵。
    """
    roots: list[Path] = [REPO_MODELS_DIR]
    try:
        roots.extend(Path(path) for path in folder_paths.get_folder_paths("text_encoders"))
    except Exception:  # noqa: BLE001 - 注册阶段异常不该拖垮 ComfyUI
        pass

    found: list[str] = []
    seen: set[str] = set()
    for root in roots:
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            candidate = child / "tokenizer.json" if child.is_dir() else None
            if candidate is None or not candidate.is_file():
                continue
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                found.append(key)
    return [NONE, *found]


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
                "student": (
                    _student_choices(),
                    {
                        "advanced": True,
                        "tooltip": "本地 HF 模型目录：选中后走通用 transformers 装载，忽略 clip_name 与 type；选 none 走 ComfyUI 原生加载",
                    },
                ),
                "grid_tokenizer": (
                    _grid_choices(),
                    {
                        "advanced": True,
                        "tooltip": "教师 token 网格用的 tokenizer.json；选了才按训练时的 forced 对齐切分，选 none 退回学生自身网格",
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

    def load(self, clip_name, type, adapter, student="none", grid_tokenizer="none", device="default", lora="none"):
        """加载 CLIP 并按需包装投影。

        Args:
            clip_name: `models/text_encoders` 下的文件名。
            type: 固定 `moss_image`。
            adapter: 适配器文件名，或 `none`喵。
            student: 本地 HF 模型目录，或 `none`；非 `none` 时走通用装载喵。
            grid_tokenizer: 教师网格 tokenizer.json，或 `none`喵。
            device: `default` 或 `cpu`。
            lora: 可选文本 LoRA 文件名，或 `none`喵。

        Returns:
            `(clip,)`，官方 CLIP 对象、通用编码器包装，或装好投影的包装对象喵。

        Raises:
            ValueError: 适配器或模型目录找不到、通用路径缺适配器喵。
        """
        student_dir = (student or NONE).strip()
        if student_dir.lower() != NONE:
            return (self._load_generic(student_dir, adapter, device, grid_tokenizer),)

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

    def _load_generic(self, student_dir, adapter, device, grid_tokenizer="none"):
        """用通用 transformers 路径装载任意 HF 文本主干喵。

        Args:
            student_dir: 本地模型目录绝对路径。
            adapter: 适配器文件名或路径；通用路径必须给适配器喵。
            device: `default` 或 `cpu`喵。
            grid_tokenizer: 教师网格 `tokenizer.json` 路径，或 `none`喵。

        Returns:
            `GenericProjectedClip`，可直接当 ComfyUI 的 CLIP 用喵。

        Raises:
            ValueError: 目录不存在、适配器为 none 或找不到喵。
        """
        if not os.path.isdir(student_dir):
            raise ValueError(f"找不到模型目录：{student_dir}")
        adapter_name = (adapter or NONE).strip()
        if adapter_name.lower() == NONE:
            raise ValueError("通用学生必须选适配器：原始隐状态不是 4096 维喵")
        adapter_path = (
            folder_paths.get_full_path(ADAPTER_FOLDER, adapter_name) or adapter_name
        )
        if not os.path.isfile(adapter_path):
            raise ValueError(f"找不到适配器：{adapter_name}")
        grid_name = (grid_tokenizer or NONE).strip()
        grid_path = None if grid_name.lower() == NONE else grid_name
        if grid_path is not None and not os.path.isfile(grid_path):
            raise ValueError(f"找不到网格 tokenizer：{grid_path}")
        target = "cpu" if str(device).lower() == "cpu" else None
        key = (
            os.path.abspath(student_dir),
            os.path.abspath(adapter_path),
            os.path.abspath(grid_path) if grid_path else "none",
            target or "auto",
        )
        hit = _GENERIC_CACHE.get(key)
        if hit is not None:
            return hit
        from .generic import GenericHFEncoder, GenericProjectedClip

        chain = GenericProjectedClip(
            GenericHFEncoder(
                student_dir,
                adapter_path,
                device=target,
                grid_tokenizer=grid_path,
            )
        )
        _GENERIC_CACHE[key] = chain
        return chain


_GENERIC_CACHE: dict[tuple[str, str, str, str], object] = {}

NODE_CLASS_MAPPINGS = {"MossCLIPLoader": MossCLIPLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"MossCLIPLoader": "Load CLIP (MOSS + projection)"}
