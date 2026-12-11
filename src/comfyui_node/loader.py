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


def _builtin_qwen35_tokenizer() -> Path | None:
    """返回 ComfyUI 自带的 Qwen3.5 分词器目录喵。

    输入：无，按 `comfy` 包的安装位置找 `text_encoders/qwen35_tokenizer`。
    输出：目录路径；找不到时返回 None。
    预期：这份随 ComfyUI 发货，`vocab.json` 与教师词表逐 id 一致（248,044 条），
          所以用户不需要另外下载或放置任何文件喵。
    """
    import importlib.util

    spec = importlib.util.find_spec("comfy")
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        candidate = Path(root) / "text_encoders" / "qwen35_tokenizer"
        if (candidate / "vocab.json").is_file() and (candidate / "merges.txt").is_file():
            return candidate
    return None


def _teacher_grid_tokenizer() -> str | None:
    """返回教师 token 网格用的分词器路径喵。

    输入：无，按优先级找本地已有的教师分词。
    输出：文件或目录的路径字符串；全都不存在时返回 None。
    预期：优先用 ComfyUI 自带的 `qwen35_tokenizer`，其次适配器同级目录，
          最后才是仓库里的备份，用户不需要手动装任何东西喵。
    """
    override = os.environ.get("MOSS_GRID_TOKENIZER")
    if override and Path(override).exists():
        return str(override)
    builtin = _builtin_qwen35_tokenizer()
    if builtin is not None:
        return str(builtin)
    candidates: list[Path] = []
    for folder in (ADAPTER_FOLDER, "text_encoders"):
        try:
            roots = [Path(path) for path in folder_paths.get_folder_paths(folder)]
        except Exception:  # noqa: BLE001 - 注册阶段异常不该拖垮加载
            roots = []
        for root in roots:
            candidates.append(root / "tokenizer.json")
            if not root.is_dir():
                continue
            try:
                children = sorted(root.iterdir())
            except OSError:
                continue
            for child in children:
                if child.is_dir():
                    candidates.append(child / "tokenizer.json")
    candidates.extend(
        [
            REPO_MODELS_DIR / "tokenizer" / "tokenizer.json",
            REPO_MODELS_DIR / "qwen3.5-0.8b" / "tokenizer.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _model_choices() -> list[str]:
    """列出可加载的学生模型：权件文件名与本地模型目录各占一项喵。

    输入：无，扫描 `text_encoders` 搜索路径与仓库 `models/`。
    输出：文件名与目录绝对路径混合的列表。
    预期：`clip_name` 一个框既能选 ComfyUI 原生支持的权重文件，
          也能选 LFM2 / Gemma 这种目录模型，不再需要第二个 `student` 框喵。
    """
    names = [str(name) for name in folder_paths.get_filename_list("text_encoders")]
    seen = set(names)
    for choice in _student_choices():
        if choice == NONE or choice in seen:
            continue
        seen.add(choice)
        names.append(choice)
    return names or [NONE]


class MossCLIPLoader:
    """加载 Qwen3.5 学生权重并可选地装上投影。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_name": (
                    _model_choices(),
                    {
                        "tooltip": "学生模型：可选手权重文件（Qwen3.5 0.8B/2B/4B），也可选仓库 models/ 下的模型目录（LFM2 / Gemma）；目录会走通用装载喵",
                    },
                ),
                "type": (
                    _clip_types(),
                    {"tooltip": "选文件时用这个类型；选目录时该字段被忽略喵"},
                ),
                "adapter": (_adapter_choices(), {"tooltip": "选 none 表示不投影，等价于官方用法"}),
            },
            "optional": {
                "device": (
                    ["default", "cpu"],
                    {"tooltip": "default 用显卡；cpu 把文本编码器放内存喵"},
                ),
                "lora": (
                    lora_choices(),
                    {"tooltip": "可选文本 LoRA 文件；放在 moss_encoder_loras 目录，默认 none 喵"},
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
            clip_name: `text_encoders` 里的权重文件名，或本地模型目录绝对路径喵。
            type: 固定 `moss_image`；选目录时忽略喵。
            adapter: 适配器文件名，或 `none`喵。
            device: `default` 或 `cpu`。
            lora: 可选文本 LoRA 文件名，或 `none`喵。

        Returns:
            `(clip,)`，官方 CLIP 对象、通用编码器包装，或装好投影的包装对象喵。

        Raises:
            ValueError: 适配器或模型目录找不到、通用路径缺适配器喵。
        """
        target = str(clip_name or "").strip()
        if target and os.path.isdir(target):
            return (self._load_generic(target, adapter, device),)

        clip = comfy_nodes.CLIPLoader().load_clip(target, type, device)[0]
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

    def _load_generic(self, student_dir, adapter, device):
        """用通用 transformers 路径装载任意 HF 文本主干喵。

        Args:
            student_dir: 本地模型目录绝对路径。
            adapter: 适配器文件名或路径；通用路径必须给适配器喵。
            device: `default` 或 `cpu`喵。

        Returns:
            `GenericProjectedClip`，可直接当 ComfyUI 的 CLIP 用喵。

        Raises:
            ValueError: 目录不存在、适配器为 none 或找不到、教师词表缺失喵。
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
        grid_path = _teacher_grid_tokenizer()
        if grid_path is None:
            raise ValueError("找不到教师词表 tokenizer.json，无法按训练网格切分喵")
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
