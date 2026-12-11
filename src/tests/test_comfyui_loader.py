"""MossCLIPLoader 节点的行为测试喵。

输入: 假的 `folder_paths` 与 `nodes` 模块，真实仓库 `models/` 目录。
输出: 无（断言失败即失败）。
预期: 一个 `clip_name` 框既能选权重文件也能选模型目录；没有高级字段；
      目录走通用装载、文件走官方装载；教师词表写死且必须找得到喵。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
LFM2 = MODELS / "LFM2-350M"


def _install_stubs(text_encoder_files: list[str]) -> None:
    """在导入 loader 之前塞入 ComfyUI 的两个依赖模块喵。"""
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda folder: list(text_encoder_files)
    folder_paths.get_folder_paths = lambda folder: []
    folder_paths.get_full_path = lambda folder, name: None
    sys.modules["folder_paths"] = folder_paths

    class _Clip:
        """假 CLIP 对象，只要 `load` 能把它传下游就够喵。"""

    class _Loader:
        """假官方 CLIPLoader，记录被请求的文件名喵。"""

        calls: list[tuple[str, str, str]] = []

        def load_clip(self, name, type_name, device):
            """返回假 CLIP，并记下调用参数喵。"""
            _Loader.calls.append((name, type_name, device))
            return (_Clip(),)

    nodes = types.ModuleType("nodes")
    nodes.CLIPLoader = _Loader
    sys.modules["nodes"] = nodes


def _loader_module():
    """导入被测模块，导入前先装好桩喵。"""
    _install_stubs(["qwen3.5_08b_bf16.safetensors"])
    sys.modules.pop("comfyui_node.loader", None)
    package = sys.modules.get("comfyui_node")
    if package is not None and hasattr(package, "loader"):
        delattr(package, "loader")
    from comfyui_node import loader

    return loader


def test_input_types_has_no_advanced_field() -> None:
    """节点不应存在任何 advanced 选项，字段只有模型、类型、适配器、设备、LoRA喵。"""
    loader = _loader_module()
    spec = loader.MossCLIPLoader.INPUT_TYPES()
    assert set(spec["required"]) == {"clip_name", "type", "adapter"}
    assert set(spec["optional"]) == {"device", "lora"}
    for group in spec.values():
        for _name, options in group.items():
            assert "advanced" not in options
    assert spec["optional"]["lora"][0][0] == "none"


def test_model_choices_merge_files_and_directories() -> None:
    """`clip_name` 的候选必须同时包含权件文件名与本地模型目录喵。"""
    loader = _loader_module()
    choices = loader._model_choices()
    assert "qwen3.5_08b_bf16.safetensors" in choices
    assert str(LFM2) in choices


def test_grid_tokenizer_loads_from_bare_file() -> None:
    """教师词表只有 tokenizer.json、父目录没有 config.json 时也必须能加载喵。"""
    from comfyui_node.generic import load_grid_tokenizer

    path = MODELS / "tokenizer" / "tokenizer.json"
    assert path.is_file()
    assert not (path.parent / "config.json").exists()
    tokenizer = load_grid_tokenizer(path)
    assert tokenizer.vocab_size == 248044


def test_teacher_grid_tokenizer_resolves_without_user_setup() -> None:
    """教师词表必须能在用户零配置时解析出来，并且真的存在喵。"""
    loader = _loader_module()
    path = loader._teacher_grid_tokenizer()
    assert path is not None
    resolved = Path(path)
    assert resolved.exists()
    assert resolved.is_dir() or resolved.name == "tokenizer.json"


def test_builtin_tokenizer_matches_repo_vocab() -> None:
    """ComfyUI 自带的 qwen35 词表必须与仓库备份逐 id 一致喵。"""
    import importlib.util
    import json

    if importlib.util.find_spec("comfy") is None:
        pytest.skip("仓库虚拟环境里没有 ComfyUI 的 comfy 包喵")
    loader = _loader_module()
    builtin = loader._builtin_qwen35_tokenizer()
    assert builtin is not None
    mine = json.loads((MODELS / "qwen3.5-0.8b" / "vocab.json").read_text(encoding="utf-8"))
    theirs = json.loads((builtin / "vocab.json").read_text(encoding="utf-8"))
    assert len(mine) == len(theirs) == 248044
    assert mine == theirs


def test_load_routes_directory_to_generic(monkeypatch) -> None:
    """`clip_name` 选目录时必须走通用装载，并把目录原样传进去喵。"""
    loader = _loader_module()
    calls: list[tuple[str, str, str]] = []

    def fake_generic(self, student_dir, adapter, device):
        """记录通用装载收到的参数喵。"""
        calls.append((student_dir, adapter, device))
        return "generic-clip"

    monkeypatch.setattr(loader.MossCLIPLoader, "_load_generic", fake_generic)
    result = loader.MossCLIPLoader().load(
        str(LFM2), "moss_image", "lfm2-350m-full_linear.safetensors"
    )
    assert result == ("generic-clip",)
    assert calls == [(str(LFM2), "lfm2-350m-full_linear.safetensors", "default")]


def test_load_routes_file_to_official_loader(monkeypatch) -> None:
    """`clip_name` 选权件文件名时走官方装载，adapter=none 直接返回官方对象喵。"""
    loader = _loader_module()
    clip = loader.MossCLIPLoader().load(
        "qwen3.5_08b_bf16.safetensors", "moss_image", "none"
    )
    assert len(clip) == 1
    assert loader.comfy_nodes.CLIPLoader.calls[-1] == (
        "qwen3.5_08b_bf16.safetensors",
        "moss_image",
        "default",
    )


def test_generic_rejects_missing_adapter() -> None:
    """通用路径不给适配器必须报错，因为原始隐状态不是 4096 维喵。"""
    loader = _loader_module()
    with pytest.raises(ValueError, match="必须选适配器"):
        loader.MossCLIPLoader()._load_generic(str(LFM2), "none", "default")


def test_generic_passes_hardcoded_grid_and_rejects_missing(monkeypatch, tmp_path) -> None:
    """通用装载必须把写死的教师词表交给编码器；拿不到时必须报错喵。"""
    loader = _loader_module()
    seen: dict[str, object] = {}

    class _FakeEncoder:
        """记录构造参数的假编码器喵。"""

        def __init__(self, student_dir, adapter_path, device=None, grid_tokenizer=None):
            seen["grid"] = grid_tokenizer

    class _FakeClip:
        """假包装对象喵。"""

        def __init__(self, encoder):
            seen["wrapped"] = encoder is not None

    fake_module = types.ModuleType("comfyui_node.generic")
    fake_module.GenericHFEncoder = _FakeEncoder
    fake_module.GenericProjectedClip = _FakeClip
    monkeypatch.setitem(sys.modules, "comfyui_node.generic", fake_module)

    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"x")
    loader.MossCLIPLoader()._load_generic(str(LFM2), str(adapter), "default")
    assert seen["grid"] == loader._teacher_grid_tokenizer()
    assert seen["wrapped"] is True

    monkeypatch.setattr(loader, "_teacher_grid_tokenizer", lambda: None)
    with pytest.raises(ValueError, match="教师词表"):
        loader.MossCLIPLoader()._load_generic(str(LFM2), str(adapter), "default")
