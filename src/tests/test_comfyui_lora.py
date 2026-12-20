"""ComfyUI 文本 LoRA 读取与 hook 测试喵。"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


def _load_module(monkeypatch):
    """在无 ComfyUI 环境下导入 lora 模块喵。"""
    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_filename_list = lambda _folder: []
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)
    monkeypatch.delitem(sys.modules, "comfyui_node.lora", raising=False)
    return importlib.import_module("comfyui_node.lora")


def _write_lora(path: Path) -> None:
    """写入一组可精确计算结果的 rank-2 LoRA 喵。"""
    save_file(
        {
            "te_lora.layers.0.linear.lora_A": torch.ones(2, 4),
            "te_lora.layers.0.linear.lora_B": torch.ones(4, 2),
        },
        str(path),
        metadata={
            "has_te_lora": "true",
            "lora_rank": "2",
            "lora_alpha": "4",
        },
    )


def test_load_text_lora_and_apply_forward_hook(tmp_path, monkeypatch):
    """LoRA 只在上下文内修改输出，退出后必须恢复原值喵。"""
    module = _load_module(monkeypatch)
    path = tmp_path / "text_lora.safetensors"
    _write_lora(path)
    pairs, scale = module.load_text_lora(path)
    assert scale == pytest.approx(2.0)

    class Model(torch.nn.Module):
        """包含一个零权重线性层的文本主干替身喵。"""

        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Module()]
            )
            self.layers[0].linear = torch.nn.Linear(4, 4, bias=False)
            self.layers[0].linear.weight.data.zero_()

    model = Model()
    x = torch.ones(1, 4)
    assert torch.equal(model.layers[0].linear(x), torch.zeros(1, 4))
    with module.apply_text_lora_hooks(model, pairs, scale):
        actual = model.layers[0].linear(x)
    expected = torch.full((1, 4), 16.0)
    assert torch.equal(actual, expected)
    assert torch.equal(model.layers[0].linear(x), torch.zeros(1, 4))


def test_apply_text_lora_rejects_unmatched_module(tmp_path, monkeypatch):
    """LoRA 没有匹配任何文本层时必须报错喵。"""
    module = _load_module(monkeypatch)
    path = tmp_path / "text_lora.safetensors"
    _write_lora(path)
    pairs, scale = module.load_text_lora(path)
    model = torch.nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="没有任何层"):
        with module.apply_text_lora_hooks(model, pairs, scale):
            pass


def test_moss_loader_accepts_optional_lora_and_extra_clip_type(
    tmp_path,
    monkeypatch,
):
    """loader 支持可选 LoRA，并枚举 ComfyUI 提供的 Gemma 类型喵。"""
    _load_module(monkeypatch)
    lora_path = tmp_path / "text_lora.safetensors"
    _write_lora(lora_path)
    calls = []

    class FakeClip:
        """不需要执行编码的最小 CLIP 对象喵。"""

        def __init__(self) -> None:
            self.cond_stage_model = torch.nn.Module()

        def clone(self):
            return self

    fake_nodes = types.ModuleType("nodes")

    class CLIPLoader:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"type": (["gemma", "qwen_image"],)}}

        def load_clip(self, clip_name, clip_type, device):
            calls.append((clip_name, clip_type, device))
            return (FakeClip(),)

    fake_nodes.CLIPLoader = CLIPLoader
    fake_folder = sys.modules["folder_paths"]
    fake_folder.get_full_path = lambda _folder, _name: str(lora_path)
    fake_folder.get_filename_list = lambda _folder: [lora_path.name]
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)
    monkeypatch.delitem(sys.modules, "comfyui_node.loader", raising=False)
    loader_module = importlib.import_module("comfyui_node.loader")
    assert "gemma" in loader_module._clip_types()
    (loaded,) = loader_module.MossCLIPLoader().load(
        "gemma.safetensors",
        "gemma",
        "none",
        lora="text_lora.safetensors",
    )
    assert calls == [("gemma.safetensors", "gemma", "default")]
    assert loaded._adapter_path is None
    assert loaded._lora_path == str(lora_path)


def test_apply_text_lora_matches_te_lora_prefix_in_nested_comfy_model(
    tmp_path, monkeypatch
):
    """真实 ComfyUI 嵌套路径下，`te_lora.` 键必须匹配到对应线性层喵。"""
    module = _load_module(monkeypatch)
    path = tmp_path / "text_lora.safetensors"
    save_file(
        {
            "te_lora.layers.0.linear_attn.in_proj_a.lora_A": torch.ones(2, 4),
            "te_lora.layers.0.linear_attn.in_proj_a.lora_B": torch.ones(4, 2),
        },
        str(path),
        metadata={"has_te_lora": "true", "lora_rank": "2", "lora_alpha": "4"},
    )
    pairs, scale = module.load_text_lora(path)
    assert scale == pytest.approx(2.0)

    class NestedModel(torch.nn.Module):
        """模拟 ComfyUI 的 `<encoder>.transformer.model.layers` 层级喵。"""

        def __init__(self) -> None:
            super().__init__()
            transformer = torch.nn.Module()
            transformer.model = torch.nn.Module()
            transformer.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            layer = transformer.model.layers[0]
            layer.linear_attn = torch.nn.Module()
            layer.linear_attn.in_proj_a = torch.nn.Linear(4, 4, bias=False)
            layer.linear_attn.in_proj_a.weight.data.zero_()
            self.transformer = transformer

    model = NestedModel()
    x = torch.ones(1, 4)
    with module.apply_text_lora_hooks(model, pairs, scale):
        actual = model.transformer.model.layers[0].linear_attn.in_proj_a(x)
    assert torch.equal(actual, torch.full((1, 4), 16.0))
