"""ComfyUI 适配器读取与抽头换算的单测（不依赖 ComfyUI，纯 torch/safetensors）。"""

from __future__ import annotations

import os
import sys
import types
import importlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from comfyui_node import adapter


def _write_adapter(path, *, d_in=6, meta=None, std_zero=False, sink=True):
    """写一个最小可用的适配器文件。

    输入: 输出路径、输入宽度、metadata、是否让 std 为 0、是否打包 sink
    输出: 写入的路径
    预期: 默认 6 张量（含 sink）；`sink=False` 时只有 5 张量，模拟老产物喵
    """
    tensors = {
        "weight": torch.zeros(d_in, 4096, dtype=torch.float16),
        "mean_in": torch.zeros(d_in, dtype=torch.float32),
        "std_in": torch.ones(d_in, dtype=torch.float32),
        "mean_out": torch.zeros(4096, dtype=torch.float32),
        "std_out": torch.ones(4096, dtype=torch.float32),
    }
    if sink:
        tensors["sink"] = torch.zeros(4096, dtype=torch.float32)
    if std_zero:
        tensors["std_in"] = torch.zeros(d_in, dtype=torch.float32)
    save_file(tensors, str(path), metadata=meta or {"format": adapter.ADAPTER_FORMAT})
    return path


def _write_projection_adapter(path) -> Path:
    """写一个可验证 token0 sink 与投影输出的 4 维适配器喵。"""
    d_in = 4
    mean_out = torch.arange(4096, dtype=torch.float32)
    tensors = {
        "weight": torch.zeros(d_in, 4096, dtype=torch.float16),
        "mean_in": torch.zeros(d_in, dtype=torch.float32),
        "std_in": torch.ones(d_in, dtype=torch.float32),
        "mean_out": mean_out,
        "std_out": torch.ones(4096, dtype=torch.float32),
        "sink": torch.full((4096,), 7.0, dtype=torch.float32),
    }
    save_file(tensors, str(path), metadata={"format": adapter.ADAPTER_FORMAT, "taps": "-1"})
    return path


class TestParseTaps:
    def test_parses_ordered_list(self):
        """抽头顺序必须原样保留：它决定特征拼接顺序。"""
        assert adapter.parse_taps("2,4,8,12,16,-1") == [2, 4, 8, 12, 16, -1]

    def test_tolerates_spaces(self):
        assert adapter.parse_taps(" 2, 4 ,16 ") == [2, 4, 16]

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            adapter.parse_taps(" , ")


class TestToComfyTaps:
    def test_negative_maps_to_final_norm(self):
        """transformers 的 -1（过 final norm）在 ComfyUI 里是 num_layers。"""
        assert adapter.to_comfy_taps([-1], 24) == [24]

    def test_second_last_maps_to_last_block_input(self):
        """transformers 的 -2 是倒数第二个 block 的输出，对应 ComfyUI 下标 23。"""
        assert adapter.to_comfy_taps([-2], 24) == [23]

    def test_positive_indices_unchanged(self):
        assert adapter.to_comfy_taps([2, 4, 8, 12, 16, -1], 24) == [2, 4, 8, 12, 16, 24]


class TestLoadAdapter:
    def test_loads_and_promotes_to_float32(self, tmp_path):
        """weight 存的是 fp16，读出来要升 fp32 供 CPU 投影使用。"""
        path = _write_adapter(tmp_path / "a.safetensors", meta={"format": adapter.ADAPTER_FORMAT, "taps": "2,4,-1"})
        loaded = adapter.load_adapter(path)
        assert loaded["weight"].dtype == torch.float32
        assert tuple(loaded["weight"].shape) == (6, 4096)
        assert loaded["taps"] == [2, 4, -1]
        assert loaded["meta"]["format"] == adapter.ADAPTER_FORMAT

    def test_missing_tensor_is_reported(self, tmp_path):
        """缺张量要给可读错误，而不是 KeyError。"""
        path = tmp_path / "bad.safetensors"
        save_file({"weight": torch.zeros(6, 4096, dtype=torch.float16)}, str(path))
        with pytest.raises(ValueError, match="缺少张量"):
            adapter.load_adapter(path)

    def test_rejects_foreign_format(self, tmp_path):
        path = _write_adapter(tmp_path / "b.safetensors", meta={"format": "something_else"})
        with pytest.raises(ValueError, match="只支持"):
            adapter.load_adapter(path)

    def test_rejects_wrong_output_width(self, tmp_path):
        path = tmp_path / "c.safetensors"
        save_file(
            {
                "weight": torch.zeros(6, 4095, dtype=torch.float16),
                "mean_in": torch.zeros(6),
                "std_in": torch.ones(6),
                "mean_out": torch.zeros(4095),
                "std_out": torch.ones(4095),
            },
            str(path),
            metadata={"format": adapter.ADAPTER_FORMAT},
        )
        with pytest.raises(ValueError, match="weight 形状"):
            adapter.load_adapter(path)

    def test_rejects_zero_std(self, tmp_path):
        """std 为 0 会让标准化除零，必须在加载期拦住。"""
        path = _write_adapter(tmp_path / "d.safetensors", std_zero=True)
        with pytest.raises(ValueError, match="必须为正数"):
            adapter.load_adapter(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="找不到适配器"):
            adapter.load_adapter(tmp_path / "nope.safetensors")


class TestAdapterCache:
    """适配器按 (路径, mtime, 大小) 缓存：省掉每次执行都读 50 MB 的开销喵。"""

    def test_second_load_reuses_object(self, tmp_path):
        """同样文件再读一次应拿到同一份对象，不再解析权重。

        输入: 同一个适配器文件读两遍
        输出: 两个返回值
        预期: 是同一个对象（说明走了缓存）喵
        """
        path = _write_adapter(tmp_path / "a.safetensors")
        assert adapter.load_adapter(path) is adapter.load_adapter(path)

    def test_changed_file_invalidates_cache(self, tmp_path):
        """文件被替换后必须重新读，不能继续用旧权重。

        输入: 先写 d_in=6，再改成 d_in=7 并把 mtime 往后推
        输出: 第二次读到的形状
        预期: 拿到新对象且宽度是 7喵
        """
        path = _write_adapter(tmp_path / "b.safetensors", d_in=6)
        first = adapter.load_adapter(path)

        _write_adapter(path, d_in=7)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

        second = adapter.load_adapter(path)
        assert second is not first
        assert int(second["weight"].shape[0]) == 7


class TestOptionalSink:
    """sink 是可选张量：新产物打包在文件里，老产物没有就跳过 token 0 替换喵。"""

    def test_packed_sink_is_read(self, tmp_path):
        """文件里有 sink 就一并读出来，长度必须是 4096。

        输入: 含 sink 的适配器
        输出: loaded["sink"]
        预期: 形状 [4096]、float32喵
        """
        loaded = adapter.load_adapter(_write_adapter(tmp_path / "a.safetensors"))
        assert tuple(loaded["sink"].shape) == (4096,)
        assert loaded["sink"].dtype == torch.float32

    def test_missing_sink_is_not_an_error(self, tmp_path):
        """老产物只有 5 张量，加载不能报错，只是没有 sink 键喵。"""
        loaded = adapter.load_adapter(
            _write_adapter(tmp_path / "b.safetensors", sink=False)
        )
        assert "sink" not in loaded
        assert loaded["taps"] == [-1]

    def test_rejects_wrong_sink_length(self, tmp_path):
        """sink 长度不对要报错，否则 token 0 会被错位替换喵。"""
        path = tmp_path / "c.safetensors"
        tensors = {
            "weight": torch.zeros(6, 4096, dtype=torch.float16),
            "mean_in": torch.zeros(6),
            "std_in": torch.ones(6),
            "mean_out": torch.zeros(4096),
            "std_out": torch.ones(4096),
            "sink": torch.zeros(4095),
        }
        save_file(tensors, str(path), metadata={"format": adapter.ADAPTER_FORMAT})
        with pytest.raises(ValueError, match="sink 长度应为 4096"):
            adapter.load_adapter(path)


class TestAdapterOn:
    """投影权重跟着 clip 设备走：CPU 零复制、GPU 搬一次后缓存。"""

    def test_cpu_returns_same_object(self, tmp_path):
        loaded = adapter.load_adapter(_write_adapter(tmp_path / "a.safetensors"))
        assert adapter.adapter_on(loaded, torch.device("cpu")) is loaded

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    def test_cuda_moves_and_caches(self, tmp_path):
        loaded = adapter.load_adapter(_write_adapter(tmp_path / "b.safetensors"))
        first = adapter.adapter_on(loaded, torch.device("cuda"))
        assert first["weight"].device.type == "cuda"
        assert first["mean_in"].device.type == "cuda"
        second = adapter.adapter_on(loaded, torch.device("cuda"))
        assert second is first, "第二次应命中缓存，不能重新搬运"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    def test_cpu_and_cuda_projection_agree(self, tmp_path):
        """同一份特征在 CPU 与 GPU 上投影，取 fp16 后应逐元素一致。"""
        d_in = 8
        gen = torch.Generator().manual_seed(0)
        tensors = {
            "weight": (torch.randn(d_in, 4096, generator=gen) * 0.02).half(),
            "mean_in": torch.randn(d_in, generator=gen),
            "std_in": torch.rand(d_in, generator=gen) + 0.5,
            "mean_out": torch.randn(4096, generator=gen),
            "std_out": torch.rand(4096, generator=gen) + 0.5,
        }
        path = tmp_path / "c.safetensors"
        save_file(tensors, str(path), metadata={"format": adapter.ADAPTER_FORMAT})
        loaded = adapter.load_adapter(path)

        feats = torch.randn(12, d_in, generator=gen)

        def project(device: torch.device) -> torch.Tensor:
            w = adapter.adapter_on(loaded, device)
            body = feats.to(device)
            z = (body - w["mean_in"]) / w["std_in"]
            return (z @ w["weight"] * w["std_out"] + w["mean_out"]).half().float()

        cpu_out = project(torch.device("cpu"))
        cuda_out = project(torch.device("cuda")).cpu()
        assert torch.equal(cpu_out, cuda_out), (
            f"fp16 后最大差 {(cpu_out - cuda_out).abs().max():.6g}"
        )


class TestProjectFeatures:
    """纯推理投影应在写盘前处理 batch、token 顺序与 sink 喵。"""

    def test_injects_sink_and_preserves_batch(self, tmp_path):
        """输入 `[B,T,d_in]`，期望 token 0 为 sink、其余 token 为投影值喵。"""
        loaded = adapter.load_adapter(_write_projection_adapter(tmp_path / "p.safetensors"))
        features = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        output = adapter.project_features(loaded, features)
        assert output.shape == (2, 3, 4096)
        assert output.dtype == torch.bfloat16
        assert torch.equal(output[:, 0].float(), torch.full((2, 4096), 7.0))
        expected = (
            torch.arange(4096, dtype=torch.float32)
            .half()
            .float()
            .bfloat16()
            .float()
        )
        assert torch.equal(output[:, 1].float(), expected.expand(2, -1))

    def test_rejects_wrong_input_width(self, tmp_path):
        """适配器输入宽度不一致时要给可读错误喵。"""
        loaded = adapter.load_adapter(_write_projection_adapter(tmp_path / "p.safetensors"))
        with pytest.raises(ValueError, match="抽头拼接"):
            adapter.project_features(loaded, torch.zeros(1, 2, 5))


def test_projection_cli_roundtrip_npy(tmp_path):
    """独立推理入口应从 npy 特征输出含 sink 的 4096 维 npy喵。"""
    import numpy as np
    from scripts.apply_projection import apply_projection_file

    feature_path = tmp_path / "features.npy"
    output_path = tmp_path / "condition.npy"
    np.save(feature_path, np.ones((2, 3, 4), dtype=np.float32))
    apply_projection_file(
        _write_projection_adapter(tmp_path / "p.safetensors"),
        feature_path,
        output_path,
    )
    result = np.load(output_path)
    assert result.shape == (2, 3, 4096)
    assert result.dtype == np.float32
    assert np.all(result[:, 0] == 7.0)


def test_moss_loader_wraps_merged_clip_with_projection(tmp_path, monkeypatch):
    """加载器应接收 merged 主干文件并套上训练后的投影喵。"""
    adapter_path = _write_projection_adapter(tmp_path / "projection_lora.safetensors")
    loader_calls = []

    class FakeInner:
        """提供层数的最低 CLIP 内部模型喵。"""

        num_layers = 24

    class FakeClip:
        """模拟官方 CLIP 返回对象喵。"""

        def __init__(self):
            """创建能定位内部模型的嵌套属性喵。"""
            self.cond_stage_model = types.SimpleNamespace(
                clip="inner", inner=FakeInner()
            )

        def clone(self, *args, **kwargs):
            """返回自身即可用于重复包装喵。"""
            return self

    fake_nodes = types.ModuleType("nodes")

    class CLIPLoader:
        """记录官方加载参数的替身喵。"""

        def load_clip(self, clip_name, type, device):
            """返回伪 CLIP 并记录调用喵。"""
            loader_calls.append((clip_name, type, device))
            return (FakeClip(),)

    fake_nodes.CLIPLoader = CLIPLoader
    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_full_path = lambda folder, name: str(adapter_path)
    fake_folder.get_filename_list = lambda folder: []
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)
    monkeypatch.delitem(sys.modules, "comfyui_node.loader", raising=False)
    loader_module = importlib.import_module("comfyui_node.loader")
    (loaded,) = loader_module.MossCLIPLoader().load(
        "merged_comfy.safetensors",
        "moss_image",
        "projection_lora.safetensors",
    )
    assert loader_calls == [("merged_comfy.safetensors", "moss_image", "default")]
    assert type(loaded).__name__ == "_ProjectedClip"
    assert loaded._adapter_path == str(adapter_path)

def test_projected_clip_reorders_comfy_ascending_taps_to_adapter_order(
    tmp_path, monkeypatch
):
    """ComfyUI 按层号升序返回抽头，降序 taps 必须在投影前重排回请求顺序喵。"""
    folder = types.ModuleType("folder_paths")
    monkeypatch.setitem(sys.modules, "folder_paths", folder)
    apply_module = importlib.import_module("comfyui_node.apply")

    path = _write_adapter(
        tmp_path / "descending.safetensors",
        d_in=12,
        meta={"format": adapter.ADAPTER_FORMAT, "taps": "0,-2,-4"},
    )
    captured = {}

    def fake_project(loaded, feats, *, device=None):
        """记录投影前的拼接特征并返回占位条件喵。"""
        captured["feats"] = feats.detach().clone()
        return feats.new_zeros(feats.shape[0], feats.shape[1], 4096)

    monkeypatch.setattr(apply_module, "project_features", fake_project)

    class FakeClip:
        """只需提供层数的最小 CLIP 替身喵。"""

        num_layers = 24

    clip = apply_module._ProjectedClip(FakeClip(), str(path), None)
    assert clip._layer_idx == [0, 23, 21]
    # ComfyUI 按升序层号返回：layer 0, layer 21, layer 23 三块喵
    blocks = [
        torch.full((1, 1, 1, 4), value)
        for value in (10.0, 20.0, 30.0)
    ]
    cond = torch.cat(blocks, dim=1)
    clip._project(cond)
    feats = captured["feats"]
    assert feats.shape == (1, 1, 12)
    assert torch.equal(feats[0, 0, 0:4], torch.full((4,), 10.0))   # tap 0 → layer 0
    assert torch.equal(feats[0, 0, 4:8], torch.full((4,), 30.0))   # tap -2 → layer 23
    assert torch.equal(feats[0, 0, 8:12], torch.full((4,), 20.0))  # tap -4 → layer 21

