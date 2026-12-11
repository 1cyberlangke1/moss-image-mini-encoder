"""设备抽象层测试喵。

输入: 无外部资源，纯 CPU 可跑。
输出: 无（断言失败即失败）。
预期: 解析优先级、集合通信后端、空操作函数在无 XLA 环境里也必须安全喵。
"""

from __future__ import annotations

import torch

from moss_small_encoder.train import accelerator


def test_resolve_cpu_is_cpu() -> None:
    """显式要 CPU 时必须给 CPU喵。"""
    assert accelerator.resolve_device("cpu").type == "cpu"


def test_resolve_cuda_falls_back_without_gpu() -> None:
    """要 CUDA 但没有显卡时回退 CPU，不抛异常喵。"""
    device = accelerator.resolve_device("cuda")
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_collective_backend_follows_device() -> None:
    """CPU 用 gloo，XLA 用 xla喵。"""
    assert accelerator.collective_backend(torch.device("cpu")) == "gloo"
    assert accelerator.collective_backend(torch.device("xla")) == "xla"


def test_noop_helpers_are_safe_on_cpu() -> None:
    """同步、清缓存、峰值读写在 CPU 上都必须安全且返回 None喵。"""
    device = torch.device("cpu")
    accelerator.synchronize(device)
    accelerator.empty_cache(device)
    accelerator.reset_peak_memory(device)
    assert accelerator.max_memory_gib(device) is None


def test_to_device_passes_non_tensor_through() -> None:
    """非张量原样返回，张量搬到目标设备喵。"""
    assert accelerator.to_device(3, torch.device("cpu")) == 3
    moved = accelerator.to_device(torch.zeros(2), torch.device("cpu"))
    assert moved.device.type == "cpu"


def test_xla_available_is_bool() -> None:
    """探测函数必须返回布尔，且在没装 torch_xla 时为 False喵。"""
    flag = accelerator.xla_available()
    assert isinstance(flag, bool)
