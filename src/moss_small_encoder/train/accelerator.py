"""跨 CUDA / XLA(TPU) / CPU 的设备与同步抽象喵。

输入: 无全局状态，全部按需探测。
输出: 设备解析、同步、缓存清理、显存读数、集合通信后端四类函数。
预期: 有 torch_xla 且拿到 TPU 时返回 `xla` 设备；否则沿用 cuda / cpu。
      所有函数在缺少 torch_xla 的环境里都能安全调用，方便 CPU 单测喵。
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch


def xla_available() -> bool:
    """判断当前环境是否有可用的 torch_xla 与 XLA 设备喵。"""
    try:
        import torch_xla.core.xla_model as xm  # noqa: F401
    except Exception:  # noqa: BLE001 - 没装 torch_xla 是常态
        return False
    try:
        import torch_xla.runtime as xr

        return xr.device_type() in {"TPU", "GPU", "CPU"}
    except Exception:  # noqa: BLE001
        return False


def resolve_device(prefer: str = "auto") -> torch.device:
    """按优先级解析训练设备喵。

    输入:
        prefer: `auto` / `cuda` / `xla` / `cpu`。
    输出:
        torch.device，`xla` 设备用 `torch.device("xla")` 表示。
    预期:
        `auto` 先看 XLA(TPU)，再看 CUDA，最后 CPU；显式指定但不可用时回退并
        保持不抛异常，避免把「没卡」变成启动失败喵。
    """
    choice = (prefer or "auto").lower()
    if choice == "xla":
        if xla_available():
            return torch.device("xla")
        choice = "auto"
    if choice == "cuda":
        return torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if choice == "cpu":
        return torch.device("cpu")
    if xla_available():
        return torch.device("xla")
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


def is_xla(device: torch.device) -> bool:
    """判断设备是否为 XLA 设备喵。"""
    return device.type == "xla"


def device_count(prefer: str = "auto") -> int:
    """返回可用的加速器数量，用于决定起几个进程喵。

    输入:
        prefer: `auto` / `cuda` / `xla` / `cpu`。
    输出:
        设备个数；没有可用加速器时返回 0，调用方据此保持单进程喵。
    预期:
        XLA 用 `torch_xla.runtime.global_device_count()`（TPU v3-8 为 8）；
        CUDA 用 `torch.cuda.device_count()`；`cpu` 固定返回 0 表示不该并行喵。
    """
    choice = (prefer or "auto").lower()
    if choice == "cpu":
        return 0
    if choice in ("auto", "xla") and xla_available():
        try:
            import torch_xla.runtime as xr

            return int(xr.global_device_count())
        except Exception:  # noqa: BLE001 - 读不到就当作没有 XLA
            pass
    if choice in ("auto", "cuda") and torch.cuda.is_available():
        return int(torch.cuda.device_count())
    return 0


def synchronize(device: torch.device) -> None:
    """等待设备上已排队的计算完成喵。

    输入/输出: 设备；无返回值。
    预期: XLA 需要显式 `mark_step` 才会真正执行，CUDA 用 synchronize；
          CPU 直接返回喵。
    """
    if is_xla(device):
        try:
            import torch_xla.core.xla_model as xm

            xm.mark_step()
        except Exception:  # noqa: BLE001
            return
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def empty_cache(device: torch.device) -> None:
    """释放缓存喵；XLA 没有显式缓存回收接口，按空操作处理喵。"""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def max_memory_gib(device: torch.device) -> float | None:
    """读峰值显存，读不到就返回 None 喵。"""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024**3)
    return None


def reset_peak_memory(device: torch.device) -> None:
    """重置峰值统计喵；XLA 无对应接口时静默跳过喵。"""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def collective_backend(device: torch.device) -> str:
    """返回进程组后端：XLA 用 `xla`，CUDA 用 `nccl` 之外的小数据场景仍走 gloo喵。"""
    if is_xla(device):
        return "xla"
    return "gloo"


def ensure_xla_backend() -> None:
    """注册 torch_xla 的分布式后端喵。

    输入/输出: 无。
    预期: `torch.distributed.init_process_group("xla")` 需要先注册后端实现，
          这里做一次幂等注册；没有 torch_xla 时直接返回喵。
    """
    if not xla_available():
        return
    try:
        import torch_xla.distributed.xla_backend  # noqa: F401
    except Exception:  # noqa: BLE001
        return


def to_device(value: Any, device: torch.device) -> Any:
    """把张量搬到目标设备，非张量原样返回喵。"""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def autocast(device: torch.device, dtype: torch.dtype, enabled: bool):
    """返回混合精度上下文管理器喵。

    输入:
        device: 训练设备。
        dtype: 目标精度（bfloat16 / float32）。
        enabled: 是否启用 AMP。
    输出:
        可直接 `with` 的上下文管理器。
    预期:
        CUDA / CPU 走 `torch.autocast`；XLA 上模型权重本身已是 bf16，
        再套一层 autocast 只会放大编译图并拖慢 TPU，直接返回空上下文喵。
    """
    if device.type == "xla":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)
