"""在双卡 Ridge 统计上拟合多种闭式投影，并保持现有六张量契约喵。"""

from __future__ import annotations

import torch

from .ridge import RidgeAccumulator, RidgeSolution


def reduce_accumulator(accumulator: RidgeAccumulator) -> RidgeAccumulator:
    """在 CPU 上把各 rank 的充分统计量做一次 SUM all-reduce喵。

    输入:
        accumulator: 本 rank 已累加的统计量，张量可能在 GPU 上。
    输出:
        统计量已完成跨 rank 求和并留在 CPU；后续求解与写盘都在 CPU 完成。
    预期:
        集合通信只走 gloo 和主机内存，不初始化 NCCL，
        GPU 驱动不参与收尾通信喵。
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return accumulator
    for name in ("xx", "xy", "sx", "sy", "sx2", "sy2"):
        tensor = getattr(accumulator, name)
        if tensor is not None:
            host = tensor.detach().to("cpu")
            torch.distributed.all_reduce(host, op=torch.distributed.ReduceOp.SUM)
            setattr(accumulator, name, host)
    count = torch.tensor(float(accumulator.n), dtype=torch.float64)
    torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
    accumulator.n = int(count.item())
    return accumulator


def _with_ridge_norm(
    accumulator: RidgeAccumulator, solution: RidgeSolution
) -> RidgeSolution:
    """缩放标准化权重，使训练集预测总方差贴近教师总方差喵。"""
    if accumulator.cxx is None:
        accumulator.prepare()
    weight = torch.from_numpy(solution.W).to(
        device=accumulator.cxx.device, dtype=torch.float64
    )
    std_out = torch.from_numpy(solution.std_out).to(
        device=accumulator.cxx.device, dtype=torch.float64
    )
    output_variance = torch.sum(weight * (accumulator.cxx @ weight), dim=0)
    projected_total = float(
        (accumulator.n * torch.sum(output_variance * std_out.square())).item()
    )
    target_total = float(
        (
            accumulator.sy2.sum()
            - accumulator.sy.square().sum() / max(accumulator.n, 1)
        ).item()
    )
    if projected_total <= 1e-30:
        raise ValueError("ridge_norm 的预测方差为零，无法缩放喵")
    scale = (target_total / projected_total) ** 0.5
    return RidgeSolution(
        W=(solution.W.astype("float64") * scale).astype("float32"),
        mean_in=solution.mean_in,
        std_in=solution.std_in,
        mean_out=solution.mean_out,
        std_out=solution.std_out,
        lam=solution.lam,
        n_tokens=solution.n_tokens,
    )


def _fit_procrustes(accumulator: RidgeAccumulator) -> RidgeSolution:
    """从中心化交叉协方差求正交旋转与最优全局尺度喵。"""
    accumulator.prepare()
    cxy = accumulator.cxy
    if cxy is None:
        raise RuntimeError("Ridge 累加器没有生成中心化交叉协方差喵")
    device = cxy.device
    std_in = accumulator.std_in
    std_out = accumulator.std_out
    cross_cov = (
        cxy.to(torch.float64)
        * torch.outer(std_in, std_out).to(torch.float64)
        * accumulator.n
    ).cpu()
    u, singular, vh = torch.linalg.svd(cross_cov, full_matrices=False)
    rotation = u @ vh
    centered_in = (
        accumulator.cxx.to(torch.float64)
        * torch.outer(std_in, std_in).to(torch.float64)
        * accumulator.n
    ).cpu()
    if rotation.shape[0] <= rotation.shape[1]:
        denominator = float(centered_in.diagonal().sum().item())
    else:
        denominator = float(
            torch.sum(rotation * (centered_in @ rotation)).item()
        )
    scale = float(singular.sum().item() / denominator) if denominator > 1e-30 else 1.0
    return RidgeSolution(
        W=(rotation * scale).float().numpy(),
        mean_in=accumulator.mean_in.float().cpu().numpy(),
        std_in=torch.ones_like(accumulator.std_in).float().cpu().numpy(),
        mean_out=accumulator.mean_out.float().cpu().numpy(),
        std_out=torch.ones_like(accumulator.std_out).float().cpu().numpy(),
        lam=0.0,
        n_tokens=accumulator.n,
    )


def fit_projection(
    accumulator: RidgeAccumulator,
    method: str = "ridge",
    ridge_lambda: float = 1e2,
) -> RidgeSolution:
    """根据方法生成统一的标准化线性解喵。"""
    normalized = method.lower()
    if normalized == "ridge":
        if ridge_lambda < 0:
            raise ValueError("ridge_lambda 必须非负喵")
        return accumulator.solve(float(ridge_lambda))
    if normalized == "ridge_norm":
        return _with_ridge_norm(accumulator, accumulator.solve(float(ridge_lambda)))
    if normalized == "procrustes":
        return _fit_procrustes(accumulator)
    raise ValueError(f"未知投影方法 {method!r}，可选 ridge/ridge_norm/procrustes喵")
