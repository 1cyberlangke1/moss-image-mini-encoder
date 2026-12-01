"""独立加载六张量适配器并投影 npy 特征。

输入: `.safetensors` 适配器与一维 token 或三维 batch 特征的 `.npy`。
输出: 含 teacher token 0 sink 的 4096 维 float32 `.npy`。
预期: 与 ComfyUI `_ProjectedClip` 共用同一个 `project_features` 实现喵。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from comfyui_node.adapter import load_adapter, project_features


def apply_projection_file(
    adapter_path: Path,
    input_path: Path,
    output_path: Path,
    device: str = "cpu",
) -> np.ndarray:
    """读取 npy 特征、执行适配器投影并返回 float32 条件喵。"""
    features = np.load(input_path, allow_pickle=False)
    if features.ndim not in (2, 3):
        raise ValueError(f"输入特征需要 [T,D] 或 [B,T,D]，实际 {features.shape}喵")
    loaded = load_adapter(adapter_path)
    tensor = torch.from_numpy(np.ascontiguousarray(features)).to(
        device=torch.device(device), dtype=torch.float32
    )
    with torch.inference_mode():
        projected = project_features(loaded, tensor).float().cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, projected, allow_pickle=False)
    return projected


def main() -> int:
    """解析命令行并写出投影后的 npy喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = apply_projection_file(
        args.adapter, args.input, args.output, args.device
    )
    print(
        f"已写出 {args.output}：{tuple(result.shape)}，dtype={result.dtype}喵",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
