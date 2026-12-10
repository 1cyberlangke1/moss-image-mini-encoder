"""LoRA 所需的可微投影、tap 捕获与 MOSS 功能损失喵。"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable, Iterator, Sequence
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .export import save_linear
from .ridge import RidgeSolution


class AffineProjection(torch.nn.Module):
    """与 ComfyUI 六张量完全同构的可训练线性投影喵。"""

    def __init__(
        self,
        weight: torch.Tensor,
        mean_in: torch.Tensor,
        std_in: torch.Tensor,
        mean_out: torch.Tensor,
        std_out: torch.Tensor,
        sink: torch.Tensor,
    ) -> None:
        """输入六张量，输出可训练 W 与冻结统计量的投影模块喵。"""
        super().__init__()
        self.weight = torch.nn.Parameter(weight.float().contiguous())
        self.register_buffer("mean_in", mean_in.float().contiguous())
        self.register_buffer("std_in", std_in.float().contiguous())
        self.register_buffer("mean_out", mean_out.float().contiguous())
        self.register_buffer("std_out", std_out.float().contiguous())
        self.register_buffer("sink", sink.float().contiguous())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """把 `[B,T,d_in]` 的 tap 拼接特征投影成 `[B,T,4096]`喵。"""
        if features.ndim != 3:
            raise ValueError(f"features 需要 [B,T,D]，实际 {tuple(features.shape)}喵")
        if int(features.shape[-1]) != int(self.weight.shape[0]):
            raise ValueError(
                f"tap 特征 {int(features.shape[-1])} 维与投影 {int(self.weight.shape[0])} 维不符喵"
            )
        work = features.float()
        normalized = (work[:, 1:] - self.mean_in) / self.std_in
        body = normalized @ self.weight * self.std_out + self.mean_out
        if features.dtype == torch.bfloat16:
            body = body.to(features.dtype).float()
        head = self.sink.view(1, 1, -1).expand(work.shape[0], 1, -1)
        return torch.cat([head, body], dim=1)


def _find_layers_and_norm(model: torch.nn.Module):
    """定位常见 HuggingFace 主干中的 layers 与 final norm喵。

    输入:
        model: 原始主干或 PEFT 包装后的模型。
    输出:
        `(layers, norm)`，前者是 `ModuleList`，后者是最后一层归一化模块。
    预期:
        不同家族的末层归一化名字不同（Llama 叫 `norm`，LFM2 叫 `embedding_norm`），
        这里逐个名字尝试，避免只认一种写法导致 tap hook 装不上喵。
    """
    candidates = [model]
    if hasattr(model, "model"):
        candidates.append(model.model)
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        candidates.append(model.base_model.model)
    norm_names = ("norm", "embedding_norm", "final_norm", "ln_f")
    for candidate in candidates:
        layers = getattr(candidate, "layers", None)
        if layers is None:
            continue
        for name in norm_names:
            norm = getattr(candidate, name, None)
            if isinstance(norm, torch.nn.Module):
                return layers, norm
    for module in model.modules():
        layers = getattr(module, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList):
            continue
        for name in norm_names:
            norm = getattr(module, name, None)
            if isinstance(norm, torch.nn.Module):
                return layers, norm
    raise ValueError("无法从模型定位 layers/norm，tap hooks 无法安装喵")


@contextmanager
def capture_taps(
    model: torch.nn.Module, taps: tuple[int, ...]
) -> Iterator[dict[int, torch.Tensor]]:
    """临时捕获 hidden_states 口径的 tap，退出时移除全部 hooks喵。"""
    layers, norm = _find_layers_and_norm(model)
    n_layers = len(layers)
    captured: dict[int, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def normalized(tap: int) -> int:
        """把负下标转成 hidden_states 的正下标喵。"""
        return n_layers + 1 + tap if tap < 0 else tap

    for original in dict.fromkeys(int(value) for value in taps):
        index = normalized(original)
        if index < 0 or index > n_layers:
            raise ValueError(f"tap {original} 超出模型 hidden_states 范围喵")

        def record_pre(_module, inputs, tap=original):
            """记录 embedding 输入到当前 tap，默认参数绑定正确下标喵。"""
            captured[tap] = inputs[0]

        def record_output(_module, _inputs, output, tap=original):
            """记录层输出到当前 tap，默认参数绑定正确下标喵。"""
            captured[tap] = output[0] if isinstance(output, tuple) else output

        if index == 0:
            handles.append(layers[0].register_forward_pre_hook(record_pre))
        elif 1 <= index < n_layers:
            handles.append(layers[index - 1].register_forward_hook(record_output))
        elif index == n_layers:
            handles.append(norm.register_forward_hook(record_output))
        else:
            raise ValueError(f"tap {original} 没有对应层喵")
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def enable_block_checkpointing(module: torch.nn.Module, attribute: str = "blocks") -> int:
    """给文本嵌入器的每个 block 套上激活检查点喵。

    输入:
        module: MOSS 文本嵌入器（`_TextProjection`），其 `blocks` 是 `ModuleList`。
        attribute: block 列表所在的属性名。
    输出:
        被包装的 block 数量；结构不符时返回 0。
    预期:
        训练态下前向不再保留每层激活，反向按需重算，峰值显存按层数下降；
        推理态（`torch.no_grad()` 里）直接走原实现，避免无意义的重算开销喵。
    """
    from torch.utils.checkpoint import checkpoint

    blocks = getattr(module, attribute, None)
    if not isinstance(blocks, torch.nn.ModuleList):
        return 0
    wrapped_count = 0
    for block in blocks:
        original = block.forward

        def wrapped(*args, _fn=original, **kwargs):
            """按是否需要梯度决定是否走检查点喵。"""
            if not torch.is_grad_enabled():
                return _fn(*args, **kwargs)
            return checkpoint(_fn, *args, use_reentrant=False, **kwargs)

        block.forward = wrapped
        wrapped_count += 1
    return wrapped_count


def functional_projection_loss(
    text_embedder: torch.nn.Module,
    projected: torch.Tensor,
    teacher: torch.Tensor,
    body_mask: torch.Tensor,
    rope_factory: Callable[[int, torch.device], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """在学生与教师 MOSS text_embedder 输出正文上计算 0.5×MSE+余弦 loss喵。"""
    if projected.shape != teacher.shape:
        raise ValueError(
            f"学生投影 {tuple(projected.shape)} 与教师 {tuple(teacher.shape)} 形状不同喵"
        )
    if projected.ndim != 3 or body_mask.shape != projected.shape[:2]:
        raise ValueError("projected 需为 [B,T,D]，body_mask 需为 [B,T]喵")
    parameter = next(text_embedder.parameters(), None)
    dtype = parameter.dtype if parameter is not None else projected.dtype
    rope = rope_factory(int(projected.shape[1]), projected.device)
    student_features = text_embedder(projected.to(dtype), rope)
    with torch.no_grad():
        teacher_features = text_embedder(teacher.to(dtype), rope).detach().float()
    selected_student = student_features[body_mask].float()
    selected_teacher = teacher_features[body_mask]
    if selected_student.numel() == 0:
        raise ValueError("正文 mask 没有任何 token喵")
    mse = F.mse_loss(selected_student, selected_teacher)
    valid_norm = (
        selected_student.square().sum(-1) > 0
    ) & (selected_teacher.square().sum(-1) > 0)
    cosine = (
        F.cosine_similarity(
            selected_student[valid_norm], selected_teacher[valid_norm], dim=-1
        ).mean()
        if bool(valid_norm.any())
        else projected.new_tensor(1.0)
    )
    loss = 0.5 * mse + 2.0 * (1.0 - cosine)
    return loss, cosine.detach()


def load_moss_text_embedder(
    model_root: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.nn.Module, Callable[[int, torch.device], torch.Tensor]]:
    """只加载 MOSS DiT 的冻结 text_embedder 与 RoPE，避免加载整条 DiT喵。"""
    model_root = Path(model_root)
    code_path = model_root / "pipeline_moss_image.py"
    config_path = model_root / "transformer" / "config.json"
    if not code_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"{model_root} 需要 pipeline_moss_image.py 和 transformer/config.json喵"
        )
    spec = importlib.util.spec_from_file_location(
        "moss_image_training_components", code_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法导入 {code_path}喵")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_embedder = module._TextProjection(
        int(config["text_dim"]),
        int(config["dim"]),
        int(config["ffn_dim"]),
        int(config["num_heads"]),
    )
    state: dict[str, torch.Tensor] = {}
    shards = sorted((model_root / "transformer").glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"{model_root}/transformer 没有 safetensors喵")
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("text_embedder."):
                    state[key.removeprefix("text_embedder.")] = handle.get_tensor(key)
    if not state:
        raise ValueError("MOSS transformer 中找不到 text_embedder 权重喵")
    text_embedder.load_state_dict(state, strict=True)
    text_embedder.to(device=device, dtype=dtype).eval()
    text_embedder.requires_grad_(False)
    rope = module._RoPE(
        int(config["dim"]) // int(config["num_heads"]),
        float(config.get("rope_base", 10000.0)),
    ).to(device)

    def rope_factory(length: int, target_device: torch.device) -> torch.Tensor:
        """生成纯文本 0..length-1 的 MOSS RoPE喵。"""
        return rope(0, 0, length, target_device)

    return text_embedder, rope_factory


class FunctionalStudentModel(torch.nn.Module):
    """把文本主干、多 tap 捕获和可训练投影合成一个 DDP 单元喵。"""

    def __init__(
        self,
        text_model: torch.nn.Module,
        projection: AffineProjection,
        taps: tuple[int, ...],
    ) -> None:
        """保存可训练主干与投影，并把 taps 顺序固定在模型内部喵。"""
        super().__init__()
        self.text_model = text_model
        self.projection = projection
        self.taps = taps

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        gather_indices: torch.Tensor | None = None,
        overlap_matrix: torch.Tensor | None = None,
        donor_lengths: Sequence[int] | None = None,
        alignments: Sequence[
            tuple[torch.Tensor | None, torch.Tensor | None, int]
        ]
        | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """返回带 sink 的 `[B,T,4096]` 学生条件喵。

        输入:
            input_ids/attention_mask: 右 padding 后的 `[B,T_donor]` 学生输入。
            gather_indices/overlap_matrix: 单条 prompt 的对齐方式，二选一。
            donor_lengths: 批量模式下每条 prompt 的真实学生 token 数。
            alignments: 批量模式下每条的 `(gather, overlap, target_length)`。
        输出:
            单条模式返回 `[B,T_target,4096]`；批量模式返回
            `(students, body_mask)`，`body_mask` 为 `[B,T_target]`，已排除
            padding 与 token0 sink。
        预期:
            批量模式只对每条真实 token 做 gather/重采样，再补齐到同一长度；
            padding 位置不会进入 loss喵。
        """
        with capture_taps(self.text_model, self.taps) as captured:
            self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        missing = [tap for tap in self.taps if tap not in captured]
        if missing:
            raise RuntimeError(f"没有捕获到 taps {missing}喵")
        features = torch.cat([captured[tap] for tap in self.taps], dim=-1)
        # 训练态下 tap 必须带梯度，否则主干 LoRA 收不到梯度，DDP 只会报「参数未参与 loss」喵
        if self.training and torch.is_grad_enabled() and not features.requires_grad:
            raise RuntimeError(
                "tap 特征不带梯度：checkpointing 把首次前向放进了 no_grad，"
                "主干 LoRA 无法训练喵"
            )
        if alignments is not None:
            if donor_lengths is None:
                raise ValueError("批量对齐需要 donor_lengths喵")
            max_target = max(target for _, _, target in alignments)
            padded = features.new_zeros(
                (features.shape[0], max_target, features.shape[-1])
            )
            body_mask = torch.zeros(
                (features.shape[0], max_target),
                dtype=torch.bool,
                device=features.device,
            )
            for row, (gather, overlap, target) in enumerate(alignments):
                row_features = features[row, : int(donor_lengths[row])]
                if gather is not None:
                    row_aligned = row_features.index_select(
                        0, gather.to(features.device)
                    )
                elif overlap is not None:
                    row_aligned = (
                        overlap.to(
                            device=features.device, dtype=features.dtype
                        )
                        @ row_features
                    )
                else:
                    raise ValueError(
                        "批量对齐缺少 gather_indices 或 overlap_matrix喵"
                    )
                if int(row_aligned.shape[0]) != int(target):
                    raise ValueError(
                        f"第 {row} 条对齐后 {int(row_aligned.shape[0])} token，"
                        f"预期 {int(target)}喵"
                    )
                padded[row, : int(target)] = row_aligned
                body_mask[row, : int(target)] = True
            projected = self.projection(padded)
            body_mask[:, 0] = False
            return projected, body_mask
        if gather_indices is not None and overlap_matrix is not None:
            raise ValueError("gather_indices 和 overlap_matrix 只能给一个喵")
        if gather_indices is not None:
            features = features.index_select(1, gather_indices)
        elif overlap_matrix is not None:
            features = torch.matmul(
                overlap_matrix.to(
                    device=features.device, dtype=features.dtype
                ),
                features,
            )
        return self.projection(features)


def pad_flat_rows(flat: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
    """把按 prompt 首尾相接的 `[sum(T),D]` 填回 `[B,max(T),D]`喵。"""
    if flat.ndim != 2:
        raise ValueError(f"flat 需要二维，实际 {tuple(flat.shape)}喵")
    values = [int(length) for length in lengths]
    if any(length <= 0 for length in values):
        raise ValueError("每行 token 数必须为正喵")
    if sum(values) != int(flat.shape[0]):
        raise ValueError(
            f"lengths 和为 {sum(values)}，flat 有 {flat.shape[0]} 行喵"
        )
    output = flat.new_zeros((len(values), max(values), flat.shape[1]))
    offset = 0
    for row, length in enumerate(values):
        output[row, :length] = flat[offset : offset + length]
        offset += length
    return output


def load_projection_adapter(path: Path) -> tuple[AffineProjection, dict]:
    """读取六张量投影并构造可微 LoRA 联合投影喵。"""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        required = {
            "weight",
            "mean_in",
            "std_in",
            "mean_out",
            "std_out",
            "sink",
        }
        missing = required - keys
        if missing:
            raise ValueError(f"{path} 缺少投影张量 {sorted(missing)}喵")
        tensors = {name: handle.get_tensor(name) for name in required}
        metadata = dict(handle.metadata() or {})
    projection = AffineProjection(
        tensors["weight"],
        tensors["mean_in"],
        tensors["std_in"],
        tensors["mean_out"],
        tensors["std_out"],
        tensors["sink"],
    )
    return projection, metadata


def save_projection_adapter(
    path: Path,
    projection: AffineProjection,
    metadata: dict,
) -> None:
    """把联合训练后的投影写回六张量 ComfyUI 适配器喵。"""
    solution = RidgeSolution(
        W=projection.weight.detach().float().cpu().numpy(),
        mean_in=projection.mean_in.float().cpu().numpy(),
        std_in=projection.std_in.float().cpu().numpy(),
        mean_out=projection.mean_out.float().cpu().numpy(),
        std_out=projection.std_out.float().cpu().numpy(),
        lam=float(metadata.get("ridge_lambda", 0.0)),
        n_tokens=int(metadata.get("n_train_tokens", 0)),
    )
    save_linear(
        Path(path),
        solution,
        meta=metadata,
        sink=projection.sink.float().cpu().numpy(),
    )


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """只收集 LoRA 与投影的可训练张量，避免保存整个主干喵。"""
    return {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state_dict(
    model: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    """在 DDP 包装前恢复可训练张量，并拒绝配置不匹配喵。"""
    current = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    unexpected = set(state) - current
    if unexpected:
        sample = sorted(unexpected)[:3]
        raise ValueError(f"checkpoint 有 {len(unexpected)} 个未知可训练键，例如 {sample}喵")
    missing = current - set(state)
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"checkpoint 缺 {len(missing)} 个可训练键，例如 {sample}喵")
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def export_text_lora(
    peft_model: torch.nn.Module,
    path: Path,
    rank: int,
    alpha: int,
) -> None:
    """导出 ComfyUI 可临时挂载的文本 LoRA 单文件喵。

    Args:
        peft_model: 尚未合并的 PEFT 文本模型喵。
        path: 目标 `.safetensors` 路径喵。
        rank: LoRA rank喵。
        alpha: LoRA alpha喵。

    Returns:
        None喵。

    Raises:
        ValueError: 模型中没有成对 LoRA 张量喵。
    """
    tensors: dict[str, torch.Tensor] = {}
    for key, value in peft_model.state_dict().items():
        marker = ".lora_A" if ".lora_A" in key else ".lora_B" if ".lora_B" in key else None
        if marker is None:
            continue
        module = key.split(marker, 1)[0]
        module = module.removeprefix("base_model.model.")
        suffix = "lora_A" if marker == ".lora_A" else "lora_B"
        tensors[f"te_lora.{module}.{suffix}"] = (
            value.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        )
    if not tensors:
        raise ValueError("模型中没有可导出的 LoRA 张量喵")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(path),
        metadata={
            "format": "moss_text_lora_v1",
            "has_te_lora": "true",
            "lora_rank": str(rank),
            "lora_alpha": str(alpha),
        },
    )


def export_merged_weights(
    peft_model: torch.nn.Module,
    student_source: Path,
    merged_dir: Path,
    comfy_file: Path,
) -> None:
    """合并 LoRA，保存 HF 目录和带 VLM 前缀的单文件完整权重喵。"""
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tensors = {
        f"model.language_model.{name}": value.detach().cpu().contiguous()
        for name, value in merged.state_dict().items()
    }
    comfy_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(comfy_file),
        metadata={"format": "moss_qwen35_merged_text_encoder_v1"},
    )
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        source = Path(student_source) / filename
        if source.is_file():
            (merged_dir / filename).write_bytes(source.read_bytes())
