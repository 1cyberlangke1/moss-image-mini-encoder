"""TPU 一次性自检：环境、挂载、对齐率、投影拟合、数值对比、LoRA 步喵。

输入:
    --student: 学生模型目录或 HF id。
    --limit: 投影拟合用多少条 prompt（默认 400，从语料尾部取最短）。
    --align-limit: 对齐率统计用多少条（默认 100）。
    --loRA-steps: LoRA 跑几步（默认 4）。
    --device: auto / xla / cuda / cpu。
输出:
    stdout 上一系列 `SELFCHECK <stage> key=value` 行，供人肉或脚本解析。
预期:
    每个阶段都用 try/except 包住，前一阶段失败不阻断后一阶段；
    任何阶段失败都会打印 `ok=0 err=<类型>` 而不是抛栈退出喵。
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def emit(stage: str, **values) -> None:
    """打印一行可解析的自检结果喵。"""
    parts = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"SELFCHECK {stage} {parts}", flush=True)


def stage_env() -> None:
    """环境：torch / torch_xla / XLA 设备与数量喵。"""
    import torch

    emit("env", torch=torch.__version__)
    try:
        import torch_xla
        import torch_xla.runtime as xr

        emit(
            "xla",
            version=getattr(torch_xla, "__version__", "unknown"),
            device_type=xr.device_type(),
            device_count=xr.global_device_count(),
            ordinal=xr.global_ordinal(),
        )
        import torch_xla.core.xla_model as xm

        device = xm.xla_device()
        emit("xla_device", device=str(device))
        left = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
        right = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
        product = (left @ right).float().sum().item()
        emit("xla_bf16_matmul", value=f"{product:.6f}")
    except Exception as error:  # noqa: BLE001 - 没有 XLA 就如实报告
        emit("xla", ok=0, err=type(error).__name__)


def stage_mount() -> list[dict]:
    """挂载：找到语料与教师分片，报告规模，返回全部 prompt 行喵。"""
    import numpy as np

    import train_projection as tp

    prompts = tp._find_prompts(Path("/kaggle/input"))
    rows = tp._load_rows(prompts)
    emit(
        "corpus",
        path=str(prompts),
        rows=len(rows),
        tokens=sum(int(r["n_tokens"]) for r in rows),
    )
    with tp.TeacherShardCache.open(Path("/kaggle/input"), prompts) as cache:
        emit(
            "teacher",
            n_prompts=cache.n_prompts,
            n_tokens=cache.n_tokens,
            d_out=cache.d_out,
            sink_norm=f"{float(np.linalg.norm(cache.sink)):.4f}",
        )
    return rows


def stage_alignment(model_path: Path, rows: list[dict], limit: int) -> None:
    """对齐率：forced_target_seg 的单 token / 多 token / 空段比例喵。"""
    from moss_small_encoder.tokenizer import MOSS_TEMPLATE
    from moss_small_encoder.train.cross_alignment import (
        _decode_ids,
        _encode_ids,
        load_donor_tokenizer,
        load_target_tokenizer,
    )

    donor = load_donor_tokenizer(model_path)
    target = load_target_tokenizer(None)
    single = multi = empty = total = 0
    for row in rows[-limit:]:
        text = MOSS_TEMPLATE.format(text=str(row["text"]).strip())
        target_ids = _encode_ids(target, text)
        total += len(target_ids)
        for token_id in target_ids:
            piece = _decode_ids(target, [token_id])
            sub = _encode_ids(donor, piece)
            if not sub:
                empty += 1
            elif len(sub) == 1:
                single += 1
            else:
                multi += 1
    emit(
        "alignment",
        target_tokens=total,
        single=single,
        multi=multi,
        empty=empty,
        single_ratio=f"{single / max(total, 1):.4f}",
    )


def stage_projection(model_path: Path, limit: int, device: str) -> tuple[float, dict]:
    """投影拟合：真跑一遍闭式解并导出，返回 tok/s 与元数据喵。"""
    import train_projection as tp

    output = Path("/kaggle/working/selfcheck_projection.safetensors")
    # 自检固定单进程：8 进程 torchrun+XLA 留给正式全量再开，
    # 这样这一阶段失败只说明单进程路径的问题喵
    os.environ["PROJECTION_NPROC"] = "1"
    argv = [
        "--input-root", "/kaggle/input",
        "--student", str(model_path),
        "--output", str(output),
        "--device", device,
        "--dtype", "bfloat16",
        "--limit-prompts", str(limit),
        "--limit-from", "tail",
        "--max-batch-tokens", "4096",
        "--max-batch-prompts", "16",
        "--max-padded-tokens", "8192",
        "--round-batches", "200",
        "--checkpoint-every", "0",
    ]
    started = time.perf_counter()
    code = tp.main(argv)
    seconds = time.perf_counter() - started
    from safetensors import safe_open

    with safe_open(str(output), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        shape = tuple(handle.get_tensor("weight").shape)
    tokens = int(meta.get("n_train_tokens", 0))
    emit(
        "projection",
        code=code,
        seconds=f"{seconds:.1f}",
        tokens=tokens,
        tok_s=f"{tokens / max(seconds, 1e-9):.1f}",
        shape=str(shape),
    )
    return tokens / max(seconds, 1e-9), meta


def stage_numeric(model_path: Path, rows: list[dict]) -> None:
    """数值：同一批输入在 XLA 与 CPU 上前向，比较隐状态差异喵。"""
    import numpy as np
    import torch

    import train_projection as tp
    from moss_small_encoder.tokenizer import MOSS_TEMPLATE
    from moss_small_encoder.train.cross_alignment import load_donor_tokenizer, tokenizer_pad_id

    donor = load_donor_tokenizer(model_path)
    pad_id = tokenizer_pad_id(donor)
    texts = [MOSS_TEMPLATE.format(text=str(r["text"]).strip()) for r in rows[-8:]]
    ids = [donor.encode(t, add_special_tokens=False).ids for t in texts]
    width = max(len(row) for row in ids)
    input_ids = torch.full((len(ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), width), dtype=torch.bool)
    for index, row in enumerate(ids):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, : len(row)] = True
    taps = (0, -2, -4)
    xla_device = torch.device("xla")
    cpu_device = torch.device("cpu")
    on_xla = tp.AutoStudent(model_path, xla_device, torch.bfloat16)
    on_cpu = tp.AutoStudent(model_path, cpu_device, torch.float32)
    with torch.inference_mode():
        h_xla = on_xla.hidden(input_ids.to(xla_device), mask.to(xla_device), taps).float().cpu()
        h_cpu = on_cpu.hidden(input_ids, mask, taps).float()
    diff = (h_xla - h_cpu).abs()
    a = h_xla.flatten()
    b = h_cpu.flatten()
    cosine = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
    emit(
        "numeric",
        shape=str(tuple(h_xla.shape)),
        max_abs=f"{float(diff.max()):.6f}",
        mean_abs=f"{float(diff.mean()):.6f}",
        cosine=f"{cosine:.6f}",
    )


def stage_lora(model_path: Path, steps: int) -> None:
    """LoRA：在 TPU 上真跑几步联合训练，报告 loss 与 tok/s喵。"""
    import train_lora as tl

    output = Path("/kaggle/working/selfcheck_lora")
    argv = [
        "--input-root", "/kaggle/input",
        "--student", str(model_path),
        "--output-dir", str(output),
        "--device", "xla",
        "--dtype", "bfloat16",
        "--limit-prompts", "200",
        "--limit-from", "tail",
        "--batch-tokens", "2048",
        "--max-batch-prompts", "8",
        "--max-padded-tokens", "4096",
        "--grad-accum", "1",
        "--max-steps", str(steps),
        "--save-every", "0",
        "--epochs", "1",
        "--rank", "16",
        "--alpha", "32",
    ]
    started = time.perf_counter()
    code = tl.main(argv)
    seconds = time.perf_counter() - started
    log = output / "train.log"
    tail = log.read_text(encoding="utf-8").strip().splitlines()[-1] if log.is_file() else ""
    emit("lora", code=code, seconds=f"{seconds:.1f}", last=tail.replace(" ", "_"))


def main() -> int:
    """顺序执行各阶段，任何一段失败都只标记不中断喵。"""
    student = os.environ.get("SELFCHECK_STUDENT", "/kaggle/input/models/cyberlangke/lfm2-350m/transformers/default/1")
    limit = int(os.environ.get("SELFCHECK_LIMIT", "400"))
    align_limit = int(os.environ.get("SELFCHECK_ALIGN", "100"))
    lora_steps = int(os.environ.get("SELFCHECK_LORA_STEPS", "4"))
    device = os.environ.get("SELFCHECK_DEVICE", "xla")
    model_path = Path(student)
    if not model_path.is_dir():
        from huggingface_hub import snapshot_download

        model_path = Path(snapshot_download(student, token=os.environ.get("HF_TOKEN") or None))
    emit("start", student=str(model_path), limit=limit, device=device)

    for name, call in (("env", stage_env),):
        try:
            call()
        except Exception as error:  # noqa: BLE001
            emit(name, ok=0, err=type(error).__name__)

    rows: list[dict] = []
    try:
        rows = stage_mount()
    except Exception as error:  # noqa: BLE001
        emit(
            "mount",
            ok=0,
            err=type(error).__name__,
            where=traceback.format_exc(limit=2).replace(" ", "_")[:300],
        )

    if rows:
        try:
            stage_alignment(model_path, rows, min(align_limit, len(rows)))
        except Exception as error:  # noqa: BLE001
            emit("alignment", ok=0, err=type(error).__name__)
        try:
            stage_numeric(model_path, rows)
        except Exception as error:  # noqa: BLE001
            emit("numeric", ok=0, err=type(error).__name__)
        try:
            stage_projection(model_path, limit, device)
        except Exception as error:  # noqa: BLE001
            emit("projection", ok=0, err=type(error).__name__, where=traceback.format_exc(limit=2).replace(" ", "_")[:300])
        try:
            stage_lora(model_path, lora_steps)
        except Exception as error:  # noqa: BLE001
            emit("lora", ok=0, err=type(error).__name__, where=traceback.format_exc(limit=2).replace(" ", "_")[:300])
    emit("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
