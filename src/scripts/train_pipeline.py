"""投影 → LoRA 串联训练：先拟合闭式投影，再接着训文本 LoRA喵。

输入:
    两段 JSON 规格：`--projection-json` 与 `--lora-json`，键名与两段脚本的
    命令行参数同义（下划线写法）。
输出:
    先写投影适配器（六张量），再用它当初始投影训 LoRA，最后导出 LoRA、
    合并权重与日志。
预期:
    两段各自保留断点能力：投影走 Ridge 统计量，LoRA 走 checkpoint；
    任一段失败立即返回非零，不带着坏投影继续训 LoRA喵。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

DEFAULT_LORA_TARGETS = "q_proj,k_proj,v_proj,out_proj,w1,w2,w3,in_proj"


def _text(spec: dict[str, Any], key: str, default: str = "") -> str:
    """取字符串值；缺省时返回默认值喵。"""
    value = spec.get(key, default)
    return "" if value is None else str(value)


def build_projection_argv(spec: dict[str, Any]) -> list[str]:
    """把投影规格翻成 `train_projection` 的 argv喵。

    输入:
        spec: 投影段字典，至少含 `student` 与 `output`。
    输出:
        可直接传给 `train_projection.main` 的字符串列表。
    预期:
        只翻译键值，不读文件；截断、抽头与断点只在显式给出时追加喵。
    """
    student = _text(spec, "student")
    output = _text(spec, "output")
    if not student or not output:
        raise ValueError("投影规格必须含 student 与 output喵")
    argv = [
        "--input-root", _text(spec, "input_root", "/kaggle/input"),
        "--student", student,
        "--output", output,
        "--dtype", _text(spec, "dtype", "bfloat16"),
        "--device", _text(spec, "device", "auto"),
        "--ridge-lambda", _text(spec, "ridge_lambda", "10000.0"),
        "--max-batch-tokens", _text(spec, "max_batch_tokens", "16384"),
        "--max-batch-prompts", _text(spec, "max_batch_prompts", "64"),
        "--max-padded-tokens", _text(spec, "max_padded_tokens", "0"),
        "--checkpoint-every", _text(spec, "checkpoint_every", "100"),
        "--round-batches", _text(spec, "round_batches", "400"),
    ]
    for key, flag in (
        ("prompts", "--prompts"),
        ("taps", "--taps"),
        ("alignment", "--alignment"),
        ("tokenizer_file", "--tokenizer-file"),
        ("target_tokenizer_file", "--target-tokenizer-file"),
    ):
        value = _text(spec, key)
        if value:
            argv.extend([flag, value])
    limit = int(spec.get("limit_prompts") or 0)
    if limit > 0:
        argv.extend(
            [
                "--limit-prompts", str(limit),
                "--limit-from", _text(spec, "limit_from", "head"),
            ]
        )
    state = _text(spec, "state_dataset")
    if state:
        argv.extend(
            [
                "--state-dataset", state,
                "--state-upload-every", _text(spec, "state_upload_every", "2"),
            ]
        )
    return argv


def build_lora_argv(
    spec: dict[str, Any], projection_output: str
) -> list[str]:
    """把 LoRA 规格翻成 `train_lora` 的 argv喵。

    输入:
        spec: LoRA 段字典，至少含 `student`、`moss_model`、`output_dir`、
            `state_dir`。
        projection_output: 第一段投影产物路径，强制覆盖规格里的 `projection`。
    输出:
        可直接传给 `train_lora.main` 的字符串列表。
    预期:
        `--projection` 恒等于第一段输出，避免拿旧适配器训新 LoRA喵。
    """
    for key in ("student", "moss_model", "output_dir", "state_dir"):
        if not _text(spec, key):
            raise ValueError(f"LoRA 规格必须含 {key}喵")
    argv = [
        "--input-root", _text(spec, "input_root", "/kaggle/input"),
        "--student", _text(spec, "student"),
        "--projection", str(projection_output),
        "--moss-model", _text(spec, "moss_model"),
        "--output-dir", _text(spec, "output_dir"),
        "--state-dir", _text(spec, "state_dir"),
        "--batch-tokens", _text(spec, "batch_tokens", "4096"),
        "--max-batch-prompts", _text(spec, "max_batch_prompts", "128"),
        "--max-padded-tokens", _text(spec, "max_padded_tokens", "4096"),
        "--grad-accum", _text(spec, "grad_accum", "1"),
        "--epochs", _text(spec, "epochs", "1"),
        "--dtype", _text(spec, "dtype", "bfloat16"),
        "--save-every", _text(spec, "save_every", "200"),
        "--rank", _text(spec, "rank", "32"),
        "--alpha", _text(spec, "alpha", "32"),
        "--lora-target-modules", _text(spec, "lora_target_modules", DEFAULT_LORA_TARGETS),
    ]
    for key, flag in (
        ("prompts", "--prompts"),
        ("taps", "--taps"),
        ("alignment", "--alignment"),
        ("tokenizer_file", "--tokenizer-file"),
        ("target_tokenizer_file", "--target-tokenizer-file"),
        ("resume", "--resume"),
    ):
        value = _text(spec, key)
        if value:
            argv.extend([flag, value])
    steps = int(spec.get("max_steps") or 0)
    if steps > 0:
        argv.extend(["--max-steps", str(steps)])
    limit = int(spec.get("limit_prompts") or 0)
    if limit > 0:
        argv.extend(
            [
                "--limit-prompts", str(limit),
                "--limit-from", _text(spec, "limit_from", "tail"),
            ]
        )
    state = _text(spec, "state_dataset")
    if state:
        argv.extend(
            [
                "--state-dataset", state,
                "--state-upload-every", _text(spec, "state_upload_every", "2"),
            ]
        )
    return argv


def _load_spec(text: str, label: str) -> dict[str, Any]:
    """把命令行里的 JSON 文本解析成规格字典喵。

    输入:
        text: JSON 字符串。
        label: 出错时用于定位的段名。
    输出:
        字典；顶层不是对象时抛错。
    预期:
        空串或非法 JSON 一律报错，绝不静默退化成默认参数喵。
    """
    if not text.strip():
        raise ValueError(f"{label} 规格为空喵")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} 规格必须是 JSON 对象喵")
    return payload


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造串联训练的入口参数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-json", required=True)
    parser.add_argument("--lora-json", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """先跑投影，成功后再跑 LoRA喵。

    输入:
        argv: 命令行参数；None 时读 `sys.argv`。
    输出:
        进程退出码：投影失败直接抛错，LoRA 结果原样返回。
    预期:
        两段共享同一份学生与语料规格，避免两次会话的口径漂移喵。
    """
    import train_lora
    import train_projection

    args = _parse_args(argv)
    projection_spec = _load_spec(args.projection_json, "投影")
    lora_spec = _load_spec(args.lora_json, "LoRA")
    output = _text(projection_spec, "output")
    code = train_projection.main(build_projection_argv(projection_spec))
    if code != 0:
        raise RuntimeError(f"投影阶段返回 {code}，不再继续训 LoRA喵")
    if not Path(output).is_file():
        raise FileNotFoundError(f"投影没有产出 {output}喵")
    return train_lora.main(build_lora_argv(lora_spec, output))


if __name__ == "__main__":
    raise SystemExit(main())
