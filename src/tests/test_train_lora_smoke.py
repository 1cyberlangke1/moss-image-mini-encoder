"""真实执行一次微型 LoRA 训练步骤的 CPU 集成测试喵。"""

from __future__ import annotations

import hashlib
import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _write_word_tokenizer(path: Path, *, donor: bool = False) -> None:
    """写入极小 word tokenizer，未知词统一映射到 id 1喵。"""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 2, "dog": 3} if donor else {"<unk>": 0, "cat": 1}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))


def _write_tiny_student(root: Path) -> None:
    """写入随机初始化两层 Qwen3.5 文本主干喵。"""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    root.mkdir(parents=True)
    config = Qwen3_5TextConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        vocab_size=8,
        max_position_embeddings=128,
        layer_types=["full_attention", "full_attention"],
        attention_bias=False,
        attn_output_gate=True,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
        },
    )
    torch.manual_seed(4)
    model = Qwen3_5TextModel(config)
    state = {
        f"model.language_model.{name}": tensor
        for name, tensor in model.state_dict().items()
    }
    save_file(state, str(root / "model.safetensors"))
    raw_config = {
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "text_config": config.to_dict(),
    }
    (root / "config.json").write_text(
        json.dumps(raw_config), encoding="utf-8"
    )


def _write_tiny_llama_student(root: Path) -> None:
    """写入随机初始化两层 Llama decoder-only 文本主干喵。"""
    from transformers import LlamaConfig, LlamaModel

    root.mkdir(parents=True)
    config = LlamaConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        vocab_size=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(4)
    model = LlamaModel(config)
    save_file(model.state_dict(), str(root / "model.safetensors"))
    (root / "config.json").write_text(
        json.dumps(config.to_dict()), encoding="utf-8"
    )


def _write_tiny_gemma_student(root: Path) -> None:
    """写入随机初始化两层 Gemma3 文本主干喵。"""
    from transformers import Gemma3TextConfig, Gemma3TextModel

    root.mkdir(parents=True)
    config = Gemma3TextConfig(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        hidden_activation="gelu_pytorch_tanh",
    )
    torch.manual_seed(4)
    model = Gemma3TextModel(config)
    save_file(model.state_dict(), str(root / "model.safetensors"))
    (root / "config.json").write_text(
        json.dumps(config.to_dict()), encoding="utf-8"
    )


def _write_moss_component(root: Path) -> None:
    """写入可加载的最小 MOSS text_embedder 与 RoPE喵。"""
    transformer = root / "transformer"
    transformer.mkdir(parents=True)
    (root / "pipeline_moss_image.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "class _TextProjection(nn.Module):\n"
        "    def __init__(self, text_dim, dim, ffn_dim, heads):\n"
        "        super().__init__()\n"
        "        self.proj = nn.Linear(text_dim, dim)\n"
        "    def forward(self, x, rope):\n"
        "        return self.proj(x) + rope[..., :1]\n"
        "class _RoPE(nn.Module):\n"
        "    def __init__(self, head_dim, base):\n"
        "        super().__init__()\n"
        "    def forward(self, height, width, text_length, device):\n"
        "        return torch.zeros(1, text_length, 1, device=device)\n",
        encoding="utf-8",
    )
    (transformer / "config.json").write_text(
        json.dumps(
            {
                "text_dim": 4096,
                "dim": 4,
                "ffn_dim": 8,
                "num_heads": 1,
                "rope_base": 10000.0,
            }
        ),
        encoding="utf-8",
    )
    weight = torch.randn(4, 4096) * 0.01
    save_file(
        {
            "text_embedder.proj.weight": weight,
            "text_embedder.proj.bias": torch.zeros(4),
        },
        str(transformer / "model.safetensors"),
    )


def _write_teacher_cache(
    input_root: Path,
    tokenizer_path: Path,
    prompt_text: str | list[str],
) -> Path:
    """写入一条或多条 prompt 和对应的单分片教师缓存喵。"""
    from scripts.kaggle_teacher import bfloat16_bits
    from tokenizers import Tokenizer

    from moss_small_encoder.tokenizer import MOSS_TEMPLATE

    prompt_texts = [prompt_text] if isinstance(prompt_text, str) else prompt_text
    if not prompt_texts or any(not text for text in prompt_texts):
        raise ValueError("prompt_texts 必须是非空字符串列表喵")
    corpus = input_root / "moss-corpus"
    corpus.mkdir(parents=True)
    prompts = corpus / "prompts.jsonl"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prompt_ids = (
        ["smoke"]
        if len(prompt_texts) == 1
        else [f"smoke-{index}" for index in range(len(prompt_texts))]
    )
    token_counts = [
        len(
            tokenizer.encode(
                MOSS_TEMPLATE.format(text=text),
                add_special_tokens=False,
            ).ids
        )
        for text in prompt_texts
    ]
    prompts.write_text(
        "".join(
            json.dumps(
                {"id": prompt_id, "text": text, "n_tokens": token_count}
            )
            + "\n"
            for prompt_id, text, token_count in zip(
                prompt_ids, prompt_texts, token_counts
            )
        ),
        encoding="utf-8",
    )
    fingerprint = hashlib.sha256(prompts.read_bytes()).hexdigest()
    part_name = "owner/moss-teacher-v1-p0001"
    part = input_root / part_name.split("/")[1]
    part.mkdir()
    teacher = np.random.default_rng(7).normal(
        0.0, 0.1, size=(sum(token_counts), 4096)
    ).astype(np.float32)
    bfloat16_bits(teacher).tofile(part / "teacher.raw")
    np.save(part / "sink_sum.npy", np.ones(4096, dtype=np.float64))
    meta = {
        "format": "potatoforge_moss_teacher_cache_v2",
        "corpus": "owner/moss-corpus",
        "corpus_version": 1,
        "corpus_fingerprint": fingerprint,
        "shard_index": 1,
        "row_start": 0,
        "row_stop": len(prompt_texts),
        "prompt_ids": prompt_ids,
        "lengths": token_counts,
        "n_tokens": sum(token_counts),
        "hidden_size": 4096,
        "dtype": "bfloat16",
        "dtype_storage": "uint16_little_endian_bfloat16",
        "raw_includes_sink": True,
        "sink_excluded_from_fit": True,
        "feature_order": "corpus_row_order_then_token_order",
        "model": "Qwen/Qwen3.5-9B",
        "model_revision": "test",
        "tokenizer_sha256": "test",
    }
    (part / "meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )
    done = input_root / "moss-teacher-v1-done"
    done.mkdir()
    np.save(done / "sink.npy", np.ones(4096, dtype=np.float32))
    (done / "done.json").write_text(
        json.dumps(
            {
                "format": "potatoforge_moss_teacher_cache_v2",
                "complete": True,
                "corpus": "owner/moss-corpus",
                "corpus_version": 1,
                "corpus_fingerprint": fingerprint,
                "n_prompts": len(prompt_texts),
                "n_tokens": sum(token_counts),
                "hidden_size": 4096,
                "dtype": "bfloat16",
                "dtype_storage": "uint16_little_endian_bfloat16",
                "raw_includes_sink": True,
                "parts": [
                    {
                        "dataset": part_name,
                        "shard_index": 1,
                        "row_start": 0,
                        "row_stop": len(prompt_texts),
                        "tokens": sum(token_counts),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return prompts


def _write_projection(path: Path) -> None:
    """写入 16 维学生到 4096 维教师的六张量投影喵。"""
    torch.manual_seed(11)
    save_file(
        {
            "weight": torch.randn(16, 4096, dtype=torch.float16) * 0.02,
            "mean_in": torch.zeros(16),
            "std_in": torch.ones(16),
            "mean_out": torch.zeros(4096),
            "std_out": torch.ones(4096),
            "sink": torch.zeros(4096),
        },
        str(path),
        metadata={
            "format": "potatoforge_moss_encoder_projection_v1",
            "taps": "-1",
            "alignment": "same_token",
            "method": "ridge",
        },
    )


def test_train_lora_batched_tokens_runs_one_step(tmp_path: Path) -> None:
    """--batch-tokens 应把多条短 prompt 合成一个微步并正常导出喵。"""
    from scripts.train_lora import main

    target_tokenizer_path = tmp_path / "target-tokenizer.json"
    _write_word_tokenizer(target_tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_student(student)
    moss = tmp_path / "moss"
    _write_moss_component(moss)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(
        input_root, target_tokenizer_path, ["cat", "cat cat", "cat cat cat"]
    )
    projection = tmp_path / "projection.safetensors"
    _write_projection(projection)
    output = tmp_path / "output"

    code = main(
        [
            "--input-root",
            str(input_root),
            "--prompts",
            str(prompts),
            "--student",
            str(student),
            "--tokenizer-file",
            str(target_tokenizer_path),
            "--target-tokenizer-file",
            str(target_tokenizer_path),
            "--alignment",
            "same_token",
            "--projection",
            str(projection),
            "--moss-model",
            str(moss),
            "--output-dir",
            str(output),
            "--rank",
            "2",
            "--alpha",
            "2",
            "--lora-lr",
            "1e-3",
            "--projection-lr",
            "1e-3",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--grad-accum",
            "1",
            "--batch-tokens",
            "64",
            "--max-batch-prompts",
            "8",
            "--dtype",
            "float32",
            "--save-every",
            "1",
            "--allow-cpu-smoke",
            "--lora-target-modules",
            "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        ]
    )
    assert code == 0
    assert (output / "checkpoint-1.safetensors").is_file()
    assert (output / "projection_lora.safetensors").is_file()
    assert "loss=" in (output / "train.log").read_text(encoding="utf-8")


def test_train_lora_all_linear_targets_run_one_step(tmp_path: Path) -> None:
    """--lora-target-modules all-linear 应自动发现线性层并完成一步喵。"""
    from scripts.train_lora import main

    target_tokenizer_path = tmp_path / "target-tokenizer.json"
    _write_word_tokenizer(target_tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_student(student)
    moss = tmp_path / "moss"
    _write_moss_component(moss)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(input_root, target_tokenizer_path, "cat")
    projection = tmp_path / "projection.safetensors"
    _write_projection(projection)
    output = tmp_path / "output"

    code = main(
        [
            "--input-root",
            str(input_root),
            "--prompts",
            str(prompts),
            "--student",
            str(student),
            "--tokenizer-file",
            str(target_tokenizer_path),
            "--target-tokenizer-file",
            str(target_tokenizer_path),
            "--alignment",
            "same_token",
            "--projection",
            str(projection),
            "--moss-model",
            str(moss),
            "--output-dir",
            str(output),
            "--rank",
            "2",
            "--alpha",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--grad-accum",
            "1",
            "--dtype",
            "float32",
            "--save-every",
            "1",
            "--allow-cpu-smoke",
            "--lora-target-modules",
            "all-linear",
        ]
    )
    assert code == 0
    assert (output / "checkpoint-1.safetensors").is_file()
    with safe_open(
        str(output / "checkpoint-1.safetensors"),
        framework="pt",
        device="cpu",
    ) as handle:
        keys = list(handle.keys())
    assert keys
    assert all(".lora_" in key or key == "projection.weight" for key in keys)
    assert all("vision" not in key.lower() and "visual" not in key.lower() for key in keys)


def test_lora_snapshot_finds_nested_config(tmp_path: Path) -> None:
    """LoRA 学生路径也要能解析嵌套挂载，绝对路径缺失直接失败喵。"""
    from scripts.train_lora import _snapshot

    nested = tmp_path / "gemma" / "Transformers" / "gemma-3-270m" / "2"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    assert _snapshot(str(tmp_path)) == nested
    with pytest.raises(FileNotFoundError):
        _snapshot(str(tmp_path / "missing"))


def test_train_lora_defaults_to_bf16_and_rejects_fp16() -> None:
    """生产训练默认 bfloat16，fp16 由参数解析直接拒绝喵。"""
    from scripts.train_lora import _parse_args

    base = [
        "--student",
        "student",
        "--projection",
        "projection.safetensors",
        "--moss-model",
        "moss",
    ]
    args = _parse_args(base)
    assert args.dtype == "bfloat16"
    assert args.lora_lr == pytest.approx(3e-4)
    assert args.projection_lr == pytest.approx(1e-4)
    assert args.lora_weight_decay == pytest.approx(1e-2)
    assert args.projection_weight_decay == pytest.approx(1e-4)
    assert args.alpha == 32
    with pytest.raises(SystemExit):
        _parse_args([*base, "--dtype", "float16"])


def test_train_lora_uses_separate_optimizer_groups() -> None:
    """LoRA 与投影使用独立 AdamW 参数组喵。"""
    from scripts.train_lora import _build_optimizer, _parse_args

    class Model(torch.nn.Module):
        """带一个 LoRA 参数和一个投影参数的测试模型喵。"""

        def __init__(self) -> None:
            super().__init__()
            self.projection = torch.nn.Module()
            self.projection.weight = torch.nn.Parameter(torch.zeros(2, 2))
            self.lora = torch.nn.Module()
            self.lora.lora_A = torch.nn.Parameter(torch.zeros(2, 2))

    args = _parse_args(
        [
            "--student",
            "student",
            "--projection",
            "projection.safetensors",
            "--moss-model",
            "moss",
        ]
    )
    optimizer = _build_optimizer(Model(), args)
    assert len(optimizer.param_groups) == 2
    lora_group, projection_group = optimizer.param_groups
    assert len(lora_group["params"]) == 1
    assert len(projection_group["params"]) == 1
    assert lora_group["lr"] == pytest.approx(3e-4)
    assert lora_group["weight_decay"] == pytest.approx(1e-2)
    assert projection_group["lr"] == pytest.approx(1e-4)
    assert projection_group["weight_decay"] == pytest.approx(1e-4)


def test_lora_checkpoint_restores_optimizer_and_scheduler(tmp_path: Path) -> None:
    """checkpoint 必须恢复 AdamW moments 与 scheduler 步数喵。"""
    from scripts.train_lora import _checkpoint, _load_training_state

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = torch.nn.Module()
            self.projection.weight = torch.nn.Parameter(torch.ones(2, 2))
            self.lora = torch.nn.Module()
            self.lora.lora_A = torch.nn.Parameter(torch.ones(2, 2))

    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: 1.0 - step / 10.0,
    )
    optimizer.zero_grad()
    (model.projection.weight.sum() + model.lora.lora_A.sum()).backward()
    optimizer.step()
    scheduler.step()
    _checkpoint(model, optimizer, scheduler, tmp_path, step=1)
    checkpoint = tmp_path / "checkpoint-1.safetensors"
    assert checkpoint.is_file()
    assert (tmp_path / "checkpoint-1.pt").is_file()

    restored_model = Model()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1.0)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restored_optimizer,
        lambda step: 1.0 - step / 10.0,
    )
    _load_training_state(checkpoint, restored_optimizer, restored_scheduler)
    state = restored_optimizer.state[restored_model.projection.weight]
    assert state["step"].item() == 1
    assert restored_scheduler.last_epoch == 1


def _cpu_smoke_fixture(
    tmp_path: Path,
    alignment: str,
    write_student,
) -> tuple[list[str], Path, Path, Path]:
    """构造可重复使用的小模型训练参数与输出目录喵。"""
    target_tokenizer_path = tmp_path / "target-tokenizer.json"
    _write_word_tokenizer(target_tokenizer_path)
    donor_tokenizer_path = tmp_path / "donor-tokenizer.json"
    if alignment == "same_token":
        donor_tokenizer_path.write_bytes(target_tokenizer_path.read_bytes())
    else:
        _write_word_tokenizer(donor_tokenizer_path, donor=True)
    student = tmp_path / "student"
    write_student(student)
    moss = tmp_path / "moss"
    _write_moss_component(moss)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(input_root, target_tokenizer_path, "cat")
    projection = tmp_path / "projection.safetensors"
    _write_projection(projection)
    output = tmp_path / "output"

    return (
        [
            "--input-root",
            str(input_root),
            "--prompts",
            str(prompts),
            "--student",
            str(student),
            "--tokenizer-file",
            str(donor_tokenizer_path),
            "--target-tokenizer-file",
            str(target_tokenizer_path),
            "--alignment",
            alignment,
            "--projection",
            str(projection),
            "--moss-model",
            str(moss),
            "--output-dir",
            str(output),
            "--rank",
            "2",
            "--alpha",
            "2",
            "--lora-lr",
            "1e-3",
            "--projection-lr",
            "1e-3",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--grad-accum",
            "1",
            "--dtype",
            "float32",
            "--save-every",
            "1",
            "--allow-cpu-smoke",
            "--lora-target-modules",
            "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        ],
        output,
        projection,
        student,
    )


def _run_cpu_smoke(
    tmp_path: Path,
    alignment: str,
    write_student,
) -> None:
    """用指定文本主干真实运行一步训练并检查全部产物喵。"""
    from scripts.train_lora import main

    args, output, projection, student = _cpu_smoke_fixture(
        tmp_path, alignment, write_student
    )
    code = main(args)
    assert code == 0
    assert (output / "checkpoint-1.safetensors").is_file()
    assert (output / "checkpoint-1.pt").is_file()
    assert (output / "lora_adapter" / "adapter_config.json").is_file()
    assert (output / "text_lora.safetensors").is_file()
    assert (output / "projection_lora.safetensors").is_file()
    assert (output / "merged_hf" / "config.json").is_file()
    assert (output / "merged_comfy.safetensors").is_file()
    assert (output / "loss.svg").is_file()
    assert "loss=" in (output / "train.log").read_text(encoding="utf-8")
    with safe_open(
        str(output / "text_lora.safetensors"),
        framework="pt",
        device="cpu",
    ) as handle:
        lora_meta = handle.metadata() or {}
        lora_keys = handle.keys()
    assert lora_meta.get("has_te_lora") == "true"
    assert lora_keys
    assert all(key.startswith("te_lora.") for key in lora_keys)
    with safe_open(str(projection), framework="pt", device="cpu") as handle:
        initial_weight = handle.get_tensor("weight")
    with safe_open(
        str(output / "checkpoint-1.safetensors"),
        framework="pt",
        device="cpu",
    ) as handle:
        checkpoint_keys = handle.keys()
        trained_weight = handle.get_tensor("projection.weight")
    assert checkpoint_keys
    assert all(
        ".lora_" in key or key == "projection.weight"
        for key in checkpoint_keys
    )
    assert all(
        "vision" not in key.lower() and "visual" not in key.lower()
        for key in checkpoint_keys
    )
    with safe_open(
        str(output / "projection_lora.safetensors"),
        framework="pt",
        device="cpu",
    ) as handle:
        copied_weight = handle.get_tensor("weight")
        projection_meta = handle.metadata() or {}
    assert not torch.equal(initial_weight, copied_weight)
    assert torch.equal(trained_weight.to(copied_weight.dtype), copied_weight)
    assert projection_meta.get("method") == "lora_functional"
    with safe_open(
        str(student / "model.safetensors"),
        framework="pt",
        device="cpu",
    ) as handle:
        q_proj_key = next(
            key
            for key in sorted(handle.keys())
            if key.endswith("q_proj.weight")
        )
        initial_q_proj = handle.get_tensor(q_proj_key)
    merged_file = next((output / "merged_hf").glob("*.safetensors"))
    with safe_open(str(merged_file), framework="pt", device="cpu") as handle:
        merged_q_proj_key = next(
            key
            for key in sorted(handle.keys())
            if key.endswith("q_proj.weight")
        )
        trained_q_proj = handle.get_tensor(merged_q_proj_key)
    assert not torch.equal(initial_q_proj, trained_q_proj)


def _run_cpu_training_process(
    script: Path,
    command_args: list[str],
    *,
    workers: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """运行独立训练脚本，可用静态 rendezvous 启动多个 CPU rank喵。"""
    environment = os.environ.copy()
    # Windows 上空字符串不会屏蔽显卡（实测 rank1 仍能看到 RTX 4060），
    # 必须用 -1 才是「没有可见 GPU」，否则 local_rank=1 会抛 invalid device ordinal喵
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    environment["USE_LIBUV"] = "0"
    environment.pop("RANK", None)
    environment.pop("WORLD_SIZE", None)
    environment.pop("LOCAL_RANK", None)
    if workers is None:
        command = [sys.executable, str(script), *command_args]
        result = subprocess.run(
            command,
            cwd=script.parents[2],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AssertionError(
                f"训练子进程退出 {result.returncode}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )
        return result

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    environment.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": str(workers),
            "OMP_NUM_THREADS": "1",
        }
    )
    processes: list[subprocess.Popen[str]] = []
    logs: list[tuple[Path, Path, object, object]] = []
    log_root = Path(tempfile.mkdtemp(prefix="ddp-ranks-"))
    # 两个 rank 各要一个新解释器（约 0.6GB 工作集），先把本进程里可回收的
    # 训练中间对象和循环引用收掉，避免父进程峰值叠在子进程上超预算喵
    gc.collect()
    for rank in range(workers):
        rank_environment = environment.copy()
        rank_environment["RANK"] = str(rank)
        rank_environment["LOCAL_RANK"] = str(rank)
        stdout_path = log_root / f"rank-{rank}.out"
        stderr_path = log_root / f"rank-{rank}.err"
        stdout_handle = stdout_path.open("w", encoding="utf-8")
        stderr_handle = stderr_path.open("w", encoding="utf-8")
        processes.append(
            subprocess.Popen(
                [sys.executable, str(script), *command_args, "--worker"],
                cwd=script.parents[2],
                env=rank_environment,
                stdout=stdout_handle,
                stderr=stderr_handle,
                text=True,
            )
        )
        logs.append((stdout_path, stderr_path, stdout_handle, stderr_handle))
    # 任何一个 rank 提前失败，其余 rank 就会卡在 init_process_group 里干等；
    # 这里轮询进程状态，发现失败立刻结束其余进程并读回各自的日志喵。
    while True:
        codes = [process.poll() for process in processes]
        if all(code is not None for code in codes):
            break
        if any(code is not None and code != 0 for code in codes):
            for process in processes:
                if process.poll() is None:
                    process.kill()
            break
        time.sleep(0.2)
    failures: list[str] = []
    last: subprocess.CompletedProcess[str] | None = None
    for rank, process in enumerate(processes):
        process.wait()
        stdout_path, stderr_path, stdout_handle, stderr_handle = logs[rank]
        stdout_handle.close()
        stderr_handle.close()
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        last = subprocess.CompletedProcess(
            process.args, process.returncode, stdout, stderr
        )
        if process.returncode != 0:
            failures.append(
                f"rank {rank} 退出 {process.returncode}\n"
                f"stdout {stdout_path}:\n{stdout}\n"
                f"stderr {stderr_path}:\n{stderr}"
            )
    if failures:
        raise AssertionError("\n".join(failures))
    if last is None:
        raise AssertionError("没有启动任何训练 rank喵")
    return last


def test_train_lora_process_resume_runs_step_two_once(tmp_path: Path) -> None:
    """两次独立运行应只执行 step 1 和 step 2，恢复时不重复记录喵。

    输入: 临时目录里的微型学生、教师缓存与投影。
    输出: 无；断言 train.log 的 step 记录与 checkpoint 文件。
    预期: 两次运行都在本进程内完成，省掉两次 torch 重新导入（各约 1.1GB），
          覆盖的仍是「独立运行一次 + --resume 再来一次」这条路径喵。
    """
    from scripts.train_lora import main

    args, output, _, _ = _cpu_smoke_fixture(
        tmp_path, "same_token", _write_tiny_student
    )
    first = main([*args, "--epochs", "2", "--max-steps", "1"])
    second = main(
        [
            *args,
            "--epochs",
            "2",
            "--max-steps",
            "2",
            "--resume",
            str(output / "checkpoint-1.safetensors"),
        ]
    )
    assert first == 0
    assert second == 0
    log = (output / "train.log").read_text(encoding="utf-8")
    assert sum(1 for line in log.splitlines() if line.startswith("step=1 ")) == 1
    assert sum(
        1 for line in log.splitlines() if line.startswith("step=2 ") and "loss=" in line
    ) == 1
    assert not any(line.startswith("step=3 ") for line in log.splitlines())
    assert (output / "checkpoint-2.safetensors").is_file()
    assert (output / "checkpoint-2.pt").is_file()


def test_train_lora_cpu_two_rank_ddp_runs_one_step(tmp_path: Path) -> None:
    """两个 CPU rank 应通过 Gloo 同步梯度并只记录一个全局 step喵。"""
    args, output, _, _ = _cpu_smoke_fixture(
        tmp_path, "same_token", _write_tiny_student
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
    result = _run_cpu_training_process(script, args, workers=2)
    assert result.returncode == 0
    log = (output / "train.log").read_text(encoding="utf-8")
    assert sum(1 for line in log.splitlines() if line.startswith("step=1 ")) == 1
    assert "world_size=2" in log
    assert (output / "checkpoint-1.safetensors").is_file()
    assert (output / "projection_lora.safetensors").is_file()


def test_train_lora_cpu_two_rank_batched_splits_steps_evenly(
    tmp_path: Path,
) -> None:
    """两卡批量路径每步批次数相等，两个 rank 都推进且只记一个全局 step喵。"""
    args, output, _, _ = _cpu_smoke_fixture(
        tmp_path, "same_token", _write_tiny_student
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
    result = _run_cpu_training_process(
        script,
        [
            *args,
            "--batch-tokens",
            "64",
            "--max-batch-prompts",
            "8",
            "--max-padded-tokens",
            "512",
        ],
        workers=2,
    )
    assert result.returncode == 0
    log = (output / "train.log").read_text(encoding="utf-8")
    assert "per_step=2" in log
    assert sum(1 for line in log.splitlines() if line.startswith("step=1 ")) == 1
    assert "world_size=2" in log


@pytest.mark.parametrize(
    "alignment",
    ["same_token", "forced_target_seg", "char_overlap"],
)
def test_train_lora_cpu_smoke_produces_all_artifacts(
    tmp_path: Path, alignment: str
) -> None:
    """Qwen 文本主干真实执行一次 optimizer step 并生成全部产物喵。"""
    _run_cpu_smoke(tmp_path, alignment, _write_tiny_student)


def test_train_lora_accepts_decoder_only_llm(tmp_path: Path) -> None:
    """非 VLM 的 Llama 文本主干也能执行一步前向、反向与 optimizer step喵。"""
    _run_cpu_smoke(tmp_path, "same_token", _write_tiny_llama_student)


def test_train_lora_accepts_gemma_text_family(tmp_path: Path) -> None:
    """Gemma3 文本架构应通过自动模型加载和 LoRA 注入完成一步训练喵。"""
    _run_cpu_smoke(tmp_path, "same_token", _write_tiny_gemma_student)


def test_train_projection_auto_taps_uses_model_layer_count(
    tmp_path: Path,
) -> None:
    """两层模型自动选择 0、1，并生成 32 到 4096 的投影喵。"""
    from scripts.train_projection import main

    tokenizer_path = tmp_path / "tokenizer.json"
    _write_word_tokenizer(tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_student(student)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(input_root, tokenizer_path, "cat")
    output = tmp_path / "projection.safetensors"

    code = main(
        [
            "--input-root",
            str(input_root),
            "--prompts",
            str(prompts),
            "--student",
            str(student),
            "--tokenizer-file",
            str(tokenizer_path),
            "--target-tokenizer-file",
            str(tokenizer_path),
            "--alignment",
            "same_token",
            "--taps",
            "auto",
            "--method",
            "ridge",
            "--ridge-lambda",
            "1",
            "--dtype",
            "bfloat16",
            "--limit-prompts",
            "1",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    with safe_open(str(output), framework="pt", device="cpu") as handle:
        assert tuple(handle.get_tensor("weight").shape) == (32, 4096)
        assert (handle.metadata() or {}).get("taps") == "0,1"


def test_train_projection_accepts_gemma_text_family(tmp_path: Path) -> None:
    """Gemma3 应通过 AutoModel hidden_states 路径拟合并导出投影喵。"""
    from scripts.train_projection import main

    tokenizer_path = tmp_path / "tokenizer.json"
    _write_word_tokenizer(tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_gemma_student(student)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(input_root, tokenizer_path, "cat")
    output = tmp_path / "projection.safetensors"
    code = main(
        [
            "--input-root",
            str(input_root),
            "--prompts",
            str(prompts),
            "--student",
            str(student),
            "--tokenizer-file",
            str(tokenizer_path),
            "--target-tokenizer-file",
            str(tokenizer_path),
            "--alignment",
            "same_token",
            "--taps",
            "auto",
            "--method",
            "ridge",
            "--ridge-lambda",
            "1",
            "--dtype",
            "float32",
            "--limit-prompts",
            "1",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    with safe_open(str(output), framework="pt", device="cpu") as handle:
        assert tuple(handle.get_tensor("weight").shape) == (32, 4096)
        assert (handle.metadata() or {}).get("taps") == "0,1"


def test_train_projection_defaults_to_reference_ridge_lambda() -> None:
    """Ridge 默认 λ=10000，并允许手动覆盖喵。"""
    from scripts.train_projection import _parse_args

    base = ["--student", "student"]
    assert _parse_args([*base, "--method", "ridge"]).ridge_lambda == 10000
    args = _parse_args(
        [*base, "--method", "ridge", "--ridge-lambda", "1000"]
    )
    assert args.ridge_lambda == pytest.approx(1000)


def test_train_projection_resumes_completed_checkpoint_without_reloading_student(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """完成后重启应复用统计量，不再实例化学生，也不重复累加批次喵。"""
    from scripts import train_projection

    tokenizer_path = tmp_path / "tokenizer.json"
    _write_word_tokenizer(tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_student(student)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(input_root, tokenizer_path, "cat")
    output = tmp_path / "projection.safetensors"
    state_dir = tmp_path / "projection-state"
    args = [
        "--input-root",
        str(input_root),
        "--prompts",
        str(prompts),
        "--student",
        str(student),
        "--tokenizer-file",
        str(tokenizer_path),
        "--target-tokenizer-file",
        str(tokenizer_path),
        "--alignment",
        "same_token",
        "--taps",
        "auto",
        "--method",
        "ridge",
        "--ridge-lambda",
        "1",
        "--dtype",
        "bfloat16",
        "--limit-prompts",
        "1",
        "--checkpoint-every",
        "1",
        "--state-dir",
        str(state_dir),
        "--output",
        str(output),
    ]
    assert train_projection.main(args) == 0
    pointer = json.loads(
        (state_dir / "rank-0.json").read_text(encoding="utf-8")
    )
    assert pointer["completed_rounds"] == 1
    assert (state_dir / pointer["accumulator"]).is_file()

    def fail_student(*args, **kwargs):
        """恢复已完成统计后再次加载学生就说明跳过游标没有生效喵。"""
        raise AssertionError("恢复完成后不应重新加载学生喵")

    monkeypatch.setattr(train_projection, "QwenStudent", fail_student)
    assert train_projection.main(args) == 0


def test_train_projection_cpu_two_rank_ddp_reduces_all_prompts(
    tmp_path: Path,
) -> None:
    """两个 CPU rank 分别累计半批数据，再做一次 all-reduce 和 rank0 导出喵。"""
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_word_tokenizer(tokenizer_path)
    student = tmp_path / "student"
    _write_tiny_student(student)
    input_root = tmp_path / "input"
    prompts = _write_teacher_cache(
        input_root, tokenizer_path, ["cat", "cat cat"]
    )
    output = tmp_path / "projection.safetensors"
    state_dir = tmp_path / "projection-state"
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_projection.py"
    args = [
        "--input-root",
        str(input_root),
        "--prompts",
        str(prompts),
        "--student",
        str(student),
        "--tokenizer-file",
        str(tokenizer_path),
        "--target-tokenizer-file",
        str(tokenizer_path),
        "--alignment",
        "same_token",
        "--taps",
        "auto",
        "--method",
        "ridge",
        "--ridge-lambda",
        "1",
        "--dtype",
        "float32",
        "--limit-prompts",
        "2",
        "--max-batch-prompts",
        "1",
        "--checkpoint-every",
        "1",
        "--state-dir",
        str(state_dir),
        "--output",
        str(output),
    ]
    result = _run_cpu_training_process(script, args, workers=2)
    assert result.returncode == 0
    rank1_lines = [line for line in result.stdout.splitlines() if "rank1/2" in line]
    assert any("启动" in line for line in rank1_lines)
    assert any("开跑" in line for line in rank1_lines)
    assert any("tok/s" in line for line in rank1_lines)
    assert any("本 rank 结束" in line for line in rank1_lines)
    with safe_open(str(output), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        assert tuple(handle.get_tensor("weight").shape) == (32, 4096)
    assert metadata.get("world_size") == "2"
    assert metadata.get("n_prompts") == "2"
    for rank in (0, 1):
        pointer = json.loads(
            (state_dir / f"rank-{rank}.json").read_text(encoding="utf-8")
        )
        assert pointer["completed_rounds"] == 1
        assert (state_dir / pointer["accumulator"]).is_file()
