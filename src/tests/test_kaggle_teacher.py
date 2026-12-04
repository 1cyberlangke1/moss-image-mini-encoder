"""校验 Kaggle 教师缓存的行序、恢复条件和启动参数，前向与上传用替身。"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def test_teacher_entrypoint_exists() -> None:
    """输入 Python 模块路径，预期能定位到可分发的教师脚本。"""
    assert importlib.util.find_spec("scripts.kaggle_teacher") is not None


def write_corpus(path: Path, rows: list[tuple[str, str, int]]) -> None:
    """把 `(id, text, n_tokens)` 测试行按原顺序写成 JSONL。"""
    path.write_text(
        "".join(json.dumps(dict(id=i, text=t, n_tokens=n)) + "\n" for i, t, n in rows),
        encoding="utf-8",
    )


def test_corpus_fingerprint_includes_text_and_file_order(tmp_path: Path) -> None:
    """相同 ID 和 token 数下改文字也会换指纹，读取时保留输入行序。"""
    from scripts.kaggle_teacher import read_corpus

    path = tmp_path / "prompts.jsonl"
    write_corpus(path, [("z", "old", 2), ("a", "second", 3)])
    rows, fingerprint = read_corpus(path, limit=None)
    assert [row.prompt_id for row in rows] == ["z", "a"]
    write_corpus(path, [("z", "new", 2), ("a", "second", 3)])
    _, changed = read_corpus(path, limit=None)
    assert changed != fingerprint


def test_shards_are_contiguous_and_never_split_prompts() -> None:
    """用每片 7 token 的预算规划 4 条样本，预期只在样本边界切片。"""
    from scripts.kaggle_teacher import Row, plan_shards

    rows = [Row(str(i), "text", n) for i, n in enumerate([2, 5, 3, 4])]
    assert [(p.start, p.stop, p.tokens) for p in plan_shards(rows, 7)] == [(0, 2, 7), (2, 4, 7)]
    with pytest.raises(ValueError, match="预算"):
        plan_shards(rows, 4)


def test_write_shard_preserves_rows_and_uses_unrounded_sink(tmp_path: Path) -> None:
    """输入模拟教师输出，校验 raw 行序、BF16 字节和 FP64 sink 累加喵。"""
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE,
        Features,
        Row,
        RunSpec,
        bfloat16_bits_to_float32,
        plan_shards,
        validate_shard,
        write_shard,
    )

    rows = [Row("id0", "xx", 2), Row("id1", "yyy", 3)]
    shard, = plan_shards(rows, 5)
    spec = RunSpec("owner/corpus", 1)

    def tokenize(texts: list[str]) -> list[list[int]]:
        """用字符数构造与输入行对齐的 token IDs。"""
        return [[len(text)] * len(text) for text in texts]

    def encode(ids: list[list[int]]) -> list[Features]:
        """返回每行 `[tokens, 4096]` FP32 数值及舍入前的 `[4096]` sink喵。"""
        return [
            Features(
                np.full((len(seq), HIDDEN_SIZE), seq[0], dtype=np.float32),
                np.full(HIDDEN_SIZE, seq[0] + 0.0001, dtype=np.float32),
            )
            for seq in ids
        ]

    target = tmp_path / "part"
    write_shard(target, rows, shard, spec, "corpus-sha", tokenize, encode, 3, 8)
    feat = bfloat16_bits_to_float32(
        np.fromfile(target / "teacher.raw", dtype="<u2")
    ).reshape(-1, HIDDEN_SIZE)
    assert feat[:, 0].tolist() == [2.0, 2.0, 3.0, 3.0, 3.0]
    meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
    assert meta["prompt_ids"] == ["id0", "id1"]
    assert meta["lengths"] == [2, 3]
    assert meta["dtype"] == "bfloat16"
    assert meta["raw_includes_sink"] is True
    accumulated = validate_shard(target, rows, shard, spec, "corpus-sha")
    assert accumulated.dtype == np.float64
    assert accumulated[0] == float(np.float32(2.0001)) + float(np.float32(3.0001))
    with pytest.raises(ValueError, match="元数据"):
        validate_shard(target, rows, shard, spec, "other-corpus")

    with (target / "teacher.raw").open("ab") as raw:
        raw.write(b"\0")
    with pytest.raises(ValueError, match="字节"):
        validate_shard(target, rows, shard, spec, "corpus-sha")


def test_length_mismatch_stops_before_forward(tmp_path: Path) -> None:
    """单行重分词长度变化时，预期不能运行教师或生成有效分片。"""
    from scripts.kaggle_teacher import Row, RunSpec, plan_shards, write_shard

    rows = [Row("wrong-id", "xx", 3)]
    shard, = plan_shards(rows, 3)

    def unexpected_forward(_ids: list[list[int]]):
        """若长度检查在前向后才执行，直接让测试失败。"""
        pytest.fail("错位数据进入了 TPU 前向")

    with pytest.raises(ValueError, match="wrong-id"):
        write_shard(
            tmp_path / "part", rows, shard, RunSpec("owner/corpus", 1), "sha",
            lambda _texts: [[1, 2]], unexpected_forward, 16, 8,
        )
    assert not (tmp_path / "part" / "meta.json").exists()


def test_launch_mounts_owned_parts_and_requires_v5e8() -> None:
    """换账号和语料后仍自动挂载语料与可用分片，TPU 型号固定为 v5e-8。"""
    from scripts.kaggle_teacher import RunSpec, kernel_metadata

    spec = RunSpec("org/custom-corpus", 3, shard_bytes=1_000_000_000)
    first = f"caller/{spec.slug}-p0001"
    meta = kernel_metadata("caller", spec, [first])
    assert meta["id"] == f"caller/{spec.slug}"
    assert meta["title"] == "MOSS Teacher V3"
    assert meta["dataset_sources"] == ["org/custom-corpus/3", first]
    assert meta["machine_shape"] == "TpuV5E8"
    assert meta["enable_tpu"] is True
    assert kernel_metadata("caller", RunSpec("org/custom-corpus", 4), [])["id"] != meta["id"]


def test_gpu_metadata_uses_dual_t4_and_independent_cache_slug() -> None:
    """GPU 后端预期关闭 TPU、启用 T4x2，并使用独立产物命名喵。"""
    from scripts.kaggle_teacher import RunSpec, kernel_metadata

    spec = RunSpec(
        "owner/corpus",
        1,
        backend="gpu",
        gpu_batch_tokens=8192,
        runtime_cache="caller/moss-teacher-gpu-runtime-v2/3",
        model_cache="caller/qwen3-5-9b-bf16/Transformers/default/1",
    )
    assert spec.slug == "moss-teacher-gpu-v1"
    meta = kernel_metadata("caller", spec, [])
    assert meta["id"] == "caller/moss-teacher-gpu-v1"
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "caller/moss-teacher-gpu-runtime-v2/3" in meta["dataset_sources"]
    assert "caller/qwen3-5-9b-bf16/Transformers/default/1" in meta["model_sources"]


def test_gpu_metadata_mounts_runtime_kernel_output() -> None:
    """单文件 runtime 应通过 kernel_sources，而不是展开 Dataset 挂载喵。"""
    from scripts.kaggle_teacher import RunSpec, kernel_metadata

    spec = RunSpec(
        "owner/corpus",
        1,
        backend="gpu",
        runtime_kernel="caller/moss-teacher-cache-builder/5",
        model_cache="caller/qwen3-5-9b-bf16/Transformers/default/1",
    )
    meta = kernel_metadata("caller", spec, [])
    assert meta["kernel_sources"] == ["caller/moss-teacher-cache-builder/5"]
    assert "caller/moss-teacher-gpu-runtime-v2" not in meta["dataset_sources"]


def test_mounted_runtime_archive_selects_largest_copy(tmp_path: Path) -> None:
    """Kernel 输出同时含两份 archive 时选择最大的完整文件喵。"""
    from scripts.kaggle_teacher import mounted_runtime_archive

    first = tmp_path / "runtime-upload" / "runtime.zip"
    second = tmp_path / "runtime-artifact" / "runtime.zip"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"1234")
    second.write_bytes(b"1234567")
    assert mounted_runtime_archive(tmp_path, min_bytes=1) == second


def test_mounted_runtime_bundle_selects_largest_copy(tmp_path: Path) -> None:
    """Kernel 输出同时含两份 runtime.bin 时选择最大的完整文件喵。"""
    from scripts.kaggle_teacher import mounted_runtime_bundle

    first = tmp_path / "runtime-upload" / "runtime.bin"
    second = tmp_path / "runtime-artifact" / "runtime.bin"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"MOSS-RUNTIME-TAR-1\n1234")
    second.write_bytes(b"MOSS-RUNTIME-TAR-1\n1234567")
    assert mounted_runtime_bundle(tmp_path, min_bytes=1) == second


def test_extract_runtime_bundle_preserves_special_member_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bundle 内方括号、空格、加号成员名必须原样解压并逐字节一致喵。"""
    import io
    import tarfile

    from scripts.kaggle_teacher import (
        GPU_RUNTIME_BUNDLE_MAGIC,
        extract_runtime_bundle,
    )

    names = {
        "manifest.json": b"{}\n",
        "setuptools/_vendor/jaraco/text/Lorem ipsum.txt": b"lorem\n",
        "torch-2.14.0+cu130.dist-info/METADATA": b"Name: torch\n",
        "triton/backends/nvidia/bin/ptxas": b"ptxas\n",
        (
            "vllm/model_executor/layers/fused_moe/configs/"
            "E=128,N=384,device_name=AMD_Instinct_MI300X,"
            "dtype=fp8_w8a8,block_shape=[128,128].json"
        ): b"{}\n",
    }
    bundle = tmp_path / "runtime.bin"
    with bundle.open("wb") as raw:
        raw.write(GPU_RUNTIME_BUNDLE_MAGIC)
        with tarfile.open(fileobj=raw, mode="w") as archive:
            for name, data in names.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith("/ptxas") else 0o644
                archive.addfile(info, io.BytesIO(data))

    destination = tmp_path / "extracted"
    observed_modes: dict[str, int] = {}

    def record_chmod(path: Path, mode: int) -> None:
        observed_modes[path.relative_to(destination).as_posix()] = mode

    monkeypatch.setattr(Path, "chmod", record_chmod)
    result = extract_runtime_bundle(bundle, destination, report_seconds=0)
    assert result == destination
    for name, data in names.items():
        assert (destination / Path(name)).read_bytes() == data
    assert observed_modes["triton/backends/nvidia/bin/ptxas"] == 0o755
    assert (destination / ".extract-complete").is_file()


def test_preflight_kernel_metadata_is_cpu_only() -> None:
    """预检 Kernel 必须关闭 GPU、TPU 和联网，只挂目标 Dataset喵。"""
    from scripts.kaggle_teacher import preflight_kernel_metadata

    metadata = preflight_kernel_metadata(
        "caller",
        "caller/moss-teacher-gpu-runtime-bf16",
    )
    assert metadata["enable_gpu"] is False
    assert metadata["enable_tpu"] is False
    assert metadata["enable_internet"] is False
    assert metadata["dataset_sources"] == [
        "caller/moss-teacher-gpu-runtime-bf16"
    ]
    assert metadata["id"] == "caller/moss-runtime-mount-preflight"


def test_run_spec_shard_stride_owns_subset() -> None:
    """分段运行的会话只认自己那一组分片喵。"""
    from scripts.kaggle_teacher import RunSpec

    spec = RunSpec(
        corpus="caller/moss-corpus",
        corpus_version=1,
        shard_bytes=1,
        session_seconds=60,
        backend="gpu",
        shard_stride=3,
        shard_offset=1,
    )
    assert [index for index in range(7) if spec.owns_shard(index)] == [1, 4]


def test_run_spec_rejects_bad_stride_and_offset() -> None:
    """跨度为零或偏移越界时必须报错喵。"""
    from scripts.kaggle_teacher import RunSpec

    with pytest.raises(ValueError, match="跨度"):
        RunSpec(
            corpus="caller/moss-corpus",
            corpus_version=1,
            shard_bytes=1,
            session_seconds=60,
            backend="gpu",
            shard_stride=0,
        )
    with pytest.raises(ValueError, match="偏移"):
        RunSpec(
            corpus="caller/moss-corpus",
            corpus_version=1,
            shard_bytes=1,
            session_seconds=60,
            backend="gpu",
            shard_stride=2,
            shard_offset=2,
        )


def test_shard_indices_stay_global_under_stride() -> None:
    """分段运行不重编号，第 6 个分片永远叫 p0006喵。"""
    from scripts.kaggle_teacher import Job, Row, RunSpec, _part_handle, plan_shards

    rows = [Row(f"p{index}", "x", 1) for index in range(10)]
    shards = plan_shards(rows, 1)
    assert [shard.index for shard in shards] == list(range(1, 11))

    spec = RunSpec(
        corpus="acct/moss-corpus",
        corpus_version=1,
        shard_bytes=1,
        session_seconds=60,
        backend="gpu",
        shard_stride=2,
        shard_offset=0,
    )
    job = Job(spec, "acct", ())
    assert _part_handle(job, shards[5]).endswith("-p0006")


def test_stride_offsets_partition_shards_disjointly() -> None:
    """各偏移负责的分片互不重叠且合起来覆盖全部分片喵。"""
    from scripts.kaggle_teacher import Row, RunSpec, plan_shards

    rows = [Row(f"p{index}", "x", 1) for index in range(12)]
    shards = plan_shards(rows, 1)
    all_indices = [shard.index for shard in shards]
    for stride in (2, 3, 5):
        covered: list[int] = []
        for offset in range(stride):
            spec = RunSpec(
                corpus="acct/moss-corpus",
                corpus_version=1,
                shard_bytes=1,
                session_seconds=60,
                backend="gpu",
                shard_stride=stride,
                shard_offset=offset,
            )
            owned = [index for index in all_indices if spec.owns_shard(index)]
            assert owned, f"偏移 {offset} 不应为空"
            covered.extend(owned)
        assert sorted(covered) == all_indices
        assert len(covered) == len(set(covered))


def test_gpu_preflight_kernel_metadata_uses_dual_t4() -> None:
    """GPU 门禁必须走双 T4 并只挂运行时与教师模型喵。"""
    from scripts.kaggle_teacher import (
        GPU_ACCELERATOR,
        gpu_preflight_kernel_metadata,
    )

    metadata = gpu_preflight_kernel_metadata(
        "caller",
        "caller/moss-teacher-gpu-runtime-bf16/4",
        "caller/qwen3-5-9b-bf16/Transformers/default/1",
    )
    assert metadata["enable_gpu"] is True
    assert metadata["machine_shape"] == GPU_ACCELERATOR
    assert metadata["dataset_sources"] == [
        "caller/moss-teacher-gpu-runtime-bf16/4"
    ]
    assert metadata["model_sources"] == [
        "caller/qwen3-5-9b-bf16/Transformers/default/1"
    ]
    assert metadata["id"] == "caller/moss-gpu-runtime-gate"


def test_runtime_preflight_checks_manifest_and_ptxas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """预检必须读取 manifest 指纹并实际执行 ptxas喵。"""
    import io
    from contextlib import redirect_stdout

    from scripts import kaggle_teacher

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "manifest.json").write_text(
        json.dumps(
            {
                "format": kaggle_teacher.GPU_RUNTIME_CACHE_FORMAT,
                "probe": {
                    "torch": "2.14.0+cu130",
                    "torchvision": "0.29.0+cu130",
                    "vllm": "0.34.0",
                    "transformers": "5.21.0",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bundle = tmp_path / "runtime.bin"
    bundle.write_bytes(b"MOSS-RUNTIME-TAR-1\n")
    monkeypatch.setattr(
        kaggle_teacher,
        "mounted_runtime_bundle",
        lambda *_args, **_kwargs: bundle,
    )
    monkeypatch.setattr(
        kaggle_teacher,
        "extract_runtime_bundle",
        lambda *_args, **_kwargs: runtime,
    )
    ptxas_calls: list[Path] = []

    def fake_validate(directory: Path) -> str:
        """记录被检查的 runtime 目录喵。"""
        ptxas_calls.append(directory)
        return "ptxas 13.0"

    monkeypatch.setattr(kaggle_teacher, "validate_runtime_ptxas", fake_validate)
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert kaggle_teacher.runtime_preflight(tmp_path) == 0
    assert ptxas_calls == [runtime]
    assert "RUNTIME_PREFLIGHT_RESULT=" in buffer.getvalue()


def test_runtime_preflight_rejects_version_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """manifest 指纹不符时必须在 GPU 启动前失败喵。"""
    from scripts import kaggle_teacher

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "manifest.json").write_text(
        json.dumps(
            {
                "format": kaggle_teacher.GPU_RUNTIME_CACHE_FORMAT,
                "probe": {"torch": "2.13.0", "vllm": "0.34.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bundle = tmp_path / "runtime.bin"
    bundle.write_bytes(b"MOSS-RUNTIME-TAR-1\n")
    monkeypatch.setattr(
        kaggle_teacher,
        "mounted_runtime_bundle",
        lambda *_args, **_kwargs: bundle,
    )
    monkeypatch.setattr(
        kaggle_teacher,
        "extract_runtime_bundle",
        lambda *_args, **_kwargs: runtime,
    )
    with pytest.raises(RuntimeError, match="manifest 不匹配"):
        kaggle_teacher.runtime_preflight(tmp_path)


def test_gpu_cache_frontend_identity_is_transformers_bf16() -> None:
    """GPU 分片 metadata 必须记录双 T4 Transformers BF16 执行器喵。"""
    from scripts.kaggle_teacher import RunSpec, _frontend_identity

    spec = RunSpec(
        "owner/corpus",
        1,
        backend="gpu",
        runtime_cache="caller/runtime/1",
        model_cache="caller/model/Transformers/default/1",
    )
    assert _frontend_identity(spec) == ("transformers-accelerate", "5.21.0")


def test_gpu_runtime_requires_causal_conv1d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU 启动前必须确认 causal_conv1d 与 CUDA 扩展可导入喵。"""
    import importlib
    import importlib.metadata
    from types import SimpleNamespace

    from scripts import kaggle_teacher

    package = SimpleNamespace(
        causal_conv1d_fn=lambda: None,
        causal_conv1d_update=lambda: None,
    )
    extension = SimpleNamespace(__file__="/runtime/causal_conv1d_cuda.so")

    def fake_import(name: str):
        """返回对应模块替身，验证检查顺序与接口喵。"""
        return extension if name == "causal_conv1d_cuda" else package

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "1.7.0" if name == "causal_conv1d" else pytest.fail(name),
    )
    assert kaggle_teacher.validate_causal_conv1d_runtime()["version"] == "1.7.0"


def test_causal_conv1d_bf16_execution_compares_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BF16 实算门禁必须比较形状、有限值和参考输出喵。"""
    import sys
    import types

    from scripts.kaggle_teacher import (
        _causal_conv1d_reference,
        validate_causal_conv1d_bf16_execution,
    )

    calls: list[tuple[str, tuple[int, ...], object]] = []

    def fake_conv(x, weight, bias, activation=None):
        """返回与原生参考完全一致的 BF16 输出并记录调用参数喵。"""
        calls.append((activation, tuple(weight.shape), x.dtype))
        return _causal_conv1d_reference(x, weight, bias, activation)

    package = types.ModuleType("causal_conv1d")
    package.causal_conv1d_fn = fake_conv
    monkeypatch.setitem(sys.modules, "causal_conv1d", package)

    metrics = validate_causal_conv1d_bf16_execution(device="cpu")
    assert metrics["max_absolute"] == 0.0
    assert metrics["mean_absolute"] == 0.0
    assert metrics["cosine"] == pytest.approx(1.0, rel=1e-5)
    assert calls == [
        ("silu", (64, 4), __import__("torch").bfloat16),
    ]


def test_causal_conv1d_bf16_execution_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """内核输出与原生参考不一致时必须让门禁失败喵。"""
    import sys
    import types

    import torch

    from scripts.kaggle_teacher import validate_causal_conv1d_bf16_execution

    def fake_conv(x, weight, bias, activation=None):
        """故意返回全零，模拟内核坏掉的输出喵。"""
        return torch.zeros_like(x)

    package = types.ModuleType("causal_conv1d")
    package.causal_conv1d_fn = fake_conv
    monkeypatch.setitem(sys.modules, "causal_conv1d", package)

    with pytest.raises(RuntimeError, match="对拍失败"):
        validate_causal_conv1d_bf16_execution(device="cpu")


def test_gpu_cli_selects_backend_and_batch_controls() -> None:
    """`--gpu` 应选择 GPU 后端，并保留可调批次参数喵。"""
    from scripts.kaggle_teacher import build_parser

    args = build_parser().parse_args(
        [
            "--gpu",
            "--gpu-batch-tokens",
            "4096",
            "--runtime-kernel",
            "caller/moss-teacher-cache-builder/5",
        ]
    )
    assert args.gpu is True
    assert args.backend == "tpu"
    assert args.gpu_batch_tokens == 4096
    assert args.runtime_kernel == "caller/moss-teacher-cache-builder/5"


def test_bfloat16_storage_round_trips_without_float16() -> None:
    """BF16 位存储保留 8 位指数并明确舍入到 7 位尾数喵。"""
    import torch

    from scripts.kaggle_teacher import bfloat16_bits, bfloat16_bits_to_float32

    values = np.array(
        [0.0, -0.0, 1.0, 1.00390625, 65504.0, -123.25],
        dtype=np.float32,
    )
    expected = torch.from_numpy(values).to(torch.bfloat16).to(torch.float32).numpy()
    bits = bfloat16_bits(values)
    assert bits.dtype == np.dtype("<u2")
    actual = bfloat16_bits_to_float32(bits)
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_cached_model_directory_validates_bf16_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """自有模型缓存必须校验 tokenizer、BF16 config 和全部分片喵。"""
    import hashlib

    from scripts import kaggle_teacher

    tokenizer = b'{"tokenizer":"test"}'
    tokenizer_hash = hashlib.sha256(tokenizer).hexdigest()
    monkeypatch.setattr(kaggle_teacher, "TOKENIZER_SHA256", tokenizer_hash)
    (tmp_path / "tokenizer.json").write_bytes(tokenizer)
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"dtype": "bfloat16"}}),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "model-00001.safetensors").write_bytes(b"weights")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": kaggle_teacher.GPU_MODEL_CACHE_FORMAT,
                "revision": kaggle_teacher.MODEL_REVISION,
                "tokenizer_sha256": tokenizer_hash,
            }
        ),
        encoding="utf-8",
    )
    kaggle_teacher.validate_cached_model_directory(tmp_path)


def test_tokenizer_reuses_mounted_model_without_hub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离线运行时必须从已挂载模型读取 tokenizer，不能调用 Hub喵。"""
    import hashlib
    import sys
    import types

    from scripts import kaggle_teacher

    tokenizer = b'{"tokenizer":"mounted"}'
    tokenizer_hash = hashlib.sha256(tokenizer).hexdigest()
    model_directory = tmp_path / "model"
    model_directory.mkdir()
    tokenizer_path = model_directory / "tokenizer.json"
    tokenizer_path.write_bytes(tokenizer)

    def unexpected_download(*_args, **_kwargs):
        """旧实现进入这里时，测试必须失败而不是访问网络喵。"""
        pytest.fail("离线 tokenizer 仍然调用了 hf_hub_download")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = unexpected_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("MOSS_TEACHER_MODEL_PATH", str(model_directory))
    monkeypatch.setattr(kaggle_teacher, "TOKENIZER_SHA256", tokenizer_hash)

    assert kaggle_teacher._ensure_tokenizer(tmp_path / "work") == tokenizer_path


def test_mount_resolves_both_kaggle_layouts(tmp_path: Path) -> None:
    """验证旧版 slug 目录和新版 owner/slug 目录的自动挂载路径。"""
    from scripts.kaggle_teacher import mounted_dataset

    old = tmp_path / "legacy-data"
    new = tmp_path / "datasets" / "other" / "new-data"
    old.mkdir()
    new.mkdir(parents=True)
    assert mounted_dataset(tmp_path, "owner/legacy-data") == old
    assert mounted_dataset(tmp_path, "other/new-data") == new
    with pytest.raises(FileNotFoundError, match="owner/missing"):
        mounted_dataset(tmp_path, "owner/missing")


def test_completed_mounted_parts_publish_index_without_opening_model(tmp_path: Path) -> None:
    """已有完整分片时只汇总 sink、发布索引，预期教师初始化次数为零。"""
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE, Features, Job, RunSpec, plan_shards, read_corpus, run_feature_job,
        write_shard,
    )

    inputs = tmp_path / "input"
    corpus = inputs / "corpus"
    corpus.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    write_corpus(corpus / "prompts.jsonl", [("a", "abc", 3)])
    rows, fingerprint = read_corpus(corpus / "prompts.jsonl", limit=None)
    spec = RunSpec("someone/corpus", 2)
    part = f"account/{spec.slug}-p0001"
    write_shard(
        inputs / part.split("/")[1], rows, plan_shards(rows, 3)[0], spec, fingerprint,
        lambda _texts: [[1, 2, 3]],
        lambda _ids: [
            Features(np.zeros((3, HIDDEN_SIZE), np.float32), np.ones(HIDDEN_SIZE))
        ],
        16, 4,
    )
    published: list[str] = []

    def publish(handle: str, directory: Path) -> None:
        """读取待发布完成索引，确认它引用已挂载分片并输出总 sink。"""
        published.append(handle)
        index = json.loads((directory / "done.json").read_text(encoding="utf-8"))
        assert index["parts"][0]["dataset"] == part
        assert index["n_tokens"] == 3
        assert np.load(directory / "sink.npy")[0] == 1

    def unexpected_model(_length: int):
        """完成分片已经挂载，触发模型初始化即失败。"""
        pytest.fail("恢复后重复下载了模型")

    assert run_feature_job(Job(spec, "account", (part,)), inputs, work, unexpected_model, publish)
    assert published == [f"account/{spec.slug}-done"]


def test_one_model_processes_all_missing_shards_in_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """两片都缺失时，预期只初始化一次教师并在同会话发布两片和完成索引喵。"""
    import hashlib

    from scripts.kaggle_teacher import (
        HIDDEN_SIZE, Features, Job, RunSpec, run_feature_job,
    )

    inputs = tmp_path / "input"
    corpus = inputs / "corpus"
    corpus.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    write_corpus(corpus / "prompts.jsonl", [("a", "aa", 2), ("b", "bb", 2), ("c", "cc", 2)])
    model_directory = tmp_path / "model"
    model_directory.mkdir()
    tokenizer_bytes = b'{"tokenizer":"mounted"}'
    tokenizer_path = model_directory / "tokenizer.json"
    tokenizer_path.write_bytes(tokenizer_bytes)
    shard_bytes = 512 * 1024**2 + 5 * HIDDEN_SIZE * 2
    spec = RunSpec(
        "someone/corpus",
        4,
        shard_bytes=shard_bytes,
        backend="gpu",
        runtime_cache="account/runtime/1",
        model_cache="account/model/Transformers/default/1",
    )
    calls: list[int] = []
    published: list[str] = []

    class FakeEncoding:
        """提供随机分词对象需要的最小 `ids` 字段喵。"""

        def __init__(self, _text: str) -> None:
            self.ids = [1, 2]

    class FakeTokenizer:
        """固定返回两 token，避免测试加载真实分词器喵。"""

        @classmethod
        def from_file(cls, path: str):
            """模拟 tokenizers 的加载入口喵。"""
            assert Path(path) == tokenizer_path
            return cls()

        def encode_batch(self, texts: list[str], add_special_tokens: bool):
            """返回未使用特殊 token 的逐字符编码喵。"""
            assert add_special_tokens is False
            return [FakeEncoding(text) for text in texts]

    monkeypatch.setenv("MOSS_TEACHER_MODEL_PATH", str(model_directory))
    monkeypatch.setattr(
        "scripts.kaggle_teacher.TOKENIZER_SHA256",
        hashlib.sha256(tokenizer_bytes).hexdigest(),
    )
    monkeypatch.setattr("tokenizers.Tokenizer.from_file", FakeTokenizer.from_file)

    def factory(max_length: int):
        """记录模型初始化次数并返回按 token 数生成小特征的替身喵。"""
        calls.append(max_length)

        def encode(ids: list[list[int]]):
            """返回每个 token 两行、每行两 token 的测试向量喵。"""
            return [
                Features(
                    np.arange(len(seq) * HIDDEN_SIZE, dtype=np.float32).reshape(
                        len(seq), HIDDEN_SIZE
                    ).astype(np.float32),
                    np.ones(HIDDEN_SIZE, dtype=np.float32),
                )
                for seq in ids
            ]

        return encode

    def publish(handle: str, _directory: Path) -> None:
        """记录发布顺序并写入空文件喵。"""
        published.append(handle)

    assert run_feature_job(Job(spec, "account"), inputs, work, factory, publish)
    assert calls == [2]
    assert published == [
        f"account/{spec.slug}-p0001",
        f"account/{spec.slug}-p0002",
        f"account/{spec.slug}-done",
    ]


def test_next_shard_requires_time_for_the_whole_previous_shard() -> None:
    """剩余时间不足上一整片耗时时，预期不启动下一片喵。"""
    from scripts.kaggle_teacher import can_start_next_shard

    assert can_start_next_shard(
        now=1_000.0,
        deadline=5_000.0,
        previous_shard_seconds=3_000.0,
    )
    assert not can_start_next_shard(
        now=1_000.0,
        deadline=4_000.0,
        previous_shard_seconds=3_000.0,
    )


def test_default_session_budget_matches_kaggle_gpu_limit() -> None:
    """默认单会话预算应使用 Kaggle GPU 的 12 小时上限喵。"""
    from scripts.kaggle_teacher import build_parser

    assert build_parser().parse_args([]).session_hours == 12.0


def test_prompt_identity_rejects_swapped_tpu_outputs() -> None:
    """输入两条不同 token 序列，输出被交换时预期在写盘前报顺序错误喵。"""
    from scripts.kaggle_teacher import validate_prompt_identity

    class Output:
        """模拟 vLLM 输出携带的 prompt_token_ids喵。"""

        def __init__(self, ids: list[int]) -> None:
            self.prompt_token_ids = ids

    expected = [[11, 12], [21, 22]]
    validate_prompt_identity(expected, [Output([11, 12]), Output([21, 22])])
    with pytest.raises(ValueError, match="顺序"):
        validate_prompt_identity(expected, [Output([21, 22]), Output([11, 12])])


def test_model_preflight_validates_shape_and_finite_values() -> None:
    """预检只接受单行、正确宽度且有限的 hidden 与 sink喵。"""
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE,
        Features,
        run_model_preflight,
        validate_preflight_features,
    )

    good = Features(
        np.ones((3, HIDDEN_SIZE), dtype=np.float32),
        np.ones(HIDDEN_SIZE, dtype=np.float32),
    )
    validate_preflight_features([good], 3)
    sent = []

    def encode(ids: list[list[int]]):
        sent.append(ids)
        return [
            Features(
                np.ones((len(seq), HIDDEN_SIZE), dtype=np.float32),
                np.ones(HIDDEN_SIZE, dtype=np.float32),
            )
            for seq in ids
        ]

    run_model_preflight(encode, list(range(32)))
    assert sent == [[list(range(16))]]

    bad = Features(
        np.full((3, HIDDEN_SIZE), np.nan, dtype=np.float32),
        np.ones(HIDDEN_SIZE, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="NaN"):
        validate_preflight_features([bad], 3)
    with pytest.raises(RuntimeError, match="hidden"):
        validate_preflight_features([good], 4)


def test_materialize_runtime_copies_mounted_tree(tmp_path: Path) -> None:
    """只读 Dataset runtime 必须先复制到本地盘再导入喵。"""
    from scripts.kaggle_teacher import materialize_runtime

    source = tmp_path / "mounted"
    (source / "torch" / "lib").mkdir(parents=True)
    (source / "manifest.json").write_text("{}\n", encoding="utf-8")
    binary = source / "torch" / "lib" / "libtorch.so"
    binary.write_bytes(b"runtime-bytes")
    destination = tmp_path / "local"
    result = materialize_runtime(source, destination)
    assert result == destination
    assert (destination / "manifest.json").read_text(encoding="utf-8") == "{}\n"
    assert (
        destination / "torch" / "lib" / "libtorch.so"
    ).read_bytes() == b"runtime-bytes"
    assert (destination / ".copy-complete").is_file()


def test_extract_runtime_archive_reports_and_preserves_tree(tmp_path: Path) -> None:
    """单文件 runtime 解压后应恢复 RECORD 中的原始包路径喵。"""
    import zipfile

    from scripts.kaggle_teacher import extract_runtime_archive

    archive = tmp_path / "runtime.zip"
    original = "setuptools/_vendor/jaraco/text/Lorem ipsum.txt"
    sanitized = "setuptools/_vendor/jaraco/text/Lorem_ipsum.txt"
    ptxas = zipfile.ZipInfo("triton/backends/nvidia/bin/ptxas")
    ptxas.create_system = 3
    ptxas.external_attr = 0o100755 << 16
    with zipfile.ZipFile(archive, "w") as payload:
        payload.writestr("manifest.json", "{}\n")
        payload.writestr(
            "setuptools-0.0.dist-info/RECORD",
            f"{original},,\n",
        )
        payload.writestr(sanitized, "lorem\n")
        payload.writestr("torch/lib/libtorch.so", b"runtime")
        payload.writestr(ptxas, b"ptxas\n")
    destination = tmp_path / "extracted"
    result = extract_runtime_archive(archive, destination, report_seconds=0)
    assert result == destination
    assert (destination / "manifest.json").read_text(encoding="utf-8") == "{}\n"
    assert (
        destination / "torch" / "lib" / "libtorch.so"
    ).read_bytes() == b"runtime"
    assert (destination / Path(original)).read_text(encoding="utf-8") == "lorem\n"
    assert not (destination / Path(sanitized)).exists()
    assert (destination / ".extract-complete").is_file()


def test_extract_runtime_archive_restores_unix_executable_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """归档里的 Unix 执行位必须在解压时恢复，包含 ptxas 喵。"""
    import zipfile

    from scripts.kaggle_teacher import extract_runtime_archive

    archive = tmp_path / "runtime.zip"
    executable = "triton/backends/nvidia/bin/ptxas"
    info = zipfile.ZipInfo(executable)
    info.create_system = 3
    info.external_attr = 0o100755 << 16
    with zipfile.ZipFile(archive, "w") as payload:
        payload.writestr("manifest.json", "{}\n")
        payload.writestr(info, b"ptxas\n")

    destination = tmp_path / "extracted"
    observed_modes: dict[str, int] = {}

    def record_chmod(path: Path, mode: int) -> None:
        observed_modes[path.relative_to(destination).as_posix()] = mode

    monkeypatch.setattr(Path, "chmod", record_chmod)
    extract_runtime_archive(archive, destination, report_seconds=0)

    assert observed_modes[executable] == 0o755


def test_validate_runtime_executable_metadata_rejects_ptxas_without_execute() -> None:
    """旧归档若未保存 ptxas 执行位，应在模型加载前直接拒绝喵。"""
    import zipfile

    from scripts.kaggle_teacher import validate_runtime_executable_metadata

    ptxas = zipfile.ZipInfo("triton/backends/nvidia/bin/ptxas")
    ptxas.create_system = 3
    ptxas.external_attr = 0o100644 << 16
    with pytest.raises(RuntimeError, match="缺少 Unix 执行位"):
        validate_runtime_executable_metadata([ptxas])


def test_validate_runtime_ptxas_requires_successful_version_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU runtime 重启前必须实际执行 ptxas --version 喵。"""
    import subprocess

    from scripts.kaggle_teacher import validate_runtime_ptxas

    ptxas = tmp_path / "triton/backends/nvidia/bin/ptxas"
    ptxas.parent.mkdir(parents=True)
    ptxas.write_bytes(b"binary")
    observed: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        observed.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="Cuda compilation tools, release 13.0\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    version = validate_runtime_ptxas(tmp_path)

    assert observed == [[str(ptxas), "--version"]]
    assert version == "Cuda compilation tools, release 13.0"


def test_batch_parity_rejects_reordered_vectors() -> None:
    """批次结果与单条结果错位时余弦下降，预期拒绝继续写盘喵。"""
    from scripts.kaggle_teacher import validate_batch_parity

    reference = [
        np.array([[1.0, 0.0], [0.0, 1.0]], np.float32),
        np.array([[0.0, 1.0], [-1.0, 0.0]], np.float32),
    ]
    batched = [reference[0], reference[1].copy()]
    metrics = validate_batch_parity(batched, reference, threshold=0.995)
    assert metrics["min_cosine"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="余弦"):
        validate_batch_parity([reference[1], reference[0]], reference, threshold=0.995)


def test_stage_kernel_embeds_config_without_touching_source(tmp_path: Path) -> None:
    """输入源脚本和续跑列表，预期暂存脚本含配置且源文件保持占位符喵。"""
    from scripts.kaggle_teacher import RunSpec, kernel_metadata, stage_kernel

    source = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_teacher.py"
    original = source.read_text(encoding="utf-8")
    spec = RunSpec("owner/corpus", 7)
    config = {
        "account": "caller",
        "corpus": spec.corpus,
        "corpus_version": spec.corpus_version,
        "shard_bytes": spec.shard_bytes,
        "session_seconds": spec.session_seconds,
        "completed_parts": ["caller/moss-teacher-v7-p0001"],
    }
    stage_kernel(tmp_path, source, kernel_metadata("caller", spec, []), config)
    staged = (tmp_path / "kaggle_teacher.py").read_text(encoding="utf-8")
    ast.parse(staged)
    assert 'RUNTIME_CONFIG_JSON = "{}"' not in staged
    assert "moss-teacher-v7-p0001" in staged
    assert source.read_text(encoding="utf-8") == original


def test_done_marker_requires_every_referenced_part_to_validate(tmp_path: Path) -> None:
    """完成标记存在时仍复验 raw；末尾多一字节预期报错且不初始化模型喵。"""
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE, CACHE_FORMAT, Features, Job, RunSpec, plan_shards, read_corpus,
        run_feature_job, write_shard,
    )

    inputs = tmp_path / "input"
    corpus = inputs / "corpus"
    corpus.mkdir(parents=True)
    write_corpus(corpus / "prompts.jsonl", [("a", "aa", 2)])
    rows, fingerprint = read_corpus(corpus / "prompts.jsonl", limit=None)
    spec = RunSpec("someone/corpus", 5)
    shard = plan_shards(rows, 2)[0]
    part = f"account/{spec.slug}-p0001"
    write_shard(
        inputs / part.split("/")[1], rows, shard, spec, fingerprint,
        lambda _texts: [[1, 2]],
        lambda _ids: [
            Features(np.ones((2, HIDDEN_SIZE), np.float32), np.ones(HIDDEN_SIZE))
        ],
        2, 8,
    )
    done = inputs / f"{spec.slug}-done"
    done.mkdir()
    (done / "done.json").write_text(
        json.dumps(
            {
                "format": CACHE_FORMAT,
                "complete": True,
                "corpus": "someone/corpus",
                "corpus_version": 5,
                "corpus_fingerprint": fingerprint,
                "n_prompts": 1,
                "n_tokens": 2,
                    "hidden_size": HIDDEN_SIZE,
                    "dtype": "bfloat16",
                    "dtype_storage": "uint16_little_endian_bfloat16",
                    "backend": "tpu",
                    "sink_excluded_from_fit": True,
                    "feature_order": "corpus_row_order_then_token_order",
                "parts": [
                    {
                        "dataset": part,
                        "shard_index": 1,
                        "row_start": 0,
                        "row_stop": 1,
                        "tokens": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    np.save(done / "sink.npy", np.ones(HIDDEN_SIZE, dtype=np.float32))

    def unexpected_model(_length: int):
        """完成校验不应加载教师喵。"""
        pytest.fail("完成标记复验时初始化了模型")

    work = tmp_path / "work"
    work.mkdir()
    job = Job(spec, "account")
    from scripts.kaggle_teacher import verify_completed_cache

    assert verify_completed_cache(job, inputs)
    assert run_feature_job(job, inputs, work, unexpected_model, lambda _h, _p: None)
    with (inputs / part.split("/")[1] / "teacher.raw").open("ab") as raw:
        raw.write(b"\0")
    with pytest.raises(ValueError, match="字节"):
        run_feature_job(
            Job(spec, "account"), inputs, work, unexpected_model, lambda _h, _p: None
        )


def test_runtime_done_probe_runs_before_model_runtime() -> None:
    """运行时入口应提供不加载教师的完成探测函数喵。"""
    from scripts.kaggle_teacher import verify_completed_cache

    assert callable(verify_completed_cache)


def test_embedded_runtime_config_bypasses_local_launcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kaggle 暂存脚本没有 CLI 参数，嵌入配置必须直接进入运行时喵。"""
    from scripts import kaggle_teacher

    monkeypatch.setattr(
        kaggle_teacher,
        "RUNTIME_CONFIG_JSON",
        '{"backend":"gpu"}',
    )
    monkeypatch.setattr(kaggle_teacher, "runtime_main", lambda: 17)
    monkeypatch.setattr(
        kaggle_teacher,
        "launch",
        lambda _args: pytest.fail("嵌入运行配置不应进入本地推送器喵"),
    )
    assert kaggle_teacher.main([]) == 17


def test_publish_dataset_uses_existing_kaggle_api_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已有 Dataset 必须走缓存构建器验证过的版本上传 API喵。"""
    from scripts.kaggle_teacher import _publish_dataset

    (tmp_path / "teacher.raw").write_bytes(b"teacher")

    class FakeApi:
        """记录版本上传参数并返回 Kaggle 风格成功响应喵。"""

        def __init__(self) -> None:
            """初始化调用记录喵。"""
            self.created: tuple[str, dict] | None = None

        def authenticate(self) -> None:
            """跳过真实认证喵。"""

        def dataset_status(self, handle: str) -> str:
            """模拟目标 Dataset 已经存在喵。"""
            assert handle == "account/teacher-part"
            return "ready"

        def dataset_create_version(self, directory: str, **kwargs):
            """记录真实版本上传所需的参数喵。"""
            self.created = (directory, kwargs)
            return type(
                "Response",
                (),
                {
                    "error": "",
                    "ref": "account/teacher-part/2",
                    "status": "DatasetVersionCreated",
                },
            )()

    fake = FakeApi()
    import importlib

    kaggle_api_module = importlib.import_module("kaggle.api.kaggle_api_extended")
    monkeypatch.setattr(kaggle_api_module, "KaggleApi", lambda: fake)
    _publish_dataset("account/teacher-part", tmp_path)
    assert fake.created == (
        str(tmp_path),
        {
            "version_notes": f"potatoforge_moss_teacher_cache_v2: {tmp_path.name}",
            "quiet": False,
            "convert_to_csv": False,
            "dir_mode": "skip",
        },
    )
    metadata = json.loads(
        (tmp_path / "dataset-metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["id"] == "account/teacher-part"


def test_complete_registry_rejects_missing_contiguous_part() -> None:
    """完成索引和零散分片不足以跳过；p0002 缺失时必须拒绝喵。"""
    from scripts.kaggle_teacher import validate_complete_registry

    class File:
        """模拟 Kaggle 文件清单项喵。"""

        def __init__(self, name: str) -> None:
            self.name = name

    class Api:
        """按引用返回固定文件名清单喵。"""

        def dataset_list_files(self, ref: str, page_size: int):
            """按引用返回清单并确认调用方使用合规页大小喵。"""
            assert page_size == 200
            names = {
                "account/moss-teacher-v6-p0001": ["teacher.raw", "sink_sum.npy", "meta.json"],
                "account/moss-teacher-v6-p0003": ["teacher.raw", "sink_sum.npy", "meta.json"],
                "account/moss-teacher-v6-done": ["done.json", "sink.npy"],
            }[ref]
            return type("Response", (), {"dataset_files": [File(name) for name in names]})()

    with pytest.raises(ValueError, match="连续"):
        validate_complete_registry(
            Api(),
            "account",
            "moss-teacher-v6",
            [
                "account/moss-teacher-v6-p0001",
                "account/moss-teacher-v6-p0003",
            ],
            "account/moss-teacher-v6-done",
        )


def test_complete_registry_accepts_contiguous_schema_files() -> None:
    """连续两片及完成索引文件齐全时，预期返回分片数喵。"""
    from scripts.kaggle_teacher import validate_complete_registry

    class File:
        """模拟 Kaggle 文件清单项喵。"""

        def __init__(self, name: str) -> None:
            self.name = name

    class Api:
        """为两片与完成索引返回完整文件清单喵。"""

        def dataset_list_files(self, ref: str, page_size: int):
            """按引用生成至少包含必需文件的响应喵。"""
            assert page_size == 200
            names = (
                ["done.json", "sink.npy"]
                if ref.endswith("-done")
                else ["teacher.raw", "sink_sum.npy", "meta.json"]
            )
            return type("Response", (), {"dataset_files": [File(name) for name in names]})()

    count = validate_complete_registry(
        Api(),
        "account",
        "moss-teacher-v6",
        [
            "account/moss-teacher-v6-p0001",
            "account/moss-teacher-v6-p0002",
        ],
        "account/moss-teacher-v6-done",
    )
    assert count == 2
