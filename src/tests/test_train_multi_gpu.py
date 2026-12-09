"""双 T4 训练核心的分片读取、闭式拟合与统计归约测试喵。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, list[list[np.ndarray]]]:
    """写入三条语料、两个教师分片和完成索引，返回挂载根与 rows 路径喵。"""
    from scripts.kaggle_teacher import bfloat16_bits

    input_root = tmp_path / "input"
    corpus = input_root / "moss-corpus"
    corpus.mkdir(parents=True)
    rows = [
        {"id": "a", "text": "aa", "n_tokens": 3},
        {"id": "b", "text": "bbb", "n_tokens": 2},
        {"id": "c", "text": "cccc", "n_tokens": 4},
    ]
    prompts = corpus / "prompts.jsonl"
    prompts.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    fingerprint = hashlib.sha256(prompts.read_bytes()).hexdigest()
    d_out = 4
    per_part = [
        [
            np.full((3, d_out), 10.0, np.float32),
            np.full((2, d_out), 20.0, np.float32),
        ],
        [np.full((4, d_out), 30.0, np.float32)],
    ]
    parts = ["owner/moss-teacher-v1-p0001", "owner/moss-teacher-v1-p0002"]
    starts = [0, 2]
    stops = [2, 3]
    tokens = [5, 4]
    for part_index, (handle, start, stop, token_count) in enumerate(
        zip(parts, starts, stops, tokens), 1
    ):
        directory = input_root / handle.split("/")[1]
        directory.mkdir()
        raw = bfloat16_bits(np.concatenate(per_part[part_index - 1], axis=0))
        raw.tofile(directory / "teacher.raw")
        sink_sum = np.full(d_out, float(part_index), dtype=np.float64)
        np.save(directory / "sink_sum.npy", sink_sum)
        meta = {
            "format": "potatoforge_moss_teacher_cache_v2",
            "corpus": "owner/moss-corpus",
            "corpus_version": 1,
            "corpus_fingerprint": fingerprint,
            "shard_index": part_index,
            "row_start": start,
            "row_stop": stop,
            "prompt_ids": [row["id"] for row in rows[start:stop]],
            "lengths": [row["n_tokens"] for row in rows[start:stop]],
            "n_tokens": token_count,
            "hidden_size": d_out,
            "dtype": "bfloat16",
            "dtype_storage": "uint16_little_endian_bfloat16",
            "raw_includes_sink": True,
            "sink_excluded_from_fit": True,
            "feature_order": "corpus_row_order_then_token_order",
            "model": "Qwen/Qwen3.5-9B",
            "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "tokenizer_sha256": (
                "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
            ),
        }
        (directory / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
    done = input_root / "moss-teacher-v1-done"
    done.mkdir()
    np.save(done / "sink.npy", np.full(d_out, 2.0, dtype=np.float32))
    done_payload = {
        "format": "potatoforge_moss_teacher_cache_v2",
        "complete": True,
        "corpus": "owner/moss-corpus",
        "corpus_version": 1,
        "corpus_fingerprint": fingerprint,
        "n_prompts": len(rows),
        "n_tokens": sum(row["n_tokens"] for row in rows),
        "hidden_size": d_out,
        "dtype": "bfloat16",
        "dtype_storage": "uint16_little_endian_bfloat16",
        "raw_includes_sink": True,
        "parts": [
            {
                "dataset": handle,
                "shard_index": index,
                "row_start": start,
                "row_stop": stop,
                "tokens": token_count,
            }
            for index, (handle, start, stop, token_count) in enumerate(
                zip(parts, starts, stops, tokens), 1
            )
        ],
    }
    (done / "done.json").write_text(
        json.dumps(done_payload, ensure_ascii=False), encoding="utf-8"
    )
    return input_root, prompts, per_part


def test_spaced_taps_follow_reference_layer_axis() -> None:
    """自动 tap 在常见层数上包含 layer 0 和倒数第二层喵。"""
    from moss_small_encoder.train.taps import pick_spaced_taps

    assert pick_spaced_taps(24) == (0, -2, -4, -8, -12, -18)
    assert pick_spaced_taps(32) == (0, -2, -5, -11, -16, -24)
    assert pick_spaced_taps(4) == (0, 1, 2, 3)


def test_resolve_taps_supports_auto_and_manual_override() -> None:
    """`auto` 使用模型层数，逗号列表保留调用方给出的顺序喵。"""
    from moss_small_encoder.train.taps import resolve_taps

    assert resolve_taps("auto", 24) == (0, -2, -4, -8, -12, -18)
    assert resolve_taps("0,4,-2", 24) == (0, 4, -2)
    with pytest.raises(ValueError, match="自动 tap"):
        resolve_taps("auto", None)
    with pytest.raises(ValueError, match="超出"):
        resolve_taps("-26", 24)


def test_config_layer_count_reads_flat_and_text_config() -> None:
    """Qwen 嵌套配置和普通文本模型配置都能确定真实层数喵。"""
    from moss_small_encoder.train.taps import config_layer_count

    assert config_layer_count({"num_hidden_layers": 24}) == 24
    assert config_layer_count(
        {"text_config": {"num_hidden_layers": 32}}
    ) == 32


def test_sharded_teacher_cache_preserves_requested_order_and_drops_sink(
    tmp_path: Path,
) -> None:
    """请求顺序为 c、a、b，期望输出逐段保持该顺序且各丢第一 token喵。"""
    from moss_small_encoder.train.sharded import TeacherShardCache

    input_root, prompts, _ = _write_fixture(tmp_path)
    cache = TeacherShardCache.open(input_root, prompts)
    got = cache.read_prompts(np.array([2, 0, 1]), drop_first=True)
    assert cache.prompt_ids == ["a", "b", "c"]
    assert cache.lengths.tolist() == [3, 2, 4]
    assert got.shape == (2 + 1 + 3, 4)
    assert got[:, 0].tolist() == [30.0, 30.0, 30.0, 10.0, 10.0, 20.0]
    assert np.allclose(cache.sink, np.full(4, 2.0, dtype=np.float32))
    cache.close()


def test_sharded_teacher_cache_rejects_done_fingerprint_mismatch(tmp_path: Path) -> None:
    """语料换一行后完成索引必须失效，不能把旧教师分片接到新提示词喵。"""
    from moss_small_encoder.train.sharded import TeacherShardCache

    input_root, prompts, _ = _write_fixture(tmp_path)
    with prompts.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "x", "text": "new", "n_tokens": 1}) + "\n")
    with pytest.raises(ValueError, match="指纹"):
        TeacherShardCache.open(input_root, prompts)


def test_sharded_teacher_cache_rejects_float16_targets(tmp_path: Path) -> None:
    """旧 FP16 目标不能静默进入 BF16 训练喵。"""
    from moss_small_encoder.train.sharded import TeacherShardCache

    input_root, prompts, _ = _write_fixture(tmp_path)
    meta_path = input_root / "moss-teacher-v1-p0001" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["dtype"] = "float16"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="bfloat16"):
        TeacherShardCache.open(input_root, prompts)


def _linear_accumulator(
    n: int = 600, d_in: int = 12, d_out: int = 8, seed: int = 7
):
    """构造已知学生到教师线性映射的 Ridge 累加器喵。"""
    from moss_small_encoder.train.ridge import RidgeAccumulator

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d_in)).astype(np.float32)
    weight = rng.normal(size=(d_in, d_out)).astype(np.float32)
    y = x @ weight + 0.75
    accumulator = RidgeAccumulator(d_in, d_out, drop_first=0, device="cpu")
    accumulator.add(x, y)
    return accumulator, x, y


def test_projection_methods_recover_known_maps() -> None:
    """Ridge 恢复线性映射，Procrustes 恢复正交旋转和全局尺度喵。"""
    from moss_small_encoder.train.projection import fit_projection

    accumulator, x, y = _linear_accumulator()
    ridge = fit_projection(accumulator, method="ridge", ridge_lambda=1e-8)
    cosine = np.sum(ridge.predict(x) * y) / (
        np.linalg.norm(ridge.predict(x)) * np.linalg.norm(y)
    )
    assert cosine > 0.9999

    generator = torch.Generator().manual_seed(11)
    matrix = torch.randn((8, 8), generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(matrix)
    rotation = q.float().numpy()
    x2 = np.random.default_rng(12).normal(size=(800, 8)).astype(np.float32)
    shifted = x2 - x2.mean(0, keepdims=True)
    target = shifted @ rotation * 2.25 + 3.0
    from moss_small_encoder.train.ridge import RidgeAccumulator

    acc2 = RidgeAccumulator(8, 8, drop_first=0, device="cpu")
    acc2.add(x2, target)
    procrustes = fit_projection(acc2, method="procrustes")
    pred = procrustes.predict(x2[:100])
    reference = target[:100]
    cosine = np.sum(pred * reference) / (
        np.linalg.norm(pred) * np.linalg.norm(reference)
    )
    assert cosine > 0.9999
    assert procrustes.lam == 0.0


def test_ridge_norm_matches_training_target_variance() -> None:
    """ridge_norm 在训练集上的去均值总方差应贴近教师喵。"""
    from moss_small_encoder.train.projection import fit_projection

    accumulator, x, y = _linear_accumulator(n=500, d_in=6, d_out=4)
    solution = fit_projection(accumulator, method="ridge_norm", ridge_lambda=1e2)
    predicted = solution.predict(x)
    pred_centered = predicted - predicted.mean(0, keepdims=True)
    target_centered = y - y.mean(0, keepdims=True)
    ratio = np.square(pred_centered).sum() / np.square(target_centered).sum()
    assert ratio == pytest.approx(1.0, rel=2e-4)


def test_batches_respect_padded_token_cap() -> None:
    """补齐后 token 上限必须挡住「一条超长加一堆超短」的批喵。"""
    from moss_small_encoder.train.alignment import plan_prompt_batches

    lengths = [100] + [1] * 8
    batches = plan_prompt_batches(
        lengths,
        max_tokens=10_000,
        max_prompts=100,
        max_padded_tokens=250,
    )
    for batch in batches:
        padded = len(batch) * max(lengths[index] for index in batch)
        assert padded <= 250
    assert [index for batch in batches for index in batch] == list(range(len(lengths)))


def test_batches_respect_attention_token_cap() -> None:
    """注意力上限必须把长 prompt 压成小批，否则 SDPA 矩阵按平方吃显存喵。"""
    from moss_small_encoder.train.alignment import plan_prompt_batches

    lengths = [3235, 3152, 3056, 2967, 2843, 1200, 900, 30, 12]
    budget = 32768 * 1024
    batches = plan_prompt_batches(
        lengths,
        max_tokens=16384,
        max_prompts=32,
        max_padded_tokens=32768,
        max_attention_tokens=budget,
    )
    for batch in batches:
        span = max(lengths[index] for index in batch)
        assert len(batch) * span * span <= budget
    assert [index for batch in batches for index in batch] == list(range(len(lengths)))
    assert len(batches[0]) == 3


def test_attention_cap_keeps_oversized_prompt_alone() -> None:
    """单条自身超限时仍独占一批，绝不产生空批或死循环喵。"""
    from moss_small_encoder.train.alignment import plan_prompt_batches

    batches = plan_prompt_batches(
        [5000, 11],
        max_tokens=16384,
        max_prompts=32,
        max_padded_tokens=32768,
        max_attention_tokens=1024,
    )
    assert batches == [[0], [1]]


def test_add_tensor_matches_numpy_add() -> None:
    """GPU 直通累加与 numpy 累加必须给出同一统计量喵。"""
    from moss_small_encoder.train.ridge import RidgeAccumulator

    rng = np.random.default_rng(5)
    x = rng.normal(size=(63, 7)).astype(np.float32)
    y = rng.normal(size=(63, 3)).astype(np.float32)
    lengths = [21, 20, 22]
    numpy_acc = RidgeAccumulator(7, 3, drop_first=1, device="cpu")
    numpy_acc.add(x, y, lengths=lengths)
    tensor_acc = RidgeAccumulator(7, 3, drop_first=1, device="cpu")
    tensor_acc.add_tensor(
        torch.from_numpy(x), torch.from_numpy(y), lengths=lengths
    )
    assert tensor_acc.n == numpy_acc.n == 60
    for name in ("xx", "xy", "sx", "sy", "sx2", "sy2"):
        assert torch.allclose(
            getattr(tensor_acc, name), getattr(numpy_acc, name), atol=1e-4
        )


def test_prepared_batches_preserve_order_and_detect_length_mismatch() -> None:
    """后台对齐预取必须按批顺序返回，重分词长度不符要报错喵。"""
    from scripts.train_projection import _iter_prepared_batches

    class CharTokenizer:
        """逐字符 tokenizer 替身喵。"""

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return [ord(char) for char in text]

        def decode(self, ids):
            return "".join(chr(int(value)) for value in ids)

    texts = ["ab", "abc", "a"]
    items = list(
        _iter_prepared_batches(
            [[0, 1], [2]],
            texts,
            CharTokenizer(),
            CharTokenizer(),
            "same_token",
            {},
            0,
            [2, 3, 1],
        )
    )
    assert [item[0] for item in items] == [[0, 1], [2]]
    assert [tuple(item[3].shape) for item in items] == [(2, 3), (1, 1)]
    assert [item[2] for item in items] == [[2, 3], [1]]
    with pytest.raises(ValueError, match="重分词"):
        list(
            _iter_prepared_batches(
                [[1]],
                texts,
                CharTokenizer(),
                CharTokenizer(),
                "same_token",
                {},
                0,
                [2, 4, 1],
            )
        )


def test_teacher_prefetch_preserves_order_and_propagates_errors() -> None:
    """后台预读必须按批顺序返回，并把读取异常抛回主线程喵。"""
    from scripts.train_projection import _iter_teacher_reads

    calls: list[list[int]] = []

    class FakeCache:
        """记录读取顺序的教师缓存替身喵。"""

        def read_prompts(self, batch, drop_first=False):
            assert drop_first is False
            calls.append(list(batch))
            if batch == [9]:
                raise RuntimeError("boom")
            return np.array([[float(sum(batch))]], dtype=np.float32)

    rows = list(_iter_teacher_reads(FakeCache(), [[1, 2], [3], [4, 5]]))
    assert [float(row[0, 0]) for row in rows] == [3.0, 3.0, 9.0]
    assert calls == [[1, 2], [3], [4, 5]]

    with pytest.raises(RuntimeError, match="boom"):
        list(_iter_teacher_reads(FakeCache(), [[1], [9], [2]]))


def test_resolve_model_finds_nested_config_and_rejects_missing_absolute(
    tmp_path: Path,
) -> None:
    """嵌套挂载要唯一找到 config.json，绝对路径缺失必须直接失败喵。"""
    from scripts.train_projection import _resolve_model

    nested = tmp_path / "gemma" / "Transformers" / "gemma-3-270m" / "2"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    assert _resolve_model(str(tmp_path)) == nested
    with pytest.raises(FileNotFoundError):
        _resolve_model(str(tmp_path / "missing"))


def test_state_dataset_download_and_upload(tmp_path: Path, monkeypatch) -> None:
    """断点优先从 Kernel 挂载复制，缺失时退回 kagglehub，并支持上传喵。"""
    import sys

    from scripts import train_projection as projection

    input_root = tmp_path / "input"
    mounted = input_root / "state"
    mounted.mkdir(parents=True)
    (mounted / "rank-0.json").write_text("{}", encoding="utf-8")
    (mounted / "rank-0-step-00000002.npz").write_bytes(b"npz")
    calls: dict[str, object] = {}

    class FakeKagglehub:
        """记录下载/上传参数的替身喵。"""

        @staticmethod
        def dataset_download(handle):
            calls["download"] = handle
            return str(mounted)

        @staticmethod
        def dataset_upload(handle, path, version_notes=""):
            calls["upload"] = (handle, path, version_notes)

    monkeypatch.setitem(sys.modules, "kagglehub", FakeKagglehub)

    state_dir = tmp_path / "state_mounted"
    projection._download_state_dataset(
        "alice/state", state_dir, input_root=input_root
    )
    assert (state_dir / "rank-0.json").is_file()
    assert (state_dir / "rank-0-step-00000002.npz").read_bytes() == b"npz"
    assert "download" not in calls

    calls.clear()
    projection._download_state_dataset(
        "alice/state", state_dir, input_root=input_root
    )
    assert not calls

    fallback_root = tmp_path / "empty_input"
    fallback_root.mkdir()
    fallback_dir = tmp_path / "state_fallback"
    projection._download_state_dataset(
        "alice/state", fallback_dir, input_root=fallback_root
    )
    assert calls["download"] == "alice/state"
    assert (fallback_dir / "rank-0.json").is_file()

    projection._upload_state_dataset("alice/state", state_dir, "step 2")
    assert calls["upload"] == ("alice/state", str(state_dir), "step 2")


def test_choose_batch_budget_uses_memory_fraction():
    """自动 batch 应选不超过显存比例的最大候选喵。"""
    from scripts.train_projection import choose_batch_budget

    candidates = (32768, 40960, 49152, 57344, 65536)
    peaks = {
        32768: 8_000,
        40960: 9_000,
        49152: 12_000,
        57344: None,
        65536: 14_000,
    }
    assert (
        choose_batch_budget(candidates, peaks, 16_000, 0.85, 32768) == 49152
    )
    assert (
        choose_batch_budget(candidates, peaks, 16_000, 0.5, 32768) == 32768
    )


def test_auto_batch_min_reduction_uses_cpu_tensor(monkeypatch) -> None:
    """gloo 只收 CPU 张量，跨 rank 预算归约必须在主机内存完成喵。"""
    from scripts import train_projection as projection

    seen: dict[str, object] = {}

    def fake_all_reduce(tensor, op=None):
        """记录归约张量的设备与初值，并模拟另一 rank 给出更小预算喵。"""
        seen["device"] = tensor.device.type
        seen["value"] = int(tensor.item())
        seen["op"] = op
        tensor.fill_(30000)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    assert projection._min_across_ranks(40960) == 30000
    assert seen == {
        "device": "cpu",
        "value": 40960,
        "op": torch.distributed.ReduceOp.MIN,
    }


def test_projection_args_accept_auto_batch() -> None:
    """命令行必须能开启自动 batch 并设置显存比例喵。"""
    from scripts.train_projection import _parse_args

    args = _parse_args(
        ["--auto-batch", "--auto-batch-fraction", "0.8", "--max-batch-tokens", "4096"]
    )
    assert args.auto_batch is True
    assert args.auto_batch_fraction == 0.8


def test_projection_args_accept_float16_and_default_padded_cap() -> None:
    """双卡脚本必须接受 float16，并把 0 补齐上限展开为预算两倍喵。"""
    from scripts.train_projection import _parse_args

    args = _parse_args(
        ["--dtype", "float16", "--max-batch-tokens", "4096"]
    )
    assert args.dtype == "float16"
    assert args.max_padded_tokens == 8192


def test_reduce_accumulator_matches_local_sum_with_world_size_one() -> None:
    """未启动分布式时归约保持原统计量，供单卡和 CPU 测试共用喵。"""
    from moss_small_encoder.train.projection import reduce_accumulator

    accumulator, _, _ = _linear_accumulator(n=20)
    before = accumulator.xx.detach().clone()
    reduce_accumulator(accumulator)
    assert torch.equal(accumulator.xx, before)


def test_training_loss_log_plots_train_only_svg(tmp_path: Path) -> None:
    """训练日志含普通行和 VAL 行时，图只使用 train step 喵。"""
    from moss_small_encoder.train.plot import parse_training_log, plot_training_loss

    log = tmp_path / "train.log"
    log.write_text(
        "start world_size=2\n"
        "2026 step=1 loss=2.500000 cosine=0.100000\n"
        "VAL step=1 loss=9.0\n"
        "2026 step=2 loss=2.000000 cosine=0.250000\n"
        "2026 finished step=2\n",
        encoding="utf-8",
    )
    points = parse_training_log(log)
    assert [point.step for point in points] == [1, 2]
    assert [point.loss for point in points] == [2.5, 2.0]
    output = tmp_path / "loss.svg"
    plot_training_loss(log, output, title="MOSS Qwen3.5 LoRA")
    svg = output.read_text(encoding="utf-8")
    assert "MOSS Qwen3.5 LoRA" in svg
    assert "train loss" in svg
    assert "VAL" not in svg
    assert svg.count("<circle") == 2


def test_dual_gpu_partition_uses_every_prompt_without_validation_split() -> None:
    """两 rank 的分片必须覆盖全部 prompt，且不生成 val/test 集合喵。"""
    from moss_small_encoder.train.alignment import partition_prompt_indices

    rank0 = partition_prompt_indices(11, 0, 2)
    rank1 = partition_prompt_indices(11, 1, 2)
    assert rank0.tolist() == [0, 2, 4, 6, 8, 10]
    assert rank1.tolist() == [1, 3, 5, 7, 9]
    assert sorted(np.concatenate([rank0, rank1]).tolist()) == list(range(11))


def test_training_batches_preserve_input_order_and_do_not_drop_rows() -> None:
    """按 token 预算分批只移动边界，批内与批间顺序都等于输入顺序喵。"""
    from moss_small_encoder.train.alignment import plan_prompt_batches

    batches = plan_prompt_batches([2, 3, 1, 4], max_tokens=5, max_prompts=2)
    flattened = [index for batch in batches for index in batch]
    assert flattened == [0, 1, 2, 3]
    assert all(sum(1 for _ in batch) <= 2 for batch in batches)


def test_affine_projection_matches_six_tensor_inference_and_injects_sink() -> None:
    """LoRA 联合投影初值必须与 ComfyUI 六张量推理逐元素一致喵。"""
    from moss_small_encoder.train.lora import AffineProjection

    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(6, 4096, generator=generator).half()
    mean_in = torch.randn(6, generator=generator)
    std_in = torch.rand(6, generator=generator) + 0.5
    mean_out = torch.randn(4096, generator=generator)
    std_out = torch.rand(4096, generator=generator) + 0.5
    sink = torch.randn(4096, generator=generator)
    projection = AffineProjection(weight, mean_in, std_in, mean_out, std_out, sink)
    features = torch.randn(2, 4, 6, generator=generator)
    got = projection(features)
    normalized = (features[:, 1:] - mean_in) / std_in
    expected_body = normalized @ weight.float() * std_out + mean_out
    expected = torch.cat([sink.view(1, 1, -1).expand(2, 1, -1), expected_body], dim=1)
    assert got.shape == (2, 4, 4096)
    assert torch.equal(got, expected)
    bf16_features = features.bfloat16()
    got_bf16 = projection(bf16_features)
    bf16_values = bf16_features.float()
    bf16_normalized = (bf16_values[:, 1:] - mean_in) / std_in
    bf16_body = (
        bf16_normalized @ weight.float() * std_out + mean_out
    ).to(torch.bfloat16).float()
    expected_bf16 = torch.cat(
        [sink.view(1, 1, -1).expand(2, 1, -1), bf16_body],
        dim=1,
    )
    assert torch.equal(got_bf16, expected_bf16)
    assert got_bf16.dtype == torch.float32
    assert projection.weight.requires_grad
    assert not projection.sink.requires_grad


def test_tap_capture_returns_embedding_layers_and_final_norm_in_order() -> None:
    """dummy 模型的 tap 0/1/-1 应按声明顺序捕获不同值喵。"""
    from moss_small_encoder.train.lora import capture_taps

    class Layer(torch.nn.Module):
        """把输入加固定偏移的 dummy 层喵。"""

        def __init__(self, offset: float):
            super().__init__()
            self.offset = offset

        def forward(self, hidden):
            """返回加偏移后的 hidden喵。"""
            return hidden + self.offset

    class Dummy(torch.nn.Module):
        """含两层与 final norm 的最小模型喵。"""

        def __init__(self):
            """创建固定偏移层喵。"""
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(1.0), Layer(2.0)])
            self.norm = Layer(10.0)

        def forward(self, hidden):
            """顺序跑两层并做 final norm喵。"""
            for layer in self.layers:
                hidden = layer(hidden)
            return self.norm(hidden)

    model = Dummy()
    with capture_taps(model, (0, 1, 2, -1)) as captured:
        model(torch.zeros(1, 3, 1))
        assert captured[0].tolist() == [[[0.0], [0.0], [0.0]]]
        assert captured[1].tolist() == [[[1.0], [1.0], [1.0]]]
        assert captured[2].tolist() == [[[13.0], [13.0], [13.0]]]
        assert captured[-1].tolist() == [[[13.0], [13.0], [13.0]]]


def test_functional_loss_ignores_sink_and_padding() -> None:
    """正文相同而 sink/padding 不同，预期 loss 都与零完全一致喵。"""
    from moss_small_encoder.train.lora import functional_projection_loss

    class IdentityTextEmbedder(torch.nn.Module):
        """忽略 rope，直接返回输入的特征投影替身喵。"""

        def forward(self, hidden, rope):
            """返回输入喵。"""
            return hidden

    projected = torch.zeros(1, 4, 8)
    target = torch.zeros_like(projected)
    projected[:, 0] = 1e9
    target[:, 0] = -1e9
    mask = torch.tensor([[False, True, True, False]])
    loss, cosine = functional_projection_loss(
        IdentityTextEmbedder(),
        projected,
        target,
        mask,
        rope_factory=lambda length, device: torch.empty(1, length, 1, device=device),
    )
    assert float(loss) == 0.0
    assert float(cosine) == pytest.approx(1.0)


def test_functional_loss_uses_half_mse_weight() -> None:
    """功能损失使用 0.5×MSE，余弦项保持 2× 权重喵。"""
    from moss_small_encoder.train.lora import functional_projection_loss

    class IdentityTextEmbedder(torch.nn.Module):
        """忽略 rope，直接返回输入喵。"""

        def forward(self, hidden, rope):
            return hidden

    projected = torch.tensor([[[9.0, 9.0], [1.0, 0.0]]])
    target = torch.tensor([[[-9.0, -9.0], [2.0, 0.0]]])
    mask = torch.tensor([[False, True]])
    loss, cosine = functional_projection_loss(
        IdentityTextEmbedder(),
        projected,
        target,
        mask,
        rope_factory=lambda length, device: torch.empty(1, length, 1, device=device),
    )
    mse = torch.nn.functional.mse_loss(
        projected[:, 1:],
        target[:, 1:],
    )
    expected = 0.5 * mse + 2.0 * (1.0 - cosine)
    assert float(loss) == pytest.approx(float(expected))


def test_pad_flat_teacher_rows_preserves_prompt_order() -> None:
    """展平教师特征按 lengths 填回 `[B,T,D]`，padding 区必须为零喵。"""
    from moss_small_encoder.train.lora import pad_flat_rows

    flat = torch.tensor(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
        ]
    )
    padded = pad_flat_rows(flat, [2, 1, 1])
    assert padded.shape == (3, 2, 2)
    assert torch.equal(padded[0], flat[:2])
    assert torch.equal(padded[1, 0], flat[2])
    assert torch.equal(padded[2, 0], flat[3])
    assert torch.count_nonzero(padded[1:, 1:]) == 0


def test_prompt_pairs_use_every_prompt_and_duplicate_only_odd_tail() -> None:
    """每个 rank 一条 prompt；奇数尾项用重复样本保持 DDP 同步喵。"""
    from moss_small_encoder.train.alignment import pair_prompt_indices

    assert pair_prompt_indices(5) == [[0, 1], [2, 3], [4, 4]]


def test_moss_text_embedder_loader_reads_only_prefixed_weights(tmp_path: Path) -> None:
    """最小 MOSS 源码与 safetensors 必须能只加载 text_embedder 喵。"""
    from safetensors.torch import save_file
    from moss_small_encoder.train.lora import load_moss_text_embedder

    root = tmp_path / "moss"
    (root / "transformer").mkdir(parents=True)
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
    (root / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "text_dim": 4,
                "dim": 2,
                "ffn_dim": 4,
                "num_heads": 1,
                "rope_base": 10.0,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "text_embedder.proj.weight": torch.eye(2, 4),
            "text_embedder.proj.bias": torch.zeros(2),
            "decoder.unused": torch.zeros(1),
        },
        str(root / "transformer" / "model.safetensors"),
    )
    embedder, rope = load_moss_text_embedder(root, torch.device("cpu"), torch.float32)
    output = embedder(torch.ones(1, 3, 4), rope(3, torch.device("cpu")))
    assert output.shape == (1, 3, 2)
    assert not embedder.proj.weight.requires_grad


def test_merged_comfy_export_adds_vlm_prefix_and_keeps_hf_dir(tmp_path: Path) -> None:
    """合并导出必须同时写 HF 目录与 ComfyUI `model.language_model.*` 单文件喵。"""
    from safetensors import safe_open
    from moss_small_encoder.train.lora import export_merged_weights

    class Merged:
        """模拟 merge_and_unload 返回的普通文本主干喵。"""

        def save_pretrained(self, directory: Path, safe_serialization: bool):
            """写入最小 HF 目录标记喵。"""
            assert safe_serialization
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / "model.safetensors").write_bytes(b"hf")

        def state_dict(self):
            """返回一个文本层权重喵。"""
            return {"layers.0.weight": torch.ones(2, 2)}

    class Peft:
        """模拟只提供合并入口的 PEFT 模型喵。"""

        def merge_and_unload(self):
            """返回合并后的模型喵。"""
            return Merged()

    source = tmp_path / "student"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    merged_dir = tmp_path / "merged_hf"
    comfy = tmp_path / "merged_comfy.safetensors"
    export_merged_weights(Peft(), source, merged_dir, comfy)
    assert (merged_dir / "model.safetensors").is_file()
    with safe_open(str(comfy), framework="pt", device="cpu") as handle:
        assert handle.keys() == ["model.language_model.layers.0.weight"]
