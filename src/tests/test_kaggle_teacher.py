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
    """输入模拟 TPU 输出，校验 raw 行序、FP16 字节和 FP64 sink 累加。"""
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE, Features, Row, RunSpec, plan_shards, validate_shard, write_shard,
    )

    rows = [Row("id0", "xx", 2), Row("id1", "yyy", 3)]
    shard, = plan_shards(rows, 5)
    spec = RunSpec("owner/corpus", 1)

    def tokenize(texts: list[str]) -> list[list[int]]:
        """用字符数构造与输入行对齐的 token IDs。"""
        return [[len(text)] * len(text) for text in texts]

    def encode(ids: list[list[int]]) -> list[Features]:
        """返回每行 `[tokens, 4096]` FP16 向量及舍入前的 `[4096]` sink。"""
        return [
            Features(
                np.full((len(seq), HIDDEN_SIZE), seq[0], dtype=np.float16),
                np.full(HIDDEN_SIZE, seq[0] + 0.0001, dtype=np.float32),
            )
            for seq in ids
        ]

    target = tmp_path / "part"
    write_shard(target, rows, shard, spec, "corpus-sha", tokenize, encode, 3, 8)
    feat = np.fromfile(target / "teacher.raw", dtype="<f2").reshape(-1, HIDDEN_SIZE)
    assert feat[:, 0].tolist() == [2.0, 2.0, 3.0, 3.0, 3.0]
    meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
    assert meta["prompt_ids"] == ["id0", "id1"]
    assert meta["lengths"] == [2, 3]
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
        lambda _ids: [Features(np.zeros((3, HIDDEN_SIZE), np.float16), np.ones(HIDDEN_SIZE))],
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
    from scripts.kaggle_teacher import (
        HIDDEN_SIZE, Features, Job, RunSpec, run_feature_job,
    )

    inputs = tmp_path / "input"
    corpus = inputs / "corpus"
    corpus.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    write_corpus(corpus / "prompts.jsonl", [("a", "aa", 2), ("b", "bb", 2), ("c", "cc", 2)])
    shard_bytes = 512 * 1024**2 + 5 * HIDDEN_SIZE * 2
    spec = RunSpec("someone/corpus", 4, shard_bytes=shard_bytes)
    calls: list[int] = []
    published: list[str] = []

    class FakeEncoding:
        """提供随机分词对象需要的最小 `ids` 字段喵。"""

        def __init__(self, _text: str) -> None:
            self.ids = [1, 2]

    class FakeTokenizer:
        """固定返回两 token，避免测试加载真实分词器喵。"""

        @classmethod
        def from_file(cls, _path: str):
            """模拟 tokenizers 的加载入口喵。"""
            return cls()

        def encode_batch(self, texts: list[str], add_special_tokens: bool):
            """返回未使用特殊 token 的逐字符编码喵。"""
            assert add_special_tokens is False
            return [FakeEncoding(text) for text in texts]

    monkeypatch.setattr("scripts.kaggle_teacher._ensure_tokenizer", lambda _work: tmp_path)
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
                    ).astype(np.float16),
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
        np.ones((3, HIDDEN_SIZE), dtype=np.float16),
        np.ones(HIDDEN_SIZE, dtype=np.float32),
    )
    validate_preflight_features([good], 3)
    sent = []

    def encode(ids: list[list[int]]):
        sent.append(ids)
        return [
            Features(
                np.ones((len(seq), HIDDEN_SIZE), dtype=np.float16),
                np.ones(HIDDEN_SIZE, dtype=np.float32),
            )
            for seq in ids
        ]

    run_model_preflight(encode, list(range(32)))
    assert sent == [[list(range(16))]]

    bad = Features(
        np.full((3, HIDDEN_SIZE), np.nan, dtype=np.float16),
        np.ones(HIDDEN_SIZE, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="NaN"):
        validate_preflight_features([bad], 3)
    with pytest.raises(RuntimeError, match="hidden"):
        validate_preflight_features([good], 4)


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
        lambda _ids: [Features(np.ones((2, HIDDEN_SIZE), np.float16), np.ones(HIDDEN_SIZE))],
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
