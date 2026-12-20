"""HF 数据集上传器与 Kaggle 推送器的契约测试喵。

覆盖:
- 46 个文件、176,741,432,405 字节的清单与 `--only` 选择器；
- 只挂本批源数据集与 token 数据集；
- runner 自包含且不内嵌 token；
- 挂载发现、token 优先级、远端大小跳过/失败重试/大小校验。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from hf_dataset_upload import (  # noqa: E402
    UploadItem,
    build_plan,
    find_source_dir,
    main,
    required_slugs,
    resolve_token,
    run_upload,
    select_items,
)
from push_hf_dataset_kernel import (  # noqa: E402
    build_metadata,
    dataset_sources,
    render_runner,
    stage_kernel,
    upload_args,
)


def test_plan_has_all_data_files_and_exact_size() -> None:
    """清单必须覆盖 46 个数据文件且总字节和 Kaggle 元数据完全一致喵。"""
    items = build_plan()
    assert len(items) == 46
    assert sum(item.expected_bytes for item in items) == 176_741_432_405
    targets = [item.target_path for item in items]
    assert len(set(targets)) == 46
    assert "corpus/prompts.jsonl" in targets
    assert "teacher/done.json" in targets
    assert "teacher/parts/p0001/teacher.raw" in targets
    assert "teacher/parts/p0013/teacher.raw" in targets
    assert "raw/wikidata/entities.jsonl" in targets


@pytest.mark.parametrize(
    ("only", "count"),
    [
        (["all"], 46),
        (["corpus"], 2),
        (["raw"], 3),
        (["meta"], 28),
        (["shards"], 13),
        (["teacher"], 41),
        (["p0001"], 3),
        (["p0001,p0013"], 6),
        (["corpus", "p0002"], 5),
    ],
)
def test_select_items_counts(only: list[str], count: int) -> None:
    """每个 `--only` 选择器必须只选中预期数量喵。"""
    assert len(select_items(only)) == count


def test_select_items_rejects_unknown_selector() -> None:
    """拼错选择器时必须抛 ValueError，不能静默跳过喵。"""
    with pytest.raises(ValueError, match="未知"):
        select_items(["corpus", "p9999"])


def test_required_slugs_are_deduped_and_ordered() -> None:
    """本次上传只需要选中的源数据集，不含 token 集喵。"""
    assert required_slugs(["corpus"]) == ["moss-corpus"]
    assert required_slugs(["p0002,p0001"]) == [
        "moss-teacher-gpu-v1-p0001",
        "moss-teacher-gpu-v1-p0002",
    ]
    all_slugs = required_slugs(["all"])
    assert len(all_slugs) == 18
    assert len(set(all_slugs)) == 18


def test_dataset_sources_only_selected_batch_and_token_last() -> None:
    """`--only corpus` 只挂语料加 token；全量时为 18 源加 token 共 19 项喵。"""
    assert dataset_sources("alice", only=["corpus"]) == [
        "alice/moss-corpus",
        "alice/moss-hf-upload-token",
    ]
    sources = dataset_sources("alice", only=["all"])
    assert len(sources) == 19
    assert sources[-1] == "alice/moss-hf-upload-token"
    assert len(set(sources)) == len(sources)


def test_metadata_is_private_cpu_with_internet() -> None:
    """上传 Kernel 必须私有、CPU、开联网且不挂模型喵。"""
    meta = build_metadata("alice", only=["corpus"], kernel_slug="hf-upload")
    assert meta["id"] == "alice/hf-upload"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["model_sources"] == []
    assert meta["dataset_sources"] == [
        "alice/moss-corpus",
        "alice/moss-hf-upload-token",
    ]


def test_render_runner_embeds_source_and_args_only() -> None:
    """runner 必须自包含上传器源码且不出现任何 token 值喵。"""
    source = "def main(argv):\n    return 0\n"
    args = upload_args(repo_id="alice/ds", owner="alice", only=["corpus"], retries=2)
    runner = render_runner(uploader_source=source, args=args)
    assert "UPLOADER_SOURCE" in runner
    assert "hf_dataset_upload.main(UPLOAD_ARGS)" in runner
    assert "--repo-id" in runner
    assert "--only" in runner
    assert "hf_" + "token" not in runner


def test_stage_kernel_resets_directory(tmp_path: Path) -> None:
    """暂存目录旧文件必须被清掉，只留两个生成文件喵。"""
    target = tmp_path / "stage"
    target.mkdir()
    (target / "stale.txt").write_text("x", encoding="utf-8")
    meta = build_metadata("alice", only=["corpus"])
    out = stage_kernel(target, meta, "print('hi')\n")
    assert sorted(path.name for path in out.iterdir()) == [
        "kernel-metadata.json",
        "runner.py",
    ]


def test_find_source_dir_supports_datasets_and_flat_mount(tmp_path: Path) -> None:
    """新版 datasets/<owner>/<slug> 与旧平挂载都必须能定位喵。"""
    nested = tmp_path / "datasets" / "alice" / "moss-corpus"
    nested.mkdir(parents=True)
    assert find_source_dir(tmp_path, "alice", "moss-corpus") == nested
    flat = tmp_path / "moss-teacher-gpu-v1-p0001"
    flat.mkdir()
    assert find_source_dir(tmp_path, "alice", "moss-teacher-gpu-v1-p0001") == flat
    assert find_source_dir(tmp_path, "alice", "missing-slug") is None


def test_resolve_token_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """显式文件 > HF_TOKEN > 挂载 token 文件，绝不混淆优先级喵。"""
    mounted = tmp_path / "datasets" / "alice" / "moss-hf-upload-token"
    mounted.mkdir(parents=True)
    (mounted / "hf_token.txt").write_text("from-mount\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert resolve_token("", tmp_path, "alice") == "from-mount"

    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert resolve_token("", tmp_path, "alice") == "from-env"

    explicit = tmp_path / "my_token.txt"
    explicit.write_text("from-file", encoding="utf-8")
    assert resolve_token(str(explicit), tmp_path, "alice") == "from-file"


def test_resolve_token_missing_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """找不到 token 时必须显式报错喵。"""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(FileNotFoundError, match="找不到 HF token"):
        resolve_token("", tmp_path, "alice")


class _FakeApi:
    """最小 HfApi 替身：记录上传调用并可控制前几次失败喵。"""

    def __init__(
        self,
        remote: dict[str, int] | None = None,
        fail_times: int = 0,
    ) -> None:
        self.remote = dict(remote or {})
        self.fail_times = fail_times
        self.uploads: list[dict] = []

    def get_paths_info(self, repo_id, paths, *, repo_type=None, token=None):
        assert repo_type == "dataset"
        return [
            SimpleNamespace(path=path, size=self.remote[path])
            for path in paths
            if path in self.remote
        ]

    def upload_file(self, **kwargs):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("401 Client Error: Unauthorized")
        self.uploads.append(kwargs)
        size = Path(kwargs["path_or_fileobj"]).stat().st_size
        self.remote[kwargs["path_in_repo"]] = size
        return SimpleNamespace(commit_url="https://example.test/commit")


def _one_item(size: int = 4) -> UploadItem:
    """构造一条小文件上传项，避免测试生成 GB 级文件喵。"""
    return UploadItem(
        slug="src-ds",
        source_name="a.bin",
        target_path="corpus/a.bin",
        expected_bytes=size,
        groups=("corpus",),
    )


def _write_source(tmp_path: Path, data: bytes = b"1234") -> None:
    """在临时挂载目录写一个源文件喵。"""
    folder = tmp_path / "datasets" / "alice" / "src-ds"
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(data)


def test_run_upload_uploads_missing_file(tmp_path: Path, capsys) -> None:
    """远端不存在时应上传并打印指标，绝不能打印 token喵。"""
    _write_source(tmp_path)
    api = _FakeApi()
    summary = run_upload(
        api,
        [_one_item()],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="hf_secret_token",
    )
    assert summary == {
        "uploaded": 1,
        "skipped": 0,
        "failed": 0,
        "bytes_uploaded": 4,
    }
    assert api.uploads[0]["path_in_repo"] == "corpus/a.bin"
    assert api.uploads[0]["repo_type"] == "dataset"
    output = capsys.readouterr().out
    assert "hf_secret_token" not in output
    assert "OK corpus/a.bin" in output


def test_run_upload_skips_same_size(tmp_path: Path) -> None:
    """远端同名同字节文件必须跳过，不重复上传喵。"""
    _write_source(tmp_path)
    api = _FakeApi(remote={"corpus/a.bin": 4})
    summary = run_upload(
        api,
        [_one_item()],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="secret",
    )
    assert summary["skipped"] == 1
    assert summary["uploaded"] == 0
    assert api.uploads == []


def test_run_upload_retries_then_succeeds(tmp_path: Path) -> None:
    """单文件首次失败后按退避重试并最终成功喵。"""
    _write_source(tmp_path)
    api = _FakeApi(fail_times=1)
    waits: list[float] = []
    summary = run_upload(
        api,
        [_one_item()],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="secret",
        retries=2,
        retry_wait=3.0,
        sleep=waits.append,
    )
    assert summary["uploaded"] == 1
    assert summary["failed"] == 0
    assert waits == [3.0]


def test_run_upload_marks_failure_after_retries(tmp_path: Path) -> None:
    """重试耗尽必须计入 failed 并返回非零语义喵。"""
    _write_source(tmp_path)
    api = _FakeApi(fail_times=5)
    summary = run_upload(
        api,
        [_one_item()],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="secret",
        retries=2,
        retry_wait=0.0,
        sleep=lambda _: None,
    )
    assert summary == {
        "uploaded": 0,
        "skipped": 0,
        "failed": 1,
        "bytes_uploaded": 0,
    }


def test_run_upload_rejects_size_mismatch(tmp_path: Path) -> None:
    """挂载文件字节数不符时必须拒绝上传，防止截断数据进 HF喵。"""
    _write_source(tmp_path, data=b"123")
    api = _FakeApi()
    summary = run_upload(
        api,
        [_one_item(4)],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="secret",
    )
    assert summary["failed"] == 1
    assert summary["uploaded"] == 0
    assert api.uploads == []


def test_run_upload_missing_dataset_is_failure(tmp_path: Path) -> None:
    """未挂载选中的源数据集时不得静默成功喵。"""
    api = _FakeApi()
    summary = run_upload(
        api,
        [_one_item()],
        input_root=tmp_path,
        owner="alice",
        repo_id="alice/ds",
        token="secret",
    )
    assert summary["failed"] == 1


def test_main_plan_only_prints_total(capsys) -> None:
    """`--plan-only` 不联网即可打印批次清单与总字节数喵。"""
    assert main(["--only", "corpus", "--plan-only"]) == 0
    output = capsys.readouterr().out
    assert "PLAN_TOTAL files=2 bytes=226012499" in output
