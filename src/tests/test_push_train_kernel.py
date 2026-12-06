"""一键训练 Kernel 推送脚本的纯逻辑契约喵。

覆盖:
- 用户名只从 kaggle 登录态读取；
- 数据集发现按 owner + 前缀过滤并分页去重；
- 教师分片必须连续；
- 元数据把语料/分片/done 全部挂上；
- 生成脚本不出现账号，且暂存目录只留两个文件喵。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from push_train_kernel import (
    build_kernel_metadata,
    collect_training_sources,
    current_username,
    discover_owned,
    render_runner,
    stage_kernel,
)


class Item:
    """假数据集列表项喵。"""

    def __init__(self, ref: str, total_bytes: int = 1, version: int = 1) -> None:
        self.ref = ref
        self.total_bytes = total_bytes
        self.current_version_number = version


class Response:
    """假分页响应喵。"""

    def __init__(self, datasets, next_page_token=None) -> None:
        self.datasets = datasets
        self.next_page_token = next_page_token


class Api:
    """假 kaggle 客户端，按页返回预设数据集喵。"""

    def __init__(self, pages, username: str | None = "alice") -> None:
        self.pages = list(pages)
        self.username = username
        self.pushed: list[tuple[str, dict]] = []

    def dataset_list_with_response(self, **kwargs):
        return self.pages.pop(0)

    def get_config_value(self, key: str):
        assert key == "username"
        return self.username

    def kernels_push(self, folder: str, **kwargs):
        self.pushed.append((folder, kwargs))
        return {"ref": "alice/moss-train-projection"}


class AllApi(Api):
    """每次都返回同一份完整列表，适合非分页用例喵。"""

    def __init__(self, items, username: str | None = "alice") -> None:
        super().__init__([], username=username)
        self.items = list(items)

    def dataset_list_with_response(self, **kwargs):
        return Response(self.items)


def _teacher_items(account: str, count: int = 13):
    """语料、连续教师分片与 done 的完整列表喵。"""
    items = [Item(f"{account}/moss-corpus", 226011997, 1)]
    items += [
        Item(f"{account}/moss-teacher-gpu-v1-p{index:04d}", 14_000_000_000, 1)
        for index in range(1, count + 1)
    ]
    items.append(Item(f"{account}/moss-teacher-gpu-v1-done", 19256, 1))
    return items


def _teacher_pages(account: str, count: int = 13, pages: int = 2):
    """把语料、教师分片、done 混进多页，模拟真实分页喵。"""
    items = _teacher_items(account, count)
    size = max(1, len(items) // pages)
    return [
        Response(items[start : start + size], None if start + size >= len(items) else "next")
        for start in range(0, len(items), size)
    ]


def test_current_username_reads_login_state():
    assert current_username(Api([])) == "alice"


def test_current_username_rejects_missing_login():
    with pytest.raises(RuntimeError):
        current_username(Api([], username=None))


def test_discover_owned_filters_owner_and_prefix_across_pages():
    api = Api(
        [
            Response([Item("alice/moss-teacher-gpu-v1-p0002")], "n"),
            Response(
                [
                    Item("alice/moss-teacher-gpu-v1-p0001"),
                    Item("bob/moss-teacher-gpu-v1-p0003"),
                    Item("alice/other"),
                    Item("alice/moss-teacher-gpu-v1-p0002"),
                ]
            ),
        ]
    )
    refs = discover_owned(api, "alice", "moss-teacher-gpu-v1-p")
    assert refs == [
        "alice/moss-teacher-gpu-v1-p0001",
        "alice/moss-teacher-gpu-v1-p0002",
    ]


def test_collect_training_sources_returns_contiguous_parts():
    corpus, parts, done = collect_training_sources(AllApi(_teacher_items("alice")), "alice")
    assert corpus == "alice/moss-corpus"
    assert done == "alice/moss-teacher-gpu-v1-done"
    assert parts == [
        f"alice/moss-teacher-gpu-v1-p{index:04d}" for index in range(1, 14)
    ]


def test_collect_training_sources_rejects_gap():
    pages = [
        Item("alice/moss-corpus"),
        Item("alice/moss-teacher-gpu-v1-p0001"),
        Item("alice/moss-teacher-gpu-v1-p0003"),
        Item("alice/moss-teacher-gpu-v1-done"),
    ]
    with pytest.raises(RuntimeError):
        collect_training_sources(AllApi(pages), "alice")


def test_metadata_mounts_every_source_and_enables_gpu():
    sources = ["alice/moss-corpus", "alice/moss-teacher-gpu-v1-p0001", "alice/moss-teacher-gpu-v1-done"]
    metadata = build_kernel_metadata("alice", sources=sources)
    assert metadata["dataset_sources"] == sources
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True
    assert metadata["id"] == "alice/moss-train-projection"


def test_runner_has_no_account_and_keeps_args():
    runner = render_runner(
        student="Qwen/Qwen3.5-0.8B",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0"],
    )
    assert "alice" not in runner
    assert "/alice" not in runner and "alice/" not in runner
    assert "Qwen/Qwen3.5-0.8B" in runner
    assert "train_projection.main" in runner


def test_stage_kernel_rebuilds_directory_with_two_files(tmp_path: Path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "stale.txt").write_text("old", encoding="utf-8")
    metadata = build_kernel_metadata("alice", sources=["alice/moss-corpus"])
    target = stage_kernel(stage, metadata, "print('hi')\n")
    names = sorted(path.name for path in target.iterdir())
    assert names == ["kaggle_train.py", "kernel-metadata.json"]
    written = json.loads((target / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert written["dataset_sources"] == ["alice/moss-corpus"]
