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
    OVERLAY_FILES,
    build_kernel_metadata,
    collect_source_overlay,
    collect_training_sources,
    current_username,
    discover_owned,
    parse_sweep_grid,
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


def test_collect_training_sources_accepts_explicit_missing_parts():
    """列表漏掉的分片可由 --extra-dataset 显式补齐喵。"""
    items = [
        item
        for item in _teacher_items("alice")
        if not item.ref.endswith(("p0005", "p0006"))
    ]
    corpus, parts, done = collect_training_sources(
        AllApi(items),
        "alice",
        [
            "alice/moss-teacher-gpu-v1-p0005",
            "alice/moss-teacher-gpu-v1-p0006",
            "alice/other",
        ],
    )
    assert corpus == "alice/moss-corpus"
    assert len(parts) == 13
    assert "alice/moss-teacher-gpu-v1-p0005" in parts
    assert "alice/moss-teacher-gpu-v1-p0006" in parts


def test_metadata_mounts_every_source_and_enables_gpu():
    sources = ["alice/moss-corpus", "alice/moss-teacher-gpu-v1-p0001", "alice/moss-teacher-gpu-v1-done"]
    metadata = build_kernel_metadata("alice", sources=sources)
    assert metadata["dataset_sources"] == sources
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True
    assert metadata["id"] == "alice/moss-train-projection"


def test_metadata_supports_model_sources_and_cpu_mode():
    metadata = build_kernel_metadata(
        "alice",
        sources=["alice/moss-corpus"],
        model_sources=["google/gemma-3/Transformers/gemma-3-270m/2"],
        enable_gpu=False,
    )
    assert metadata["model_sources"] == [
        "google/gemma-3/Transformers/gemma-3-270m/2"
    ]
    assert metadata["enable_gpu"] is False
    assert "machine_shape" not in metadata


def test_runner_passes_dtype_and_resolves_mounted_model():
    runner = render_runner(
        student="/kaggle/input/gemma-3/Transformers/gemma-3-270m/2",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=8,
        runtime_packages=["transformers==5.21.0"],
        dtype="bfloat16",
        max_padded_tokens=8192,
    )
    assert "_resolve_student" in runner
    assert '"dtype": "bfloat16"' in runner
    assert '"max_padded_tokens": 8192' in runner
    assert "torch.cuda.is_available()" in runner
    assert "transformers=" in runner


def test_collect_source_overlay_reads_working_tree_files():
    """覆盖清单必须包含当前工作区的投影实现喵。"""
    root = Path(__file__).resolve().parents[2]
    overlay = collect_source_overlay(root)
    assert set(overlay) == set(OVERLAY_FILES)
    assert "def plan_prompt_batches" in overlay[
        "src/moss_small_encoder/train/alignment.py"
    ]
    assert "add_tensor" in overlay["src/moss_small_encoder/train/ridge.py"]


def test_runner_embeds_source_overlay():
    """生成的脚本必须带源码覆盖，而不是只 clone 远程旧代码喵。"""
    runner = render_runner(
        student="Qwen/Qwen3.5-0.8B",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0"],
        source_overlay={"src/example.py": "print('overlay')\n"},
    )
    assert "SOURCE_OVERLAY = " in runner
    assert "src/example.py" in runner
    assert "overlay" in runner


def test_runner_embeds_state_dataset_args():
    """跨会话断点参数必须写进 Kernel 脚本喵。"""
    runner = render_runner(
        student="Qwen/Qwen3.5-0.8B",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0", "kagglehub"],
        state_dataset="alice/moss-projection-state",
        state_upload_every=2,
    )
    assert '"state_dataset": "alice/moss-projection-state"' in runner
    assert '"state_upload_every": 2' in runner
    assert "--state-dataset" in runner


def test_runner_embeds_auto_batch_args():
    """自动 batch 开关与显存比例必须写进 Kernel 脚本喵。"""
    runner = render_runner(
        student="Qwen/Qwen3.5-0.8B",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=32768,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=128,
        runtime_packages=["transformers==5.21.0"],
        auto_batch=True,
        auto_batch_fraction=0.8,
    )
    assert '"auto_batch": true' in runner
    assert '"auto_batch_fraction": 0.8' in runner
    assert "--auto-batch" in runner


def test_runner_embeds_block_sample_args():
    """等距块采样参数必须写进 Kernel 脚本并透传给投影入口喵。"""
    runner = render_runner(
        student="Qwen/Qwen3.5-0.8B",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=1200,
        runtime_packages=["transformers==5.21.0"],
        limit_block=8,
        limit_stride=0,
    )
    assert '"limit_block": 8' in runner
    assert '"limit_stride": 0' in runner
    assert "--limit-block" in runner
    assert "--limit-stride" in runner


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


def test_overlay_covers_encoder_and_quant_modules():
    """覆盖表必须包含 encode/ 整包，否则 kernel 里跑的仍是远端旧版喵。"""
    names = {item.replace("\\", "/") for item in OVERLAY_FILES}
    assert "src/moss_small_encoder/encode/quant.py" in names
    assert "src/moss_small_encoder/encode/encoder.py" in names
    assert "src/moss_small_encoder/train/runtime_bundle.py" in names


def test_overlay_files_all_exist():
    root = Path(__file__).resolve().parents[2]
    missing = [item for item in OVERLAY_FILES if not (root / item).is_file()]
    assert missing == []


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


def test_parse_sweep_grid_expands_each_level():
    plan = parse_sweep_grid("16384:64:32768, 32768:128:65536")
    assert plan == [
        {"batch_tokens": 16384, "max_prompts": 64, "max_padded": 32768},
        {"batch_tokens": 32768, "max_prompts": 128, "max_padded": 65536},
    ]


@pytest.mark.parametrize("value", ["16384:64", "0:64:32768", "16384:0:32768", "abc:1:2", ""])
def test_parse_sweep_grid_rejects_bad_level(value: str):
    with pytest.raises(ValueError):
        parse_sweep_grid(value)


def test_runner_embeds_projection_sweep_levels():
    runner = render_runner(
        student="/kaggle/input/models/alice/qwen3-5-0-8b/transformers/default/1",
        output="/kaggle/working/sweep/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=16384,
        max_batch_prompts=64,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0"],
        entry="projection-sweep",
        projection_sweep=parse_sweep_grid("16384:64:32768,65536:256:131072"),
        sweep_limit=4000,
        sweep_limit_from="tail",
    )
    assert "ENTRY = 'projection-sweep'" in runner
    assert '"batch_tokens": 16384' in runner
    assert '"max_padded": 131072' in runner
    assert "SWEEP_LIMIT = 4000" in runner
    assert "SWEEP_LIMIT_FROM = 'tail'" in runner
    assert "def _projection_sweep()" in runner
    assert "return _projection_sweep()" in runner
    compile(runner, "kaggle_train.py", "exec")


def test_runner_embeds_runtime_dataset_bootstrap():
    runner = render_runner(
        student="/kaggle/input/models/alice/qwen3-5-0-8b/transformers/default/1",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=32768,
        max_batch_prompts=128,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0"],
        runtime_dataset="alice/moss-teacher-gpu-runtime-bf16",
    )
    assert "RUNTIME_DATASET = 'alice/moss-teacher-gpu-runtime-bf16'" in runner
    assert 'READY_ENV_KEY = "MOSS_RUNTIME_READY"' in runner
    assert "def _bootstrap_runtime()" in runner
    assert "def _prepare_repo()" in runner
    assert "prepare_runtime(destination=" in runner
    compile(runner, "kaggle_train.py", "exec")


def test_runner_without_runtime_dataset_keeps_pip_path():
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
    assert "RUNTIME_DATASET = ''" in runner
    assert '"pip", "install"' in runner


def test_runner_pipeline_resolves_student_before_use():
    """pipeline 分支已移除，模板里不应再出现 train_pipeline 喵。"""
    runner = render_runner(
        student="/kaggle/input/models/alice/qwen3-5-0-8b/transformers/default/1",
        output="/kaggle/working/projection.safetensors",
        ridge_lambda=10000.0,
        max_batch_tokens=32768,
        max_batch_prompts=128,
        checkpoint_every=100,
        limit_prompts=None,
        runtime_packages=["transformers==5.21.0"],
    )
    assert "train_pipeline" not in runner
    assert "PIPELINE_ARGS" not in runner
    compile(runner, "kaggle_train.py", "exec")
