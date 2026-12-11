"""投影 → LoRA 串联脚本的纯逻辑契约喵。

覆盖:
- 投影规格只翻译键值，未显式给的抽头/截断/断点不追加；
- LoRA 规格的 `--projection` 恒等于第一段输出；
- 空规格与非法 JSON 直接报错；
- 投影失败或没落盘时不进入 LoRA 段喵。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_pipeline import (
    _load_spec,
    build_lora_argv,
    build_projection_argv,
    main,
)


def _projection_spec(tmp_path: Path, **overrides) -> dict:
    """构造一份最小可用的投影规格喵。"""
    spec = {
        "student": "Qwen/Qwen3.5-0.8B",
        "output": str(tmp_path / "projection.safetensors"),
        "ridge_lambda": 10000.0,
    }
    spec.update(overrides)
    return spec


def _lora_spec(tmp_path: Path, **overrides) -> dict:
    """构造一份最小可用的 LoRA 规格喵。"""
    spec = {
        "student": "Qwen/Qwen3.5-0.8B",
        "moss_model": str(tmp_path / "moss"),
        "output_dir": str(tmp_path / "lora"),
        "state_dir": str(tmp_path / "lora_state"),
    }
    spec.update(overrides)
    return spec


def test_projection_argv_defaults_have_no_optional_flags(tmp_path: Path):
    argv = build_projection_argv(_projection_spec(tmp_path))
    assert argv[argv.index("--student") + 1] == "Qwen/Qwen3.5-0.8B"
    assert argv[argv.index("--ridge-lambda") + 1] == "10000.0"
    assert "--taps" not in argv
    assert "--limit-prompts" not in argv
    assert "--state-dataset" not in argv


def test_projection_argv_appends_limit_and_state(tmp_path: Path):
    spec = _projection_spec(
        tmp_path,
        taps="0,-2,-4",
        limit_prompts=4000,
        limit_from="tail",
        state_dataset="alice/proj-state",
        state_upload_every=3,
    )
    argv = build_projection_argv(spec)
    assert argv[argv.index("--taps") + 1] == "0,-2,-4"
    assert argv[argv.index("--limit-prompts") + 1] == "4000"
    assert argv[argv.index("--limit-from") + 1] == "tail"
    assert argv[argv.index("--state-dataset") + 1] == "alice/proj-state"
    assert argv[argv.index("--state-upload-every") + 1] == "3"


@pytest.mark.parametrize("missing", ["student", "output"])
def test_projection_argv_requires_core_keys(tmp_path: Path, missing: str):
    spec = _projection_spec(tmp_path)
    spec.pop(missing)
    with pytest.raises(ValueError):
        build_projection_argv(spec)


def test_lora_argv_forces_projection_output(tmp_path: Path):
    output = str(tmp_path / "projection.safetensors")
    spec = _lora_spec(tmp_path, projection="/kaggle/working/stale.safetensors")
    argv = build_lora_argv(spec, output)
    assert argv[argv.index("--projection") + 1] == output


def test_lora_argv_appends_steps_resume_and_state(tmp_path: Path):
    output = str(tmp_path / "projection.safetensors")
    argv = build_lora_argv(
        _lora_spec(
            tmp_path,
            max_steps=1200,
            resume="/kaggle/working/lora_state/checkpoint-800.pt",
            state_dataset="alice/lora-state",
            limit_prompts=20000,
        ),
        output,
    )
    assert argv[argv.index("--max-steps") + 1] == "1200"
    assert argv[argv.index("--resume") + 1].endswith("checkpoint-800.pt")
    assert argv[argv.index("--state-dataset") + 1] == "alice/lora-state"
    assert argv[argv.index("--limit-prompts") + 1] == "20000"


def test_lora_argv_requires_core_keys(tmp_path: Path):
    spec = _lora_spec(tmp_path)
    spec.pop("moss_model")
    with pytest.raises(ValueError):
        build_lora_argv(spec, str(tmp_path / "projection.safetensors"))


@pytest.mark.parametrize("text", ["", "[]", "not-json"])
def test_load_spec_rejects_bad_payload(text: str):
    with pytest.raises(ValueError):
        _load_spec(text, "投影")


def _install_fake_stages(monkeypatch, projection_main, lora_main) -> None:
    """把两段脚本替换成纯 Python 假实现喵。"""
    monkeypatch.setitem(
        sys.modules, "train_projection", types.SimpleNamespace(main=projection_main)
    )
    monkeypatch.setitem(
        sys.modules, "train_lora", types.SimpleNamespace(main=lora_main)
    )


def test_main_stops_when_projection_fails(tmp_path: Path, monkeypatch):
    calls: list[str] = []

    def fake_projection(argv):
        calls.append("projection")
        return 7

    def fake_lora(argv):
        calls.append("lora")
        return 0

    _install_fake_stages(monkeypatch, fake_projection, fake_lora)
    with pytest.raises(RuntimeError):
        main(
            [
                "--projection-json", json.dumps(_projection_spec(tmp_path)),
                "--lora-json", json.dumps(_lora_spec(tmp_path)),
            ]
        )
    assert calls == ["projection"]


def test_main_rejects_missing_projection_file(tmp_path: Path, monkeypatch):
    calls: list[str] = []

    def fake_projection(argv):
        calls.append("projection")
        return 0

    def fake_lora(argv):
        calls.append("lora")
        return 0

    _install_fake_stages(monkeypatch, fake_projection, fake_lora)
    with pytest.raises(FileNotFoundError):
        main(
            [
                "--projection-json", json.dumps(_projection_spec(tmp_path)),
                "--lora-json", json.dumps(_lora_spec(tmp_path)),
            ]
        )
    assert calls == ["projection"]


def test_main_runs_lora_after_projection_writes_file(tmp_path: Path, monkeypatch):
    calls: list[str] = []
    target = tmp_path / "projection.safetensors"

    def fake_projection(argv):
        calls.append("projection")
        target.write_bytes(b"stub")
        return 0

    def fake_lora(argv):
        calls.append("lora")
        assert argv[argv.index("--projection") + 1] == str(target)
        return 0

    _install_fake_stages(monkeypatch, fake_projection, fake_lora)
    assert (
        main(
            [
                "--projection-json", json.dumps(_projection_spec(tmp_path)),
                "--lora-json", json.dumps(_lora_spec(tmp_path)),
            ]
        )
        == 0
    )
    assert calls == ["projection", "lora"]
