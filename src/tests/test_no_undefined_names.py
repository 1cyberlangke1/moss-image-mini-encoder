"""全仓静态卫生：src 里不允许存在 pyflakes 报的 undefined name 喵。

背景：`quant.py` 注解里用 `QuantizedTensor`、`store.py` 用 `Sequence`、
`test_comfyui_adapter.py` 用 `Path` 都没导入。因为模块有
`from __future__ import annotations`，注解是懒字符串，运行时不炸，但
`typing.get_type_hints` 一碰就是 NameError；这类潜伏雷统一由本测试拦截喵。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyflakes", reason="pyflakes 未安装时跳过静态扫描喵")

ROOT = Path(__file__).resolve().parents[2]


def test_src_has_no_undefined_names():
    """pyflakes 的 undefined name 必须为零喵。"""
    result = subprocess.run(
        [sys.executable, "-m", "pyflakes", str(ROOT / "src")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    undefined = [
        line for line in result.stdout.splitlines() if "undefined name" in line
    ]
    assert undefined == [], "存在未定义名字喵:\n" + "\n".join(undefined)
