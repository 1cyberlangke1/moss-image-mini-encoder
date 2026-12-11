"""量化模块的惰性导入契约喵。

`moss_small_encoder.encode.quant` 只在真的加载量化权重时才需要 `comfy_kitchen`；
bf16 路径（Kaggle runtime 环境里没有这个包）必须能正常导入喵。
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]

_BLOCKER = textwrap.dedent(
    """
    import sys

    class _BlockComfyKitchen:
        def find_spec(self, name, path=None, target=None):
            if name == "comfy_kitchen" or name.startswith("comfy_kitchen."):
                raise ImportError("comfy_kitchen blocked by test")
            return None

    sys.meta_path.insert(0, _BlockComfyKitchen())
    import moss_small_encoder.encode.quant as quant
    import moss_small_encoder.encode.encoder as encoder
    print("OK", hasattr(quant, "build_asym_w4a8"), hasattr(encoder, "TextEncoder"))
    """
)


def test_quant_and_encoder_import_without_comfy_kitchen():
    result = subprocess.run(
        [sys.executable, "-c", _BLOCKER],
        capture_output=True,
        text=True,
        cwd=str(SRC),
        env={**os.environ, "PYTHONPATH": str(SRC)},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "OK True True"
