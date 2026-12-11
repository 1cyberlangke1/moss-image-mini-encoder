"""推 CPU 接力自检 Kernel：断点恢复 + 跨会话数据集往返喵。

输入:
    - 本机 Kaggle 登录态（只取账号名）；
    - 当前工作区源码（内嵌进 Kernel，覆盖 clone 下来的远端版本）。
输出:
    - `push_kernel/cpu-relay/` 下的 metadata 与 runner，并推送启动。
预期:
    Kernel 只用 CPU：先跑断点/串联相关单测，再用 `kagglehub` 上传一个
    含三文件的断点目录、删本地、重新下载并比对 sha256，验证跨会话接力喵。
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from push_train_kernel import collect_source_overlay  # noqa: E402

SLUG = "moss-cpu-relay-check"
STATE_HANDLE = "cyberlangke/moss-cpu-relay-state"
TEST_FILES = (
    "src/tests/test_train_lora_resume.py",
    "src/tests/test_train_pipeline.py",
    "src/tests/test_runtime_bundle.py",
)

RUNNER = '''\
"""CPU 接力自检：单测 + 断点数据集往返喵。"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "__REPO_URL__"
REPO_DIR = Path("/kaggle/working/moss-image-mini-encoder")
OVERLAY = json.loads(base64.b64decode("__OVERLAY_B64__").decode("utf-8"))
STATE_HANDLE = "__STATE_HANDLE__"
PHASE = "__PHASE__"
TEST_FILES = json.loads(base64.b64decode("__TEST_FILES_B64__").decode("utf-8"))


def run(command, **kwargs):
    """执行子进程并打印命令喵。"""
    print("[relay] $", " ".join(str(item) for item in command), flush=True)
    return subprocess.run([str(item) for item in command], check=False, **kwargs).returncode


def prepare_repo() -> None:
    """clone 仓库并覆盖当前工作区源码喵。"""
    if not (REPO_DIR / "src" / "scripts" / "train_projection.py").is_file():
        run(["git", "clone", "--depth", "1", "--branch", "dev", REPO_URL, str(REPO_DIR)])
    for relative, content in OVERLAY.items():
        target = REPO_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print("[relay] overlay", len(OVERLAY), "files", flush=True)


def check_tests() -> bool:
    """跑断点与串联相关单测喵。"""
    code = run(
        [sys.executable, "-m", "pytest", "-q", "-o", "pythonpath=src", *TEST_FILES],
        cwd=REPO_DIR,
    )
    print("RELAY", "tests", "ok" if code == 0 else "fail", flush=True)
    return code == 0


def relay_payload() -> dict[str, str]:
    """返回断点目录的固定内容（文件名 -> 文本）喵。

    输入: 无。
    输出: 三文件字典，内容固定，便于下载相按 sha256 校验。
    预期: 上传相与下载相用同一份内容，跨会话可对齐喵。
    """
    return {
        "rank-0.json": json.dumps(
            {"next_batch": 42, "accumulator": "rank-0-step-00000042.npz"},
            sort_keys=True,
        ),
        "rank-0-step-00000042.npz": "fake-state-bytes",
        "README.txt": "relay state",
    }


def check_upload() -> bool:
    """上传相：写文件、上传、打印 sha256喵。

    输入: 无。
    输出: 上传成功与否。
    预期: 数据集不存在时由 kagglehub 自动创建喵。
    """
    import kagglehub

    local = Path("/kaggle/working/relay_state")
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True)
    for name, text in relay_payload().items():
        (local / name).write_text(text, encoding="utf-8")
    try:
        kagglehub.dataset_upload(STATE_HANDLE, str(local), version_notes="relay upload")
        print("RELAY upload ok", flush=True)
        return True
    except Exception as error:
        print("RELAY upload fail", type(error).__name__, str(error)[:200], flush=True)
        return False


def check_download() -> bool:
    """下载相：下载数据集并逐文件比对 sha256喵。

    输入: 无。
    输出: 内容一致与否。
    预期: 只在数据集已有版本的会话里跑，避免平台「不能挂载新数据集」规则喵。
    """
    import kagglehub

    try:
        downloaded = Path(kagglehub.dataset_download(STATE_HANDLE))
    except Exception as error:
        print("RELAY download fail", type(error).__name__, str(error)[:200], flush=True)
        return False
    found = {path.name: path for path in downloaded.rglob("*") if path.is_file()}
    mismatched = []
    for name, text in relay_payload().items():
        path = found.get(name)
        if path is None:
            mismatched.append(name)
            continue
        actual = path.read_text(encoding="utf-8")
        if name.endswith(".json"):
            # 旧版本可能键序不同，按语义比对，不比字节喵
            try:
                same = json.loads(actual) == json.loads(text)
            except ValueError:
                same = False
        else:
            same = actual == text
        if not same:
            mismatched.append(name)
    print("RELAY download ok" if not mismatched else "RELAY download fail", "mismatch=", mismatched, flush=True)
    return not mismatched


def main() -> int:
    """按 PHASE 跑单测与上传或下载喵。

    输入: 无（PHASE 常量决定相）。
    输出: 退出码。
    预期: 两相都必须绿，才算跨会话接力成立喵。
    """
    prepare_repo()
    tests_ok = check_tests()
    if PHASE == "download":
        relay_ok = check_download()
    else:
        relay_ok = check_upload()
    print("RELAY", "SUMMARY", "phase=", PHASE, "tests=", tests_ok, "relay=", relay_ok, flush=True)
    return 0 if (tests_ok and relay_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_metadata(account: str, phase: str = "upload") -> dict:
    """生成 CPU Kernel 元数据喵。

    输入: Kaggle 用户名与相名。
    输出: 元数据字典。
    预期: 关闭 GPU/TPU、只开联网；下载相把状态数据集写进 `dataset_sources`，
          批处理会话只有这样才能挂到数据集喵。
    """
    return {
        "id": f"{account}/{SLUG}",
        "title": "moss cpu relay check",
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "docker_image_pinning_type": "latest",
        "dataset_sources": [STATE_HANDLE] if phase == "download" else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def render(overlay: dict[str, str], phase: str = "upload") -> str:
    """渲染自包含 runner 源码喵。

    输入: 覆盖表与相名（`upload` 或 `download`）。
    输出: Python 源码文本。
    预期: 账号、仓库地址、测试清单与相名都从常量填进去，脚本不出现本机路径喵。
    """
    if phase not in {"upload", "download"}:
        raise ValueError("phase 只能是 upload 或 download喵")
    tests = list(TEST_FILES) + [
        relative
        for relative in overlay
        if relative.startswith("src/tests/") and relative not in TEST_FILES
    ]
    return (
        RUNNER.replace(
            "__REPO_URL__",
            "https://github.com/1cyberlangke1/moss-image-mini-encoder.git",
        )
        .replace(
            "__OVERLAY_B64__",
            base64.b64encode(
                json.dumps(overlay, ensure_ascii=False).encode("utf-8")
            ).decode("ascii"),
        )
        .replace("__STATE_HANDLE__", STATE_HANDLE)
        .replace("__PHASE__", phase)
        .replace(
            "__TEST_FILES_B64__",
            base64.b64encode(
                json.dumps(tests, ensure_ascii=False).encode("utf-8")
            ).decode("ascii"),
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """生成暂存目录并推送 CPU Kernel喵。"""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("upload", "download"),
        default="upload",
        help="upload 建数据集；download 在后续会话里下载并校验喵",
    )
    args = parser.parse_args(argv)
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    account = api.get_config_value("username")
    if not account:
        raise RuntimeError("Kaggle CLI 没有用户名喵")
    overlay = collect_source_overlay(ROOT)
    for relative in TEST_FILES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"缺少测试文件 {relative}喵")
        overlay[relative] = path.read_text(encoding="utf-8")
    metadata = build_metadata(str(account), phase=args.phase)
    stage = ROOT / "push_kernel" / "cpu-relay"
    if stage.exists():
        import shutil as _shutil

        _shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (stage / "runner.py").write_text(
        render(overlay, phase=args.phase), encoding="utf-8"
    )
    print("[relay] stage", stage, "overlay", len(overlay), flush=True)
    response = api.kernels_push(str(stage))
    print("[relay] pushed:", response, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

