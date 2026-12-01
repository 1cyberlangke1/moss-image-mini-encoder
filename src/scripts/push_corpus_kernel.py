"""推 Kaggle 语料 notebook：账号运行时从 kaggle CLI 读，零硬编码喵。

输入: src/scripts/kaggle_build_corpus.ipynb + 本脚本同目录的 kernel-metadata 模板。
输出: 推送 kernel，metadata 的 dataset_sources 按当前登录账号动态生成，
      notebook 启动时平台自动挂载这三个数据集，代码按文件名读、不重抓。
预期: 谁 clone 仓库、用自己 kaggle CLI 登录、跑本脚本，就挂谁名下的
      moss-raw-* 数据集，不需要手填账号、不需要网页点 Add Data。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KAGGLE = ROOT / ".venv" / "Scripts" / "kaggle.exe"
SLUGS = ("moss-raw-danbooru", "moss-raw-danbooru-cn", "moss-raw-wikidata")
KERNEL_ID = "moss-corpus-builder"


def current_username() -> str:
    """从 kaggle CLI 当前登录态读用户名，不写死喵。"""
    out = subprocess.run([str(KAGGLE), "config", "view"],
                         capture_output=True, text=True, check=True).stdout
    m = re.search(r"^\s*-?\s*username:\s*(\S+)", out, re.M)
    if not m:
        raise RuntimeError("kaggle config view 里没有 username，请先登录 kaggle CLI")
    return m.group(1)


def main() -> int:
    user = current_username()
    kernel_id = f"{user}/{KERNEL_ID}"
    metadata = {
        "id": kernel_id,
        "title": "MOSS Corpus Builder",
        "code_file": "kaggle_build_corpus.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        # 账号运行时拼出，平台启动时自动挂载，代码不重抓喵
        "dataset_sources": [f"{user}/{slug}" for slug in SLUGS],
        "kernel_sources": [],
        "competition_sources": [],
    }
    stage = ROOT / "push_kernel"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(HERE / "kaggle_build_corpus.ipynb", stage / "kaggle_build_corpus.ipynb")
    (stage / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("kernel:", kernel_id)
    print("dataset_sources:", metadata["dataset_sources"])
    r = subprocess.run([str(KAGGLE), "kernels", "push", "-p", str(stage)])
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
