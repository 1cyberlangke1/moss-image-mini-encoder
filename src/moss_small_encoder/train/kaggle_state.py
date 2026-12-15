"""Kaggle 断点数据集的下载与上传，训练脚本共用一份实现喵。

输入是 `owner/slug` 句柄与本地可写断点目录。
输出是复制好的断点文件，或把断点目录推成数据集新版本。
预期是只操作断点目录本身，不碰语料、教师分片和模型权重喵。
"""

from __future__ import annotations

import shutil
from pathlib import Path


def download_state_dataset(
    handle: str,
    state_dir: Path,
    *,
    input_root: Path = Path("/kaggle/input"),
    label: str,
    pointer: str = "rank-0.json",
) -> None:
    """把上次会话的断点复制到可写目录喵。

    Args:
        handle: `owner/slug`，断点数据集引用喵。
        state_dir: 本会话可写的断点目录喵。
        input_root: Kaggle 挂载根，测试时可传临时目录喵。
        label: 日志前缀，例如 `projection` 或 `lora`喵。
        pointer: 判定"已有断点"的指针文件名喵。

    Returns:
        None喵。

    Expected:
        本地已有指针文件时跳过；优先从 `/kaggle/input/<slug>` 复制。
        挂载不存在时退回 kagglehub 下载；下载失败视作首次运行，
        打印后返回，不复制任何文件喵。
    """
    state_dir = Path(state_dir)
    if (state_dir / pointer).is_file():
        print(f"[{label}] 本地已有断点，跳过下载 {handle}喵", flush=True)
        return
    slug = handle.split("/", 1)[-1]
    owner = handle.split("/", 1)[0]
    root = Path(input_root)
    # 新版数据集挂载在 `input/datasets/<owner>/<slug>`，老会话才是 `input/<slug>`；
    # 只认老路径会让每次续训都退回 kagglehub 下载，断点读不到就白烧一整轮喵。
    candidates = (root / slug, root / "datasets" / owner / slug)
    mounted = next((path for path in candidates if path.is_dir()), None)
    if mounted is not None:
        source = mounted
        source_kind = "挂载"
    else:
        import kagglehub

        try:
            source = Path(kagglehub.dataset_download(handle))
        except Exception as error:
            print(
                f"[{label}] 没有可用断点 {handle}："
                f"{type(error).__name__}，从头开始喵",
                flush=True,
            )
            return
        source_kind = "kagglehub"
    state_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in source.rglob("*"):
        if not item.is_file():
            continue
        target = state_dir / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        copied += 1
    print(
        f"[{label}] 从 {handle}（{source_kind}）恢复断点："
        f"{copied} 个文件 -> {state_dir}喵",
        flush=True,
    )


def upload_state_dataset(
    handle: str,
    state_dir: Path,
    note: str,
    *,
    label: str,
) -> bool:
    """把当前断点目录上传成 Kaggle Dataset 新版本喵。

    Args:
        handle: `owner/slug`喵。
        state_dir: 含指针文件和断点文件的目录喵。
        note: 版本说明，例如 `step 400`喵。
        label: 日志前缀喵。

    Returns:
        True 表示上传成功；False 表示镜像失败喵。

    Expected:
        数据集新增一个版本；只应由单个 rank 调用，避免并发写同一数据集喵。
        镜像只是跨会话续训的便利手段，凭证过期（Kernel 内实测 401）时
        必须只告警、返回 False，**不能**把已经跑完的训练进程打死喵。
    """
    import kagglehub

    try:
        kagglehub.dataset_upload(
            handle,
            str(Path(state_dir)),
            version_notes=note,
        )
    except Exception as error:  # noqa: BLE001 - 镜像失败不能中断训练
        print(
            f"[{label}] 断点上传失败 {handle}（{type(error).__name__}），"
            f"本地断点仍保留喵",
            flush=True,
        )
        return False
    print(f"[{label}] 断点已上传 {handle}：{note}喵", flush=True)
    return True
