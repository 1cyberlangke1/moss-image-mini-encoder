"""教师读取偏移的对应关系测试喵。

输入: 假的教师缓存与本地批下标。
输出: 无（断言失败即失败）。
预期: 本地下标必须被平移到全局下标后再读，尾部取材才不会读到错行喵。
"""

from __future__ import annotations

import numpy as np

from scripts import train_projection


class _RecordingCache:
    """记录 `read_prompts` 实际请求的全局下标喵。"""

    def __init__(self, d_out: int = 1) -> None:
        """只保存调用记录，不真的读文件喵。"""
        self.calls: list[list[int]] = []
        self.d_out = d_out

    def read_prompts(self, prompt_indices, drop_first: bool = False) -> np.ndarray:
        """返回与请求条数匹配的零特征，并记下请求的下标喵。"""
        indices = [int(value) for value in prompt_indices]
        self.calls.append(indices)
        return np.zeros((len(indices), self.d_out), dtype=np.float32)


def test_iter_teacher_reads_shifts_local_indices_to_global() -> None:
    """偏移 100 时，本地 [0,1] 与 [2] 必须读成 [100,101] 与 [102] 喵。"""
    cache = _RecordingCache()
    rows = list(
        train_projection._iter_teacher_reads(
            cache, [[0, 1], [2]], offset=100
        )
    )
    assert len(rows) == 2
    assert cache.calls == [[100, 101], [102]]


def test_iter_teacher_reads_without_offset_is_identity() -> None:
    """偏移为 0 时下标原样传给缓存喵。"""
    cache = _RecordingCache()
    list(train_projection._iter_teacher_reads(cache, [[3, 4]], offset=0))
    assert cache.calls == [[3, 4]]


def test_iter_teacher_reads_keeps_batch_order() -> None:
    """多批时必须按批顺序请求，不能乱序喵。"""
    cache = _RecordingCache()
    list(
        train_projection._iter_teacher_reads(
            cache, [[0], [1], [2]], offset=7
        )
    )
    assert cache.calls == [[7], [8], [9]]
