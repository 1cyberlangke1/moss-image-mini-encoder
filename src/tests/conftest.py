"""全仓测试的收集钩子喵。

输入: pytest 收集到的用例列表。
输出: 原地重排用例顺序；不改用例内容、断言或数量。
预期: 需要起子进程的两 rank 用例排到最前，此时 pytest 父进程还没被进程内训练
      撑大，父进程 + 两个子进程的峰值工作集能压在 2GB 以内喵。
"""

from __future__ import annotations


def pytest_collection_modifyitems(items) -> None:
    """把名称含 two_rank 的用例排到最前，其余保持原顺序喵。

    输入:
        items: pytest 已收集的用例对象列表。
    输出:
        无；原地调整 `items` 顺序。
    预期:
        `list.sort` 是稳定排序，非 two_rank 用例之间的相对顺序保持不变，
        两 rank 用例彼此之间的顺序也保持不变喵。
    """
    items.sort(key=lambda item: 0 if "two_rank" in item.name else 1)
