"""文本主干的跨层 tap 自动选择与手动覆盖喵。"""

from __future__ import annotations

from collections.abc import Mapping


def pick_spaced_taps(num_layers_total: int) -> tuple[int, ...]:
    """按模型层数选择最多六个间隔 tap喵。

    Args:
        num_layers_total: 文本主干的 transformer block 数，必须为正数喵。

    Returns:
        hidden_states 口径的层号，始终包含 0，层数足够时包含 -2喵。
        负号按 `num_layers_total + 1 + tap` 换算成实际下标喵。

    Raises:
        ValueError: 层数不是正整数喵。
    """
    if num_layers_total <= 0:
        raise ValueError("自动 tap 需要正整数模型层数喵")
    if num_layers_total <= 5:
        return tuple(range(num_layers_total))

    candidates = (
        0,
        -2,
        -max(4, int(round(num_layers_total * 0.17))),
        -max(6, int(round(num_layers_total * 0.33))),
        -max(8, int(round(num_layers_total * 0.50))),
        -max(10, int(round(num_layers_total * 0.75))),
    )
    seen: set[int] = set()
    selected: list[int] = []
    for tap in candidates:
        index = normalize_tap(tap, num_layers_total)
        if index not in seen:
            seen.add(index)
            selected.append(tap)
    return tuple(selected)


def normalize_tap(tap: int, num_layers_total: int) -> int:
    """把 hidden_states 层号转换成非负下标喵。

    Args:
        tap: 正数或负数层号喵。
        num_layers_total: transformer block 数喵。

    Returns:
        范围 `0..num_layers_total` 的实际下标，末项为最终 norm喵。

    Raises:
        ValueError: 层号超出模型 hidden_states 轴喵。
    """
    if num_layers_total <= 0:
        raise ValueError("tap 校验需要正整数模型层数喵")
    index = num_layers_total + 1 + tap if tap < 0 else tap
    if index < 0 or index > num_layers_total:
        raise ValueError(
            f"tap {tap} 超出 {num_layers_total} 层模型的 hidden_states 范围喵"
        )
    return index


def resolve_taps(
    spec: str,
    num_layers_total: int | None,
) -> tuple[int, ...]:
    """解析 `auto` 或逗号分隔的手动 tap喵。

    Args:
        spec: `"auto"` 或 `"0,4,8,-2"` 形式喵。
        num_layers_total: 模型 transformer block 数喵。

    Returns:
        保持调用顺序的层号元组喵。

    Raises:
        ValueError: 自动模式缺少层数、列表为空、格式错误、越界或重复喵。
    """
    value = spec.strip().lower()
    if value == "auto":
        if num_layers_total is None:
            raise ValueError("自动 tap 需要先从模型配置读取层数喵")
        return pick_spaced_taps(num_layers_total)

    if not value:
        raise ValueError("taps 不能为空喵")
    try:
        taps = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ValueError(f"taps 必须是 auto 或逗号分隔整数喵：{spec!r}") from error
    if not taps:
        raise ValueError("taps 不能为空喵")

    if num_layers_total is not None:
        normalized = [normalize_tap(tap, num_layers_total) for tap in taps]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"taps 含重复层喵：{spec!r}")
    return taps


def config_layer_count(config: Mapping) -> int:
    """从模型 JSON 配置读取 transformer block 数喵。

    Args:
        config: HuggingFace `config.json` 反序列化后的映射喵。

    Returns:
        `num_hidden_layers`、`num_layers` 或 `n_layer` 中的正整数喵。

    Raises:
        ValueError: 配置中找不到可用的层数喵。
    """
    candidates = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, Mapping):
        candidates.insert(0, text_config)
    for candidate in candidates:
        for key in ("num_hidden_layers", "num_layers", "n_layer"):
            value = candidate.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    raise ValueError("模型配置缺少正整数 num_hidden_layers / num_layers / n_layer喵")
