"""从训练日志生成只含真实训练曲线的轻量 SVG loss 图喵。"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

TRAIN_RE = re.compile(
    r"(?<![_A-Za-z])step=(\d+)\b.*?\bloss=([0-9.eE+-]+)"
    r"(?:\s+cosine=([0-9.eE+-]+))?"
)


@dataclass(frozen=True)
class LossPoint:
    """一条训练记录，余弦只作旁路信息，缺失时允许为 None喵。"""

    step: int
    loss: float
    cosine: float | None = None


def parse_training_log(path: Path) -> list[LossPoint]:
    """从文本日志解析 train step，并忽略 VAL、start、finished 行喵。"""
    points: list[LossPoint] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "VAL " in line:
            continue
        match = TRAIN_RE.search(line)
        if match is None:
            continue
        points.append(
            LossPoint(
                step=int(match.group(1)),
                loss=float(match.group(2)),
                cosine=float(match.group(3)) if match.group(3) is not None else None,
            )
        )
    if not points:
        raise ValueError(f"训练日志 {path} 没有可用 loss 记录喵")
    return points


def _map_x(step: int, first: int, last: int) -> float:
    """把 step 映射到 SVG 绘图区横坐标喵。"""
    if last == first:
        return 520.0
    return 90.0 + (step - first) / (last - first) * 820.0


def _map_y(loss: float, minimum: float, maximum: float) -> float:
    """把 loss 映射到 SVG 绘图区纵坐标，低 loss 位于下方喵。"""
    if maximum == minimum:
        return 290.0
    return 470.0 - (loss - minimum) / (maximum - minimum) * 340.0


def plot_training_loss(log_path: Path, output_path: Path, title: str) -> Path:
    """解析训练日志并输出无验证曲线的 SVG 图喵。"""
    points = parse_training_log(log_path)
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".svg":
        raise ValueError("当前 loss 图输出格式请使用 .svg喵")
    first = min(point.step for point in points)
    last = max(point.step for point in points)
    values = [point.loss for point in points]
    span = max(max(values) - min(values), 1e-9)
    minimum = min(values) - span * 0.08
    maximum = max(values) + span * 0.08
    coordinates = [
        (_map_x(point.step, first, last), _map_y(point.loss, minimum, maximum))
        for point in points
    ]
    path_data = " ".join(
        f"{'M' if index == 0 else 'L'} {x:.2f} {y:.2f}"
        for index, (x, y) in enumerate(coordinates)
    )
    circles = "\n".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="#0f766e"/>'
        for x, y in coordinates
    )
    latest = points[-1]
    escaped_title = html.escape(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560">
<rect width="1000" height="560" fill="#f8fafc"/>
<text x="90" y="42" font-family="sans-serif" font-size="24" font-weight="700" fill="#0f172a">{escaped_title}</text>
<text x="90" y="68" font-family="sans-serif" font-size="14" fill="#475569">train loss · step {first}–{last} · latest {latest.loss:.6f}</text>
<g stroke="#cbd5e1" stroke-width="1">
  <line x1="90" y1="130" x2="910" y2="130"/><line x1="90" y1="243.3" x2="910" y2="243.3"/>
  <line x1="90" y1="356.7" x2="910" y2="356.7"/><line x1="90" y1="470" x2="910" y2="470"/>
  <line x1="90" y1="130" x2="90" y2="470"/>
</g>
<g font-family="sans-serif" font-size="12" fill="#475569">
  <text x="38" y="135">{maximum:.4f}</text><text x="38" y="475">{minimum:.4f}</text>
  <text x="88" y="500">{first}</text><text x="870" y="500">{last}</text>
  <text x="455" y="530">Training step</text><text x="18" y="305" transform="rotate(-90 18 305)">Loss</text>
</g>
<path d="{path_data}" fill="none" stroke="#0f766e" stroke-width="2" stroke-linejoin="round"/>
{circles}
</svg>
''',
        encoding="utf-8",
    )
    return output_path
