"""Read a receipt's OCR output: one text line per row, with its box.

The OCR files have one line per text box:
    x1,y1,x2,y2,x3,y3,x4,y4,text
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Line:
    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def mid_y(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 1.0)


def parse_lines(raw: str) -> list[Line]:
    lines = []
    for row in raw.splitlines():
        parts = row.strip().split(",", 8)
        if len(parts) < 9:
            continue
        try:
            xs = [float(v) for v in parts[0:8:2]]
            ys = [float(v) for v in parts[1:8:2]]
        except ValueError:
            continue
        lines.append(Line(parts[8].strip(), min(xs), min(ys), max(xs), max(ys)))
    return lines


def read_lines(path: Path) -> list[Line]:
    return parse_lines(Path(path).read_text(encoding="utf-8", errors="replace"))


def same_row(a: Line, b: Line) -> bool:
    """True when two boxes sit on the same printed row (their middles are close)."""
    return abs(a.mid_y - b.mid_y) < 0.6 * max(a.height, b.height)
