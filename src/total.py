"""Find the total amount on a receipt.

Every amount printed on the receipt becomes a candidate. Each candidate gets a few
numbers describing it (how big it is, where it sits, which words are on its row),
and a classifier scores how likely it is to be the total. The best score wins.
"""
import math
import re

import numpy as np

from src.receipt import Line, same_row

AMOUNT = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})*|\d+)\.(\d{2})(?![\d.])")

KEYWORDS = {
    "total": r"\btotal\b|\bttl\b",
    "grand": r"\bgrand\b",
    "net": r"\bnett?\b",
    "sub": r"\bsub\s*-?\s*total\b|\bsubtotal\b",
    "rounding": r"\bround",
    "cash": r"\bcash\b|\btender",
    "change": r"\bchange\b|\bbalance\b",
    "tax": r"\bgst\b|\btax\b|\bsst\b|\bservice\b",
    "discount": r"\bdisc",
    "incl": r"\bincl",
    "amount": r"\bamount\b|\bamt\b",
    "qty": r"\bqty\b|\bx\s*\d|\d\s*x\b",
}
KEYWORD_RES = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}

FEATURE_NAMES = (
    ["log_value", "value_rank", "is_max", "times_seen", "y_pos", "x_pos", "row_from_bottom"]
    + [f"row_{k}" for k in KEYWORDS]
    + [f"line_{k}" for k in KEYWORDS]
    + ["has_rm", "rows_with_total_below"]
)


def amounts(text: str) -> list[float]:
    return [float(a.replace(",", "") + "." + b) for a, b in AMOUNT.findall(text)]


def candidates(lines: list[Line]):
    """Return (values, feature matrix) for every amount on the receipt."""
    found = [(i, v) for i, ln in enumerate(lines) for v in amounts(ln.text)]
    if not found:
        return [], np.zeros((0, len(FEATURE_NAMES)))

    values = [v for _, v in found]
    distinct = sorted(set(values), reverse=True)
    top = min(ln.top for ln in lines)
    height = max(ln.bottom for ln in lines) - top or 1.0
    width = max(ln.right for ln in lines) or 1.0

    rows = {i: [ln for ln in lines if same_row(ln, lines[i])] for i, _ in found}
    total_rows = [ln for ln in lines if KEYWORD_RES["total"].search(ln.text)]

    feats = []
    for i, v in found:
        ln = lines[i]
        row_text = " ".join(r.text for r in rows[i])
        below = [r for r in lines if r.mid_y > ln.mid_y + ln.height]
        f = [
            math.log1p(v),
            distinct.index(v) / max(len(distinct) - 1, 1),
            float(v == distinct[0]),
            values.count(v),
            (ln.mid_y - top) / height,
            ln.right / width,
            len({round(r.mid_y / ln.height) for r in below}),
        ]
        f += [float(bool(rx.search(row_text))) for rx in KEYWORD_RES.values()]
        f += [float(bool(rx.search(ln.text))) for rx in KEYWORD_RES.values()]
        f += [
            float("rm" in row_text.lower()),
            sum(r.mid_y > ln.mid_y + ln.height for r in total_rows),
        ]
        feats.append(f)
    return values, np.array(feats, dtype=float)


def largest_amount(lines: list[Line]):
    """Baseline 1: the biggest number on the receipt."""
    vals = [v for ln in lines for v in amounts(ln.text)]
    return max(vals) if vals else None


def keyword_rule(lines: list[Line]):
    """Baseline 2: the amount on the last row that says TOTAL (not subtotal), else the biggest."""
    best = None
    for ln in lines:
        row = [r for r in lines if same_row(r, ln)]
        row_text = " ".join(r.text for r in row)
        if KEYWORD_RES["total"].search(row_text) and not KEYWORD_RES["sub"].search(row_text):
            vals = [v for r in row for v in amounts(r.text)]
            if vals:
                best = vals[-1]
    return best if best is not None else largest_amount(lines)


def predict_total(model, lines: list[Line]):
    values, X = candidates(lines)
    if not values:
        return None
    scores = model.predict_proba(X)[:, 1]
    return values[int(np.argmax(scores))]
