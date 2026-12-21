"""Find the receipt date.

A regular expression finds anything that looks like a date, then impossible ones are
thrown away (phone numbers like 43-45-47 match the pattern but have no month 45).
"""
import re
from datetime import date

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

PATTERNS = [
    # 25/12/2018, 25-12-18, 25.12.2018  -> day first, as on these receipts
    # The year may run straight into the time when OCR drops a space ("25/12/20188:13"),
    # so a 4-digit year is taken even when more digits follow, and _year() sorts it out.
    # Both separators must be the same, which rules out codes like "WA03 - 24/240".
    (re.compile(r"(?<![A-Za-z\d])(\d{1,2})\s?([/\-.])\s?(\d{1,2})\s?\2\s?(\d{4}|\d{2}(?!\d))"), "dmy"),
    # 2018-12-25
    (re.compile(r"(?<!\d)(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?!\d)"), "ymd"),
    # 25 Dec 2018, 24-MAR-2018, 02/JAN/2017
    (re.compile(r"(?<!\d)(\d{1,2})[\s/\-.]?([a-z]{3})[a-z]*[\s/\-.,]*(\d{4}|\d{2}(?!\d))", re.I), "dMy"),
]


def _year(text: str) -> int:
    """'2018' -> 2018, '18' -> 2018, and '1815' (a 2-digit year glued to a time) -> 2018."""
    if len(text) == 4 and 2000 <= int(text) <= 2030:
        return int(text)
    return 2000 + int(text[:2])


def _make(y, m, d):
    y = _year(str(y))
    try:
        return date(y, int(m), int(d))
    except ValueError:
        return None


def parse_all(text: str) -> list[date]:
    found = []
    for rx, order in PATTERNS:
        for g in rx.findall(text):
            if order == "dmy":
                d, _sep, m, y = g
                dt = _make(y, m, d) or _make(y, d, m)  # fall back to month-first
            elif order == "ymd":
                dt = _make(g[0], g[1], g[2])
            else:
                month = MONTHS.get(g[1].lower()[:3])
                dt = _make(g[2], month, g[0]) if month else None
            if dt and 2000 <= dt.year <= 2030:
                found.append(dt)
    return found


def find_date(lines) -> date | None:
    for ln in lines:
        found = parse_all(ln.text)
        if found:
            return found[0]
    return None
