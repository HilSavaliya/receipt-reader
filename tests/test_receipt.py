from datetime import date

import numpy as np

from src.date import find_date, parse_all
from src.receipt import Line, parse_lines
from src.total import amounts, candidates, keyword_rule, largest_amount


def row(text, y, x=0):
    return Line(text, x, y, x + 100, y + 10)


RECEIPT = [
    row("KEDAI RUNCIT ABC", 0),
    row("Date: 25/12/2018 8:13 PM", 20),
    row("Milo 2 x 4.50", 40), row("9.00", 40, x=200),
    row("Bread", 50), row("12.00", 50, x=200),
    row("Sub Total", 70), row("21.00", 70, x=200),
    row("Total", 80), row("21.00", 80, x=200),
    row("Cash", 90), row("50.00", 90, x=200),
    row("Change", 100), row("29.00", 100, x=200),
]


def test_parse_box_file():
    lines = parse_lines("72,25,326,25,326,64,72,64,TAN, WOON YANN\nbroken line")
    assert len(lines) == 1
    assert lines[0].text == "TAN, WOON YANN"  # commas inside the text are kept
    assert lines[0].left == 72 and lines[0].bottom == 64


def test_amounts_need_two_decimals():
    assert amounts("TOTAL RM 1,234.50 qty 3") == [1234.50]
    assert amounts("phone 03-1234 5678") == []


def test_dates():
    assert parse_all("25/12/20188:13:39PM") == [date(2018, 12, 25)]
    assert parse_all("Tel 43-45-47") == []          # looks like a date, isn't one
    assert parse_all("24-MAR-2018") == [date(2018, 3, 24)]
    assert find_date(RECEIPT) == date(2018, 12, 25)


def test_rules_on_a_simple_receipt():
    assert largest_amount(RECEIPT) == 50.00          # the cash paid, which is why this rule fails
    assert keyword_rule(RECEIPT) == 21.00            # skips "Sub Total", takes "Total"


def test_one_feature_row_per_amount():
    values, X = candidates(RECEIPT)
    assert values == [4.50, 9.00, 12.00, 21.00, 21.00, 50.00, 29.00]
    assert X.shape[0] == len(values) and np.isfinite(X).all()
