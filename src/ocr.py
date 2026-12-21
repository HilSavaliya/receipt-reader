"""Turn a receipt photo into text lines with boxes, using RapidOCR (runs offline, no API key)."""
from src.receipt import Line

_engine = None


def image_to_lines(image) -> list[Line]:
    """image can be a file path or a numpy array."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    result, _ = _engine(image)
    lines = []
    for box, text, _score in result or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        lines.append(Line(text, min(xs), min(ys), max(xs), max(ys)))
    return lines
