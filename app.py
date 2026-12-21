"""Upload a receipt photo, get the date and total back.

Run locally:  python app.py   (train the model first, see README)
"""
import gradio as gr

from src.date import find_date
from src.ocr import image_to_lines
from src.predict import load_model
from src.total import predict_total

MODEL = load_model()


def read(image):
    if image is None:
        return "", "", ""
    lines = image_to_lines(image)
    d = find_date(lines)
    t = predict_total(MODEL, lines)
    text = "\n".join(ln.text for ln in lines)
    return (d.strftime("%d %b %Y") if d else "not found"), (f"{t:.2f}" if t is not None else "not found"), text


demo = gr.Interface(
    fn=read,
    inputs=gr.Image(type="numpy", label="Receipt photo"),
    outputs=[gr.Textbox(label="Date"), gr.Textbox(label="Total"), gr.Textbox(label="Text the OCR saw", lines=12)],
    title="Receipt reader",
    description="Finds the date and the total on a printed receipt. Works best on flat, well-lit photos.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
