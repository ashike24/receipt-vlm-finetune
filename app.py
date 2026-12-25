"""Gradio demo: upload a receipt, get JSON from the fine-tuned model.

python app.py [--adapter adapters/ft-800]   (a Hugging Face repo id also works)
"""
import argparse

import gradio as gr

from src.schema import parse_json
from src.vlm import extract, load_model, load_processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapters/ft-800")
    args = ap.parse_args()
    model, processor = load_model(args.adapter).eval(), load_processor()

    def run(image):
        if image is None:
            raise gr.Error("Upload a receipt image first.")
        raw = extract(model, processor, image)
        return parse_json(raw), raw

    gr.Interface(
        fn=run,
        inputs=gr.Image(type="pil", label="Receipt"),
        outputs=[gr.JSON(label="Extracted JSON"), gr.Textbox(label="Raw model output")],
        title="Receipt to JSON",
        description="Qwen2-VL-2B fine-tuned on CORD-v2 (Indonesian receipts). It makes mistakes: check the values.",
        flagging_mode="never",
    ).launch()


if __name__ == "__main__":
    main()
