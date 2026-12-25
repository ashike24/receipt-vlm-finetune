"""Baseline (b): RapidOCR text -> qwen2.5:3b (Ollama) -> JSON."""
import numpy as np
import requests
from rapidocr_onnxruntime import RapidOCR

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM = "qwen2.5:3b"

AMOUNT = {"type": ["string", "null"]}
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "total": AMOUNT,
        "subtotal": AMOUNT,
        "tax": AMOUNT,
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "price": {"type": "string"}},
                "required": ["name", "price"],
            },
        },
    },
    "required": ["total", "subtotal", "tax", "items"],
}


def to_rows(result):
    """Join OCR boxes that sit on the same printed line, left to right."""
    boxes = []
    for box, text, _score in result or []:
        ys = [p[1] for p in box]
        boxes.append((sum(ys) / 4, max(ys) - min(ys), min(p[0] for p in box), text))
    boxes.sort()
    rows = []
    for y, height, x, text in boxes:
        if rows and abs(y - rows[-1]["y"]) < 0.5 * height:
            rows[-1]["cells"].append((x, text))
        else:
            rows.append({"y": y, "cells": [(x, text)]})
    return "\n".join("  ".join(t for _, t in sorted(r["cells"])) for r in rows)


class OcrLlm:
    def __init__(self):
        self.ocr = RapidOCR()

    def extract(self, image):
        """Returns (raw LLM output, OCR text). OCR sees the full-resolution image."""
        from src.schema import PROMPT

        result, _ = self.ocr(np.array(image.convert("RGB"))[:, :, ::-1])
        text = to_rows(result)
        reply = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM,
                "messages": [{"role": "user", "content": f"{PROMPT}\n\nReceipt text (from OCR):\n{text}"}],
                "format": JSON_SCHEMA,
                "stream": False,
                "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024},
            },
            timeout=600,
        )
        reply.raise_for_status()
        return reply.json()["message"]["content"], text
