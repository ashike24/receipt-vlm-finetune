"""Load the vision-language model (4-bit) and run it on one receipt."""
import math
import os

# Transformers' optional hub kernels need `triton`, which is not available on Windows
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from src.schema import PROMPT

BASE_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
MAX_SIDE = 448          # images are capped at the area of a 448 x 448 square
MAX_NEW_TOKENS = 1024


def resize(image):
    """Shrink to at most 448*448 pixels in total, keeping the aspect ratio.

    Receipts are tall, so capping the area keeps more legible text than capping
    the longest side at 448 would, for the same number of visual tokens.
    """
    image = image.convert("RGB")
    scale = math.sqrt(MAX_SIDE * MAX_SIDE / (image.width * image.height))
    if scale >= 1:
        return image
    size = (max(28, round(image.width * scale)), max(28, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def load_processor(model_id=BASE_MODEL):
    return AutoProcessor.from_pretrained(model_id)


def load_model(adapter=None, model_id=BASE_MODEL):
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    return model


def prompt_text(processor):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def extract(model, processor, image):
    """Greedy decoding; returns the raw text the model wrote."""
    inputs = processor(text=[prompt_text(processor)], images=[resize(image)], return_tensors="pt")
    inputs = inputs.to(model.device)
    out = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None
    )
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
