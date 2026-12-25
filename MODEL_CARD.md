---
base_model: Qwen/Qwen2-VL-2B-Instruct
library_name: peft
license: apache-2.0
datasets:
- naver-clova-ix/cord-v2
pipeline_tag: image-text-to-text
tags:
- lora
- qlora
- receipts
- document-extraction
---

# Qwen2-VL-2B receipt extraction adapter (CORD-v2, 800 receipts)

A LoRA adapter for Qwen2-VL-2B-Instruct that reads a receipt image and returns
`{"total", "subtotal", "tax", "items": [{"name", "price"}]}` as JSON, with null for fields that are not printed.

Code: https://github.com/ashike24/receipt-vlm-finetune. The adapter itself is not published; the code rebuilds it.

## Intended use

Research and demos on receipts similar to CORD-v2. Not for accounting, tax or payment decisions without a person
checking the output.

## Training

- Data: the 800 training receipts of CORD-v2 (Indonesian receipts)
- Method: QLoRA, 4-bit NF4, r=16, alpha=32, dropout 0.05, on q_proj, k_proj, v_proj and o_proj of the language model
- 1 epoch, batch size 1, gradient accumulation 4, learning rate 2e-4, seed 42
- Images shrunk to the area of a 448 x 448 square

| Receipts | Base model | Updates | Minutes | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | --- | --- | --- | --- | --- |
| 200 | Qwen/Qwen2-VL-2B-Instruct | 50 | 5.5 | 2.45 | 4.29 |
| 800 | Qwen/Qwen2-VL-2B-Instruct | 200 | 22.0 | 2.54 | 5.17 |

## Evaluation

100 CORD-v2 test receipts, percentages with 95% bootstrap confidence intervals:

| System | Valid JSON | Total | Subtotal | Tax | All 3 fields | Line-item F1 | Latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot VLM | 100.0 [100.0, 100.0] | 89.0 [83.0, 95.0] | 55.0 [45.0, 64.0] | 58.0 [49.0, 68.0] | 34.0 [25.0, 43.0] | 53.2 [44.1, 61.3] | 4.6 |
| OCR + LLM | 100.0 [100.0, 100.0] | 49.0 [39.0, 59.0] | 76.0 [67.0, 84.0] | 82.0 [74.0, 89.0] | 36.0 [27.0, 46.0] | 37.2 [28.7, 45.2] | 6.0 |
| Fine-tuned (200) | 100.0 [100.0, 100.0] | 89.0 [83.0, 95.0] | 78.0 [69.0, 86.0] | 71.0 [62.0, 80.0] | 56.0 [46.0, 66.0] | 58.5 [50.3, 65.9] | 5.4 |
| Fine-tuned (800) | 100.0 [100.0, 100.0] | 88.0 [81.0, 94.0] | 88.0 [81.0, 94.0] | 88.0 [81.0, 94.0] | 73.0 [64.0, 82.0] | 64.2 [56.5, 71.8] | 5.2 |

## Limitations

- Wrong on at least one of total, subtotal and tax for 27 of the 100 test receipts.
- Never returned null on the 5 test receipts without a total.
- Line items are the weakest part; see the F1 above.
- Trained and tested on one collection of Indonesian receipts; other layouts and languages are untested.
- One training run with one seed.

## Use

From the code repository, with the adapter in `adapters/ft-800`:

```python
from PIL import Image
from src.vlm import extract, load_model, load_processor

model, processor = load_model("adapters/ft-800").eval(), load_processor()
print(extract(model, processor, Image.open("receipt.jpg")))
```
