# receipt-vlm-finetune

Fine-tuning a small vision-language model to extract structured JSON from receipt
images on a 4 GB laptop GPU, and measuring it against two baselines.

**Result:** after one epoch on 800 receipts (22 minutes on an RTX 2050), Qwen2-VL-2B gets total,
subtotal and tax all correct on 73% of 100 test receipts, up from 34% for the same model without
fine-tuning. The paired gain is +39 points, 95% CI [+27, +51]. Most of it comes from the model
learning when to say that a field is *not* on the receipt.

## Problem

Given a photo of a receipt, return this JSON, with `null` for fields that are not printed:

```json
{"total": "91000", "subtotal": null, "tax": null, "items": [{"name": "J.STB PROMO", "price": "17500"}]}
```

A general vision-language model can already try this. The question is how much a cheap fine-tune adds,
and whether a plain OCR + LLM pipeline does just as well.

## Pipeline

| System | How it works |
| --- | --- |
| Zero-shot VLM | Qwen2-VL-2B-Instruct in 4-bit, prompted for the schema |
| OCR + LLM | RapidOCR reads the full-resolution image, then qwen2.5:3b (Ollama, JSON-schema mode) fills in the schema |
| Fine-tuned (200) | The same VLM, prompt and image size as zero-shot, plus a LoRA adapter trained on 200 receipts |
| Fine-tuned (800) | The same, trained on all 800 training receipts |

- **Data:** only the public [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) dataset,
  800 training and 100 test receipts. The 200-receipt set is a subset of the 800.
- **Images:** the VLM sees each receipt shrunk to the area of a 448 x 448 square, keeping its shape.
- **Training:** QLoRA (4-bit NF4, r=16 on the language model's attention layers), batch size 1, gradient
  accumulation 4, gradient checkpointing, learning rate 2e-4, 1 epoch, seed 42.
- **Scoring:** amounts are compared without currency symbols, thousands separators or spaces. Names are
  compared without case or spaces. A line item counts only if both name and price match.

## Results

Percentages on 100 test receipts, with 95% bootstrap confidence intervals (2,000 resamples). Latency is the
mean per receipt on an RTX 2050 laptop. Copied from [data/results.md](data/results.md).

| System | Valid JSON | Total | Subtotal | Tax | All 3 fields | Line-item F1 | Latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot VLM | 100.0 [100.0, 100.0] | 89.0 [83.0, 95.0] | 55.0 [45.0, 64.0] | 58.0 [49.0, 68.0] | 34.0 [25.0, 43.0] | 53.2 [44.1, 61.3] | 4.6 |
| OCR + LLM | 100.0 [100.0, 100.0] | 49.0 [39.0, 59.0] | 76.0 [67.0, 84.0] | 82.0 [74.0, 89.0] | 36.0 [27.0, 46.0] | 37.2 [28.7, 45.2] | 6.0 |
| Fine-tuned (200) | 100.0 [100.0, 100.0] | 89.0 [83.0, 95.0] | 78.0 [69.0, 86.0] | 71.0 [62.0, 80.0] | 56.0 [46.0, 66.0] | 58.5 [50.3, 65.9] | 5.4 |
| Fine-tuned (800) | 100.0 [100.0, 100.0] | 88.0 [81.0, 94.0] | 88.0 [81.0, 94.0] | 88.0 [81.0, 94.0] | 73.0 [64.0, 82.0] | 64.2 [56.5, 71.8] | 5.2 |

A field that is not on the receipt counts as correct only if the system returns null.

Paired difference vs zero-shot, in percentage points:

| System | Valid JSON | Total | Subtotal | Tax | All 3 fields | Line-item F1 |
| --- | --- | --- | --- | --- | --- | --- |
| OCR + LLM | +0.0 [+0.0, +0.0] | -40.0 [-50.0, -29.0] | +21.0 [+10.0, +32.0] | +24.0 [+13.0, +35.0] | +2.0 [-10.0, +14.0] | -16.1 [-24.4, -7.4] |
| Fine-tuned (200) | +0.0 [+0.0, +0.0] | +0.0 [-5.0, +5.0] | +23.0 [+14.0, +32.0] | +13.0 [+4.0, +22.0] | +22.0 [+11.0, +32.0] | +5.2 [+0.4, +10.6] |
| Fine-tuned (800) | +0.0 [+0.0, +0.0] | -1.0 [-7.0, +5.0] | +33.0 [+23.0, +43.0] | +30.0 [+20.0, +40.0] | +39.0 [+27.0, +51.0] | +11.0 [+5.4, +17.7] |

### Does more data help?

Yes. Going from 200 to 800 receipts, in percentage points:

| Comparison | Valid JSON | Total | Subtotal | Tax | All 3 fields | Line-item F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 800 vs 200 | +0.0 [+0.0, +0.0] | -1.0 [-3.0, +0.0] | +10.0 [+4.0, +17.0] | +17.0 [+10.0, +24.0] | +17.0 [+9.0, +25.0] | +5.8 [+1.7, +10.2] |

Both runs are one epoch, so the 800-receipt model also took four times as many optimizer updates. This
comparison does not separate "more varied data" from "more training steps".

| Receipts | Base model | Updates | Minutes | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | --- | --- | --- | --- | --- |
| 200 | Qwen/Qwen2-VL-2B-Instruct | 50 | 5.5 | 2.45 | 4.29 |
| 800 | Qwen/Qwen2-VL-2B-Instruct | 200 | 22.0 | 2.54 | 5.17 |

Allocated is what the tensors needed. Reserved also counts PyTorch's cache; where it is above the card's
4 GiB, Windows placed the rest in shared system memory.

## Findings

1. **Fine-tuning mostly taught the model when to answer null.** On the 35 receipts without a subtotal,
   zero-shot never returned null (0/35) and the 800-receipt model did so 31 times. On the 65 receipts that have
   a subtotal, accuracy barely moved (55 to 57). Tax improved on both kinds of receipt.
2. **It did not improve the total.** Zero-shot already gets 89%, and the fine-tuned models get 89% and 88%.
   Neither ever returned null on the 5 receipts without a total.
3. **OCR + LLM fails at choosing, not at reading.** It got 47 totals wrong on receipts that have one. In 41 of
   those the right amount was in the OCR text, and in 18 the LLM returned the amount paid instead.
   It still beats zero-shot on subtotal and tax.
4. **Line items are the weak spot.** The best model reaches 64.2% F1. Matching is strict, so one misread
   character in a name makes the item wrong.
5. **Valid JSON does not separate these systems.** All four scored 100%, so that number says nothing about
   whether the values are right.

Raw outputs, including failures, are in [data/examples.md](data/examples.md).

| System | Total | Subtotal | Tax |
| --- | --- | --- | --- |
| Zero-shot VLM | 89/95 | 55/65 | 24/41 |
| OCR + LLM | 48/95 | 56/65 | 27/41 |
| Fine-tuned (200) | 89/95 | 57/65 | 27/41 |
| Fine-tuned (800) | 88/95 | 57/65 | 33/41 |

*Correct values on receipts where the field is present.*

| System | Total | Subtotal | Tax |
| --- | --- | --- | --- |
| Zero-shot VLM | 0/5 | 0/35 | 34/59 |
| OCR + LLM | 1/5 | 20/35 | 55/59 |
| Fine-tuned (200) | 0/5 | 21/35 | 44/59 |
| Fine-tuned (800) | 0/5 | 31/35 | 55/59 |

*Correct nulls on receipts where the field is absent.*

## Limitations

- One small model, one seed and one epoch. The intervals cover the choice of test receipts, not training randomness.
- 100 test receipts, so the intervals are wide, up to about 20 points.
- CORD receipts are Indonesian, and training and test receipts come from the same collection. The results may not
  transfer to other countries, languages or layouts.
- The OCR + LLM baseline uses an off-the-shelf prompt and no examples. A larger LLM or a tuned prompt could do better.
- The systems do not see the same input: OCR reads the full-resolution image, while the VLM sees a small one.
- Some CORD annotations are incomplete. For example, test receipt 12 lists its line totals under a different key,
  so it has no line items in the ground truth here.
- Latency was measured one receipt at a time on one laptop. Part of the OCR + LLM run overlapped with package
  downloads, so treat small latency differences as noise.

## Next steps

- Repeat training with several seeds, and train the 200-receipt set for four epochs to separate data from steps.
- Try larger images, which should help with line-item names.
- Test on receipts from another country.
- Give the OCR + LLM baseline a few worked examples.

## Run it

Needs Windows, Python 3.12, an NVIDIA GPU with 4 GB of memory, and [Ollama](https://ollama.com) for the OCR + LLM baseline.

```powershell
ollama pull qwen2.5:3b
.\run.ps1 setup      # venv, CUDA build of PyTorch, libraries
.\run.ps1 gpu        # should print True and the GPU name
.\run.ps1 data       # download CORD-v2, write data/dataset_stats.json
.\run.ps1 train200   # about 6 minutes on an RTX 2050
.\run.ps1 train800   # about 22 minutes
.\run.ps1 predict    # all 4 systems; continues where it stopped
.\run.ps1 evaluate   # writes data/results.md, results.json and examples.md
.\run.ps1 demo       # Gradio demo with the 800-receipt adapter
```

The saved predictions are in the repo, so `evaluate` works without a GPU. Delete `data/predictions/` to
predict from scratch.

## Adapter

The adapter is not published. This machine was not logged in to Hugging Face, so the upload was skipped, and
weights are never committed to this repo. `train800` rebuilds it. See [MODEL_CARD.md](MODEL_CARD.md).

## License

Code: MIT. CORD-v2 and Qwen2-VL have their own licenses.
