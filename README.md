# receipt-vlm-finetune

Fine-tuning a small vision-language model to extract structured JSON from
receipt images on a 4 GB laptop GPU, and measuring it against honest baselines.

> Work in progress: results are added once the evaluation has run.

## Target output

```json
{"total": "45,500", "subtotal": "45,500", "tax": null, "items": [{"name": "ICED LATTE", "price": "45,500"}]}
```

## Data

Only the public [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
dataset is used. It is downloaded from Hugging Face and never committed.

## Setup (Windows, PowerShell)

```powershell
.\run.ps1 setup   # venv + CUDA build of PyTorch + libraries
.\run.ps1 gpu     # should print True and the GPU name
```

## License

MIT
