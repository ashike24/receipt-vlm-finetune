"""Load CORD-v2 and convert it to the target schema.

python -m src.data   writes data/dataset_stats.json
"""
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from src.schema import FIELDS, dump, to_target

DATASET = "naver-clova-ix/cord-v2"
SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_split(split):
    """Dataset with an `image` column and a `target` column (JSON string)."""
    ds = load_dataset(DATASET, split=split)
    return ds.map(
        lambda row: {"target": dump(to_target(json.loads(row["ground_truth"])["gt_parse"]))},
        remove_columns=["ground_truth"],
    )


def train_order(n_total):
    """Fixed shuffled order; the 200-receipt set is a prefix of the 800-receipt set."""
    order = list(range(n_total))
    random.Random(SEED).shuffle(order)
    return order


def stats(ds):
    targets = [json.loads(t) for t in ds["target"]]
    counts = sorted(len(t["items"]) for t in targets)
    sizes = Counter(f"{w}x{h}" for w, h in (img.size for img in ds["image"]))
    return {
        "receipts": len(targets),
        "with_field": {f: sum(t[f] is not None for t in targets) for f in FIELDS},
        "items_total": sum(counts),
        "items_median": counts[len(counts) // 2],
        "items_max": counts[-1],
        "target_chars_max": max(len(t) for t in ds["target"]),
        "most_common_image_sizes": dict(sizes.most_common(3)),
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)
    out = {"dataset": DATASET, **{s: stats(load_split(s)) for s in ("train", "test")}}
    (DATA_DIR / "dataset_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
