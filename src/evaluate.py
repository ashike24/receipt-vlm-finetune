"""Score the saved predictions of the 4 systems on the 100 CORD-v2 test receipts.

python -m src.evaluate   writes data/results.json, data/results.md, data/examples.md
"""
import json
from collections import Counter

import numpy as np
from datasets import load_dataset

from src.data import DATA_DIR, DATASET, SEED, load_split
from src.predict import SYSTEMS, read_jsonl
from src.schema import FIELDS, dump, norm_amount, norm_items, parse_json

RESAMPLES = 2000
LABELS = {
    "zero-shot": "Zero-shot VLM",
    "ocr-llm": "OCR + LLM",
    "ft-200": "Fine-tuned (200)",
    "ft-800": "Fine-tuned (800)",
}
METRICS = {
    "valid_json": "Valid JSON",
    "total": "Total",
    "subtotal": "Subtotal",
    "tax": "Tax",
    "all_fields": "All 3 fields",
    "item_f1": "Line-item F1",
}
# per-receipt columns: valid_json, total, subtotal, tax, all_fields, tp, n_pred, n_gold


def score(raw, gold):
    pred = parse_json(raw)
    if pred is None:  # invalid JSON scores zero everywhere, also where the field is absent
        return [0, 0, 0, 0, 0, 0, 0, len(norm_items(gold))]
    # a field that is not on the receipt must be predicted as null
    ok = [int(norm_amount(pred.get(f)) == norm_amount(gold[f])) for f in FIELDS]
    p, g = Counter(norm_items(pred)), Counter(norm_items(gold))
    return [1, *ok, int(all(ok)), sum((p & g).values()), sum(p.values()), sum(g.values())]


def aggregate(rows):
    """rows: (..., receipts, 8) -> (..., 6 metrics). Line-item F1 is micro-averaged."""
    means = rows[..., :5].mean(axis=-2)
    tp, n_pred, n_gold = (rows[..., k].sum(axis=-1) for k in (5, 6, 7))
    f1 = 2 * tp / np.maximum(n_pred + n_gold, 1)
    return np.concatenate([means, f1[..., None]], axis=-1)


def interval(samples):
    return [round(float(x), 4) for x in np.percentile(samples, [2.5, 97.5], axis=0)]


def summarise(scores):
    """Point estimates, bootstrap CIs and paired differences vs zero-shot."""
    n = len(next(iter(scores.values())))
    # the same resampled receipts are used for every system, which makes differences paired
    idx = np.random.default_rng(SEED).integers(0, n, size=(RESAMPLES, n))
    point = {s: aggregate(a) for s, a in scores.items()}
    boot = {s: aggregate(a[idx]) for s, a in scores.items()}
    out = {}
    for s in scores:
        out[s] = {}
        for k, m in enumerate(METRICS):
            out[s][m] = {"value": round(float(point[s][k]), 4), "ci95": interval(boot[s][:, k])}
            if s != "zero-shot":
                out[s][m]["diff_vs_zero_shot"] = {
                    "value": round(float(point[s][k] - point["zero-shot"][k]), 4),
                    "ci95": interval(boot[s][:, k] - boot["zero-shot"][:, k]),
                }
    gain = boot["ft-800"] - boot["ft-200"]
    scaling = {
        m: {"value": round(float(point["ft-800"][k] - point["ft-200"][k]), 4), "ci95": interval(gain[:, k])}
        for k, m in enumerate(METRICS)
    }
    return out, scaling


def ocr_llm_total_errors(gold, preds, scores):
    """Why OCR + LLM gets totals wrong: did OCR miss the total, or did the LLM pick another amount?"""
    raw = load_dataset(DATASET, split="test")["ground_truth"]
    out = {"wrong_totals": 0, "right_total_was_in_ocr_text": 0, "returned_the_amount_paid": 0}
    for i, g in enumerate(gold):
        total = norm_amount(g["total"])
        if total is None or scores["ocr-llm"][i, 1]:
            continue
        paid = json.loads(raw[i])["gt_parse"]["total"]
        paid = {norm_amount(paid.get(k)) for k in ("cashprice", "creditcardprice", "emoneyprice")} - {None}
        answer = parse_json(preds["ocr-llm"][i]["raw"]) or {}
        out["wrong_totals"] += 1
        out["right_total_was_in_ocr_text"] += total in map(norm_amount, preds["ocr-llm"][i]["ocr_text"].split())
        out["returned_the_amount_paid"] += norm_amount(answer.get("total")) in paid
    return out


def pct(x):
    return f"{100 * x:.1f}"


def cell(d, sign=False):
    lo, hi = d["ci95"]
    if sign:
        return f"{100 * d['value']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"{pct(d['value'])} [{pct(lo)}, {pct(hi)}]"


def table(head, rows):
    return "\n".join(["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]])


def render(res):
    names = list(METRICS.values())
    err = res["ocr_llm_total_errors"]
    systems = res["systems"]
    main_rows = [
        [LABELS[s], *(cell(systems[s][m]) for m in METRICS), f"{systems[s]['mean_latency_s']:.1f}"] for s in systems
    ]
    diff_rows = [
        [LABELS[s], *(cell(systems[s][m]["diff_vs_zero_shot"], True) for m in METRICS)]
        for s in systems
        if s != "zero-shot"
    ]
    scaling = [["800 vs 200", *(cell(res["scaling_800_vs_200"][m], True) for m in METRICS)]]
    present_rows = [
        [LABELS[s], *(f"{systems[s]['correct_when_present'][f]}/{res['gold_present'][f]}" for f in FIELDS)]
        for s in systems
    ]
    absent = {f: res["test_receipts"] - res["gold_present"][f] for f in FIELDS}
    absent_rows = [
        [LABELS[s], *(f"{systems[s]['correct_when_absent'][f]}/{absent[f]}" for f in FIELDS)] for s in systems
    ]
    train_rows = [
        [str(t["train_receipts"]), t["base_model"], str(t["optimizer_updates"]), str(t["training_minutes"]),
         str(t["peak_gpu_memory_allocated_gb"]), str(t["peak_gpu_memory_reserved_gb"])]
        for t in res["training"].values()
    ]
    return "\n\n".join([
        "# Results",
        f"{res['test_receipts']} CORD-v2 test receipts. Values are percentages with 95% bootstrap confidence "
        f"intervals ({RESAMPLES} resamples, seed {SEED}). Generated by `python -m src.evaluate`.",
        "## Main table",
        table(["System", *names, "Latency (s)"], main_rows),
        "A field that is not on the receipt counts as correct only if the system returns null. "
        "Invalid JSON scores zero on every metric. OCR + LLM uses Ollama's JSON-schema mode, "
        "which forces valid JSON unless the output is cut off.",
        "## Paired difference vs zero-shot (percentage points)",
        table(["System", *names], diff_rows),
        "## Data scaling: 800 vs 200 training receipts (percentage points)",
        table(["Comparison", *names], scaling),
        "## Correct values on receipts where the field is present",
        table(["System", "Total", "Subtotal", "Tax"], present_rows),
        "## Correct nulls on receipts where the field is absent",
        table(["System", "Total", "Subtotal", "Tax"], absent_rows),
        "## Why OCR + LLM gets totals wrong",
        f"Of {err['wrong_totals']} wrong totals on receipts that have one, the right total was in the OCR text "
        f"{err['right_total_was_in_ocr_text']} times, and the LLM returned the amount paid instead of the total "
        f"{err['returned_the_amount_paid']} times.",
        "## Training",
        table(["Receipts", "Base model", "Updates", "Minutes", "Peak allocated (GiB)", "Peak reserved (GiB)"], train_rows),
        "Allocated is what the tensors needed. Reserved also counts PyTorch's cache; where it is above the "
        "card's 4 GiB, Windows placed the rest in shared system memory.",
    ]) + "\n"


def render_examples(gold, preds, scores):
    """Receipts picked by rule: the first ones where ft-800 has all fields right, and wrong."""
    ok = scores["ft-800"][:, 4]
    picks = [*np.flatnonzero(ok == 1)[:2], *np.flatnonzero(ok == 0)[:2]]
    parts = ["# Example predictions", "The first two test receipts where the 800-receipt model gets all three "
             "key fields right, then the first two where it does not. Raw model output, shortened to 700 characters."]
    for i in picks:
        parts += [f"## Test receipt {i}", f"**Ground truth**\n\n```json\n{dump(gold[i])}\n```"]
        for s in SYSTEMS:
            raw = preds[s][i]["raw"]
            raw = raw if len(raw) <= 700 else raw[:700] + " [...]"
            parts.append(f"**{LABELS[s]}**\n\n````\n{raw}\n````")
    return "\n\n".join(parts) + "\n"


def main():
    gold = [json.loads(t) for t in load_split("test")["target"]]
    preds, scores = {}, {}
    for s in SYSTEMS:
        preds[s] = {r["index"]: r for r in read_jsonl(DATA_DIR / "predictions" / f"{s}.jsonl")}
        missing = [i for i in range(len(gold)) if i not in preds[s]]
        if missing:
            raise SystemExit(f"{s}: {len(missing)} predictions missing, run: python -m src.predict --system {s}")
        scores[s] = np.array([score(preds[s][i]["raw"], g) for i, g in enumerate(gold)], dtype=float)

    systems, scaling = summarise(scores)
    has = {f: np.array([norm_amount(g[f]) is not None for g in gold]) for f in FIELDS}
    for s in SYSTEMS:
        systems[s]["mean_latency_s"] = round(float(np.mean([preds[s][i]["latency_s"] for i in range(len(gold))])), 2)
        systems[s]["correct_when_present"] = {
            f: int(scores[s][has[f], 1 + k].sum()) for k, f in enumerate(FIELDS)
        }
        systems[s]["correct_when_absent"] = {
            f: int(scores[s][~has[f], 1 + k].sum()) for k, f in enumerate(FIELDS)
        }
    res = {
        "test_receipts": len(gold),
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED},
        "gold_present": {f: int(has[f].sum()) for f in FIELDS},
        "gold_items": sum(len(g["items"]) for g in gold),
        "systems": systems,
        "ocr_llm_total_errors": ocr_llm_total_errors(gold, preds, scores),
        "scaling_800_vs_200": scaling,
        "training": {
            n: json.loads((DATA_DIR / f"training_{n}.json").read_text(encoding="utf-8")) for n in ("200", "800")
        },
    }
    (DATA_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (DATA_DIR / "results.md").write_text(render(res), encoding="utf-8")
    (DATA_DIR / "examples.md").write_text(render_examples(gold, preds, scores), encoding="utf-8")
    print(render(res))


if __name__ == "__main__":
    main()
