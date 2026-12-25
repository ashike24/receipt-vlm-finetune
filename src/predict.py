"""Run one system on the CORD-v2 test split, saving each prediction as it finishes.

python -m src.predict --system zero-shot|ocr-llm|ft-200|ft-800 [--limit N]
Re-running continues after the last saved receipt.
"""
import argparse
import json
import time
from pathlib import Path

from src.data import DATA_DIR, load_split

SYSTEMS = ("zero-shot", "ocr-llm", "ft-200", "ft-800")
ADAPTERS = Path(__file__).resolve().parent.parent / "adapters"


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by an interrupted run is predicted again
    return rows


def build(system):
    if system == "ocr-llm":
        from src.ocr_llm import OcrLlm

        pipeline = OcrLlm()

        def run(image):
            raw, text = pipeline.extract(image)
            return {"raw": raw, "ocr_text": text}
    else:
        from src.vlm import extract, load_model, load_processor

        adapter = None if system == "zero-shot" else ADAPTERS / system
        model, processor = load_model(adapter).eval(), load_processor()

        def run(image):
            return {"raw": extract(model, processor, image)}
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    test = load_split("test")
    path = DATA_DIR / "predictions" / f"{args.system}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = {r["index"] for r in rows}
    todo = [i for i in range(min(args.limit or len(test), len(test))) if i not in done]
    print(f"{args.system}: {len(done)} saved, {len(todo)} to do", flush=True)
    if not todo:
        return

    run = build(args.system)
    run(test[todo[0]]["image"])  # warm-up, so model loading is not counted as latency
    with path.open("a", encoding="utf-8") as f:
        for n, i in enumerate(todo, 1):
            image = test[i]["image"]
            start = time.perf_counter()
            out = run(image)
            row = {"index": i, "latency_s": round(time.perf_counter() - start, 3), **out}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"{n}/{len(todo)}  last {row['latency_s']}s", flush=True)


if __name__ == "__main__":
    main()
