"""Exact entity scores on eligible regions, with explicit error counts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from training.model import CLASSES, FEATURES, LABELS, WIDTH, Model, decode, prepare, viterbi, windows


def load_records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


@torch.inference_mode()
def infer_records(model, records, device, batch_size=64, use_crf=True):
    model.eval()
    prepared = [prepare(record["text"]) for record in records]
    results = [np.empty((len(ranges), CLASSES), dtype=np.float32) for _, ranges in prepared]
    parts = [
        (i, part, begin, end, start)
        for i, (features, _) in enumerate(prepared)
        for part, begin, end, start in windows(features)
    ]
    parts.sort(key=lambda part: len(part[1]))
    for offset in range(0, len(parts), batch_size):
        batch = parts[offset:offset + batch_size]
        length = max(len(part[1]) for part in batch)
        x = np.zeros((len(batch), length, FEATURES), dtype=np.int64)
        lengths = []
        for row, (_, features, _, _, _) in enumerate(batch):
            x[row, :len(features)] = features
            lengths.append(len(features))
        logits = model(torch.from_numpy(x).to(device), torch.tensor(lengths, device=device))
        values = logits.cpu().numpy()
        for row, (i, _, begin, end, start) in enumerate(batch):
            results[i][start:start + end - begin] = values[row, begin:end]
    if use_crf:
        crf_start = model.crf_start.detach().cpu().numpy()
        crf_trans = model.crf_trans.detach().cpu().numpy()
        crf_end = model.crf_end.detach().cpu().numpy()
    else:
        crf_start = crf_trans = crf_end = None
    return [
        decode(ranges, viterbi(logits, crf_start, crf_trans, crf_end))
        for (_, ranges), logits in zip(prepared, results)
    ]


def eligible(span, record):
    return not any(
        span["start"] < region["end"] and span["end"] > region["start"]
        for region in record.get("ignore", [])
    )


def score(records, predictions):
    counts = {label: Counter() for label in LABELS}
    errors = []
    negative_docs = negative_fp_docs = ignored_predictions = 0
    for record, predicted in zip(records, predictions, strict=True):
        gold = [s for s in record["spans"] if eligible(s, record)]
        pred = [s for s in predicted if eligible(s, record)]
        ignored_predictions += len(predicted) - len(pred)
        gs = {(s["start"], s["end"], s["label"]) for s in gold}
        ps = {(s["start"], s["end"], s["label"]) for s in pred}
        if not gold:
            negative_docs += 1
            negative_fp_docs += bool(pred)
        for label in LABELS:
            g = {s for s in gs if s[2] == label}
            p = {s for s in ps if s[2] == label}
            counts[label].update(gold=len(g), predicted=len(p), tp=len(g & p), fp=len(p - g), fn=len(g - p))
            counts[label]["boundary_errors"] += sum(
                any(a < ge and b > ga and (a, b) != (ga, ge) for ga, ge, _ in g)
                for a, b, _ in p - g
            )
            counts[label]["missed_no_overlap"] += sum(
                not any(a < pe and b > pa for pa, pe, _ in ps)
                for a, b, _ in g - p
            )
        if len(errors) < 40 and gs != ps:
            errors.append({
                "id": record["id"],
                "text": record["text"],
                "missed": [list(s) for s in sorted(gs - ps)],
                "false_positive": [list(s) for s in sorted(ps - gs)],
            })
    categories = {label: metrics(c) for label, c in counts.items()}
    totals = Counter()
    for c in counts.values():
        totals.update(c)
    return {
        "documents": len(records),
        "categories": categories,
        "micro": metrics(totals),
        "macro_f1": sum(v["f1"] for v in categories.values()) / len(LABELS),
        "negative_only_documents": negative_docs,
        "negative_documents_with_false_positives": negative_fp_docs,
        "ignored_predictions": ignored_predictions,
        "errors": errors,
    }


def metrics(c):
    precision = c["tp"] / max(1, c["tp"] + c["fp"])
    recall = c["tp"] / max(1, c["tp"] + c["fn"])
    return {
        **dict(c),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def load_checkpoint_model(checkpoint_path: str, device: str) -> tuple[Model, dict]:
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    width = int(saved.get("width", WIDTH))
    model = Model(width=width, dropout=0.0).to(device)
    model.load_state_dict(saved["state_dict"])
    model.quantized = bool(saved.get("quantized", True))
    return model, saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--files", nargs="+", default=["data/test-public.jsonl", "data/test-generated.jsonl", "public/challenges.jsonl"])
    parser.add_argument("--output", default="reports/quality.json")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    model, saved = load_checkpoint_model(args.checkpoint, args.device)
    report = {
        "checkpoint": args.checkpoint,
        "epoch": saved["epoch"],
        "width": model.width,
        "quantized": model.quantized,
        "selection": "validation macro exact entity F1",
        "sets": {},
    }
    for path in args.files:
        records = load_records(path)
        result = {"neural": score(records, infer_records(model, records, args.device))}
        report["sets"][path] = result
        print(json.dumps({"file": path, "neural": result["neural"]["micro"], "macro_f1": result["neural"]["macro_f1"]}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
