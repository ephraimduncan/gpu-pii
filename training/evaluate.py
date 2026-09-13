"""Exact entity scores on eligible regions, with explicit error counts."""
import argparse
import ipaddress
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from training.model import LABELS, Model, decode, prepare, viterbi, windows


def load_records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


@torch.inference_mode()
def infer_records(model, records, device, batch_size=64):
    model.eval()
    prepared = [prepare(record["text"]) for record in records]
    results = [np.empty((len(ranges), 17), dtype=np.float32) for _, ranges in prepared]
    parts = [(i, part, begin, end, start) for i, (features, _) in enumerate(prepared)
             for part, begin, end, start in windows(features)]
    parts.sort(key=lambda part: len(part[1]))
    for offset in range(0, len(parts), batch_size):
        batch = parts[offset:offset + batch_size]
        length = max(len(part[1]) for part in batch)
        x = np.zeros((len(batch), length, 6), dtype=np.int64)
        lengths = []
        for row, (_, features, _, _, _) in enumerate(batch):
            x[row, :len(features)] = features
            lengths.append(len(features))
        logits = model(torch.from_numpy(x).to(device), torch.tensor(lengths, device=device))
        values = logits.cpu().numpy()
        for row, (i, _, begin, end, start) in enumerate(batch):
            results[i][start:start + end - begin] = values[row, begin:end]
    return [decode(ranges, viterbi(logits)) for (_, ranges), logits in zip(prepared, results)]


def eligible(span, record):
    return not any(span["start"] < region["end"] and span["end"] > region["start"]
                   for region in record.get("ignore", []))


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
            counts[label]["boundary_errors"] += sum(any(a < ge and b > ga and (a, b) != (ga, ge)
                                                       for ga, ge, _ in g) for a, b, _ in p - g)
            counts[label]["missed_no_overlap"] += sum(not any(a < pe and b > pa for pa, pe, _ in ps)
                                                         for a, b, _ in g - p)
        if len(errors) < 40 and gs != ps:
            errors.append({"id": record["id"], "text": record["text"],
                           "missed": [list(s) for s in sorted(gs - ps)], "false_positive": [list(s) for s in sorted(ps - gs)]})
    categories = {label: metrics(c) for label, c in counts.items()}
    totals = Counter()
    for c in counts.values():
        totals.update(c)
    return {"documents": len(records), "categories": categories, "micro": metrics(totals),
            "macro_f1": sum(v["f1"] for v in categories.values()) / len(LABELS),
            "negative_only_documents": negative_docs, "negative_documents_with_false_positives": negative_fp_docs,
            "ignored_predictions": ignored_predictions, "errors": errors}


def metrics(c):
    precision = c["tp"] / max(1, c["tp"] + c["fp"])
    recall = c["tp"] / max(1, c["tp"] + c["fn"])
    return {**dict(c), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


# This baseline is not part of browser inference. It measures identifier-shape detection.
PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+\-]+(?:@|\s+(?:\[at\]|at)\s+)(?:[A-Za-z0-9\-]+(?:\.|\s+(?:\[dot\]|dot)\s+))+[A-Za-z]{2,}\b",
    "PHONE": r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?:\s*(?:ext\.?|extension|x)\s*\d{1,6})?(?!\d)",
    "US_SSN": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "PAYMENT_CARD": r"(?<!\d)(?:\d{4}[ -]){3}\d{4}(?!\d)|(?<!\d)\d{13,19}(?!\d)",
    "IP_ADDRESS": r"(?<![\w:])(?:\d{1,3}\.){3}\d{1,3}(?!\w)|(?<![\w:])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?![\w:])",
    "DATE_OF_BIRTH": r"(?i)(?<=DOB: )\d{4}-\d{2}-\d{2}|(?<=born on )\d{4}-\d{2}-\d{2}",
}


def baseline(text):
    spans = []
    for label, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            if label == "IP_ADDRESS":
                try:
                    ipaddress.ip_address(match.group())
                except ValueError:
                    continue
            spans.append({"start": match.start(), "end": match.end(), "label": label})
    return sorted(spans, key=lambda span: (span["start"], span["end"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--files", nargs="+", default=["data/test-public.jsonl", "data/test-generated.jsonl", "evaluation/challenges.jsonl"])
    parser.add_argument("--output", default="reports/quality.json")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Model().to(args.device)
    model.load_state_dict(saved["state_dict"])
    report = {"checkpoint": args.checkpoint, "epoch": saved["epoch"], "selection": "validation macro exact entity F1", "sets": {}}
    for path in args.files:
        records = load_records(path)
        result = {"neural": score(records, infer_records(model, records, args.device)),
                  "regex": score(records, [baseline(r["text"]) for r in records]),
                  "all_negative": score(records, [[] for _ in records])}
        report["sets"][path] = result
        print(json.dumps({"file": path, "neural": result["neural"]["micro"], "macro_f1": result["neural"]["macro_f1"]}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
