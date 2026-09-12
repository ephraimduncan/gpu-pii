"""Run the fixed development benchmark and write its browser parity corpus."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.data import find_split_leaks
from training.evaluate import baseline, infer_records, load_records, score
from training.model import LABELS, Model

CONFIG = Path("evaluation/benchmark.json")
CHECKPOINT = Path("artifacts/model.pt")
MANIFEST = Path("public/model.json")
MODEL = Path("public/model.bin")
OUTPUT = Path("runs/benchmark")
DATASETS = {
    "train": Path("data/train.jsonl"),
    "validation": Path("data/validation.jsonl"),
    "challenges": Path("evaluation/challenges.jsonl"),
}
SOURCES = {
    "train": {"nemotron-pii/train", "generated/train"},
    "validation": {"nemotron-pii/train", "generated/validation"},
    "challenges": {"agent-authored-not-human-reviewed"},
}
TARGETS = {
    "unfamiliar_f1_pct",
    "train_f1_pct",
    "download_bytes",
    "warm_32768_p95_ms",
    "startup_median_ms",
}
SEED = 1729


def main() -> None:
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    hashes = check_config(config)

    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)

    records = {
        name: checked_records(path, SOURCES[name])
        for name, path in DATASETS.items()
    }
    leaks = find_split_leaks(records)
    if leaks:
        raise ValueError(f"train/held-out text or family overlap: {leaks[:3]}")

    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("state_dict"), dict):
        raise ValueError(f"{CHECKPOINT} has no state_dict")
    model = Model()
    model.load_state_dict(saved["state_dict"])
    model.eval()

    model_sha = check_export(model)
    checkpoint_sha = sha256(CHECKPOINT)
    sets: dict[str, Any] = {}
    metrics: dict[str, int | float] = {}

    train_predictions = infer_records(model, records["train"], "cpu")
    add_set(sets, metrics, "train", records["train"], train_predictions, baselines=False)

    validation = records["validation"]
    validation_predictions = infer_records(model, validation, "cpu")
    pairs = list(zip(validation, validation_predictions, strict=True))
    public = [pair for pair in pairs if pair[0]["source"] == "nemotron-pii/train"]
    generated = [pair for pair in pairs if pair[0]["source"] == "generated/validation"]
    if not public or not generated:
        raise ValueError("validation must contain nonempty public and generated groups")

    for name, group in (("validation_public", public), ("validation_generated", generated)):
        group_records, predictions = map(list, zip(*group, strict=True))
        add_set(sets, metrics, name, group_records, predictions, baselines=True)

    challenge_predictions = infer_records(model, records["challenges"], "cpu")
    add_set(sets, metrics, "challenges", records["challenges"], challenge_predictions, baselines=True)

    metrics["train_f1_pct"] = min(metrics["train_micro_f1_pct"], metrics["train_macro_f1_pct"])
    metrics["unfamiliar_f1_pct"] = min(
        metrics[f"{name}_{kind}_f1_pct"]
        for name in ("validation_public", "validation_generated", "challenges")
        for kind in ("micro", "macro")
    )

    cases = browser_cases(validation + records["challenges"], validation_predictions + challenge_predictions)

    report = {
        "metrics": metrics,
        "sets": sets,
        "checkpoint_sha256": checkpoint_sha,
        "model_sha256": model_sha,
        "workload_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "dataset_sha256": hashes,
        "seed": SEED,
        "torch_cpu_threads": torch.get_num_threads(),
        "caveats": {
            "masked_regions": "Scores exclude gold spans and predictions that overlap source ignore ranges.",
            "challenges": "Challenge records are agent-authored and have not been human reviewed.",
            "development_reuse": "Validation and challenge records are reused development evaluation, not blind final tests.",
        },
    }
    corpus = {"artifact": model_sha, "cases": cases}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUTPUT / "browser-corpus.json").write_text(json.dumps(corpus, separators=(",", ":")) + "\n")


def check_config(config: Any) -> dict[str, str]:
    if not isinstance(config, dict) or config.get("seed") != SEED:
        raise ValueError(f"{CONFIG} must set seed to {SEED}")
    datasets = config.get("datasets")
    if not isinstance(datasets, dict) or set(datasets) != set(DATASETS):
        raise ValueError(f"{CONFIG} must define exactly {sorted(DATASETS)}")

    actual: dict[str, str] = {}
    for name, path in DATASETS.items():
        entry = datasets[name]
        if not isinstance(entry, dict) or entry.get("path") != str(path):
            raise ValueError(f"{CONFIG} has the wrong {name} path")
        expected = entry.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"{CONFIG} has an invalid {name} sha256")
        actual[name] = sha256(path)
        if actual[name] != expected:
            raise ValueError(f"{path} sha256 mismatch: expected {expected}, got {actual[name]}")

    targets = config.get("targets")
    if not isinstance(targets, dict) or set(targets) != TARGETS or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) for value in targets.values()
    ):
        raise ValueError(f"{CONFIG} has invalid targets")
    return actual


def checked_records(path: Path, sources: set[str]) -> list[dict[str, Any]]:
    records = load_records(path)
    if not records:
        raise ValueError(f"{path} is empty")
    found: Counter[str] = Counter()
    for index, record in enumerate(records, 1):
        where = f"{path}:{index}"
        if not isinstance(record, dict):
            raise ValueError(f"{where} is not an object")
        for key in ("id", "source", "text", "group"):
            if not isinstance(record.get(key), str) or not record[key]:
                raise ValueError(f"{where} has an invalid {key}")
        if record["source"] not in sources:
            raise ValueError(f"{where} has unexpected source {record['source']!r}")
        check_group(record, where)
        check_ranges(record.get("spans"), record["text"], where, labels=True)
        check_ranges(record.get("ignore"), record["text"], where, labels=False)
        found[record["source"]] += 1
    missing = sources - found.keys()
    if missing:
        raise ValueError(f"{path} has no records for {sorted(missing)}")
    return records


def check_group(record: dict[str, Any], where: str) -> None:
    source = record["source"]
    group = record["group"]
    if source.startswith("generated/") and not group.startswith(f"generated:{source.removeprefix('generated/')}:"):
        raise ValueError(f"{where} does not preserve its generated group")
    if source == "nemotron-pii/train" and not group.startswith("public:"):
        raise ValueError(f"{where} has an invalid public group")


def check_ranges(value: Any, text: str, where: str, labels: bool) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{where} has invalid {'spans' if labels else 'ignore'}")
    seen: set[tuple[Any, ...]] = set()
    for span in value:
        if not isinstance(span, dict):
            raise ValueError(f"{where} has a non-object range")
        start, end = span.get("start"), span.get("end")
        if any(isinstance(offset, bool) or not isinstance(offset, int) for offset in (start, end)):
            raise ValueError(f"{where} has non-integer offsets")
        if not 0 <= start < end <= len(text):
            raise ValueError(f"{where} has out-of-bounds offsets")
        label = span.get("label") if labels else None
        if labels and label not in LABELS:
            raise ValueError(f"{where} has unknown label {label!r}")
        key = (start, end, label)
        if key in seen:
            raise ValueError(f"{where} has a duplicate range")
        seen.add(key)


def add_set(
    sets: dict[str, Any],
    metric_values: dict[str, int | float],
    name: str,
    records: list[dict[str, Any]],
    predictions: list[list[dict[str, Any]]],
    baselines: bool,
) -> None:
    neural = score(records, predictions)
    result: dict[str, Any] = {
        "sources": dict(sorted(Counter(record["source"] for record in records).items())),
        "groups": len({record["group"] for record in records}),
        "neural": neural,
    }
    if baselines:
        result["regex"] = score(records, [baseline(record["text"]) for record in records])
        result["all_negative"] = score(records, [[] for _ in records])
    sets[name] = result

    micro = neural["micro"]["f1"] * 100
    macro = neural["macro_f1"] * 100
    negatives = neural["negative_only_documents"]
    negative_fp = neural["negative_documents_with_false_positives"] * 100 / negatives if negatives else 0.0
    metric_values[f"{name}_documents"] = neural["documents"]
    metric_values[f"{name}_micro_f1_pct"] = micro
    metric_values[f"{name}_macro_f1_pct"] = macro
    metric_values[f"{name}_negative_false_positive_pct"] = negative_fp
    print(json.dumps({"set": name, "documents": neural["documents"], "micro_f1_pct": micro,
                      "macro_f1_pct": macro, "negative_false_positive_pct": negative_fp}), flush=True)


def browser_cases(
    records: list[dict[str, Any]], predictions: list[list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    cases = []
    for record, spans in zip(records, predictions, strict=True):
        offsets = [0]
        for char in record["text"]:
            offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
        cases.append({
            "text": record["text"],
            "spans": [{"start": offsets[span["start"]], "end": offsets[span["end"]], "label": span["label"]}
                      for span in spans],
        })
    return cases


def check_export(model: Model) -> str:
    manifest = json.loads(MANIFEST.read_bytes())
    tensors = [model.embedding.weight]
    for conv in model.convs:
        tensors.extend((conv.weight, conv.bias))
    tensors.extend((model.classifier.weight, model.classifier.bias))
    if any(tensor.dtype != torch.float32 for tensor in tensors):
        raise ValueError("checkpoint is not the unchanged FP32 model")
    exported = b"".join(tensor.detach().numpy().astype("<f4", copy=False).tobytes() for tensor in tensors)
    binary = MODEL.read_bytes()
    if exported != binary:
        raise ValueError(f"{MODEL} does not match checkpoint export weights")
    digest = hashlib.sha256(binary).hexdigest()
    if manifest.get("format") != 1 or manifest.get("byteLength") != len(binary) or manifest.get("sha256") != digest:
        raise ValueError(f"{MANIFEST} does not describe {MODEL}")
    return digest


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
