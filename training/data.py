from __future__ import annotations

import argparse
import ast
import ipaddress
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.generate import DEFAULT_SEEDS, generate_split

REPOSITORY = "nvidia/Nemotron-PII"
REVISION = "b70ffaf5ff39e079776134c5bf4381f00a9fd1ed"
FILES = {
    "train": {
        "name": "data/train-00000-of-00001.parquet",
        "sha256": "9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece",
        "size": 156_334_329,
    },
    "test": {
        "name": "data/test-00000-of-00001.parquet",
        "sha256": "1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247",
        "size": 150_968_398,
    },
}

_NAME_LABELS = {"first_name", "last_name"}
_ADDRESS_PARTS = {"city", "state", "country", "county", "postcode"}
_DIRECT_LABELS = {
    "email": "EMAIL",
    "phone_number": "PHONE",
    "date_of_birth": "DATE_OF_BIRTH",
    "ssn": "US_SSN",
    "credit_debit_card": "PAYMENT_CARD",
    "ipv4": "IP_ADDRESS",
    "ipv6": "IP_ADDRESS",
}
_TARGET_SOURCE_LABELS = _NAME_LABELS | {"street_address", *_DIRECT_LABELS}
_NAME_GAP = re.compile(r"[ \t'’-]+\Z")
_ADDRESS_GAP = re.compile(r"[\s,]+\Z")
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,63}(?![\w.-])")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_IP = re.compile(r"(?<![0-9A-Fa-f:.])(?:[0-9A-Fa-f]*:[0-9A-Fa-f:.]+|\d{1,3}(?:\.\d{1,3}){3})(?![0-9A-Fa-f:.])")
_POSTAL_TAIL = re.compile(
    r"(?P<tail>(?:[ \t]*,|[ \t]*\r?\n)[ \t]*"
    r"(?:[A-Z][A-Za-z.' -]{1,50},[ \t]*)?"
    r"(?:[A-Z]{2}[ \t]+)?\d{5}(?:-\d{4})?)"
)
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")
_REQUIRED_COLUMNS = {"uid", "text", "spans", "text_tagged"}


class RowError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Reconstructed:
    start: int
    end: int
    label: str
    text: str
    reported_start: int
    reported_end: int


@dataclass(frozen=True)
class Converted:
    record: dict[str, Any]
    numeric_mismatches: int


def reconstruct_annotations(row: dict[str, Any]) -> tuple[list[Reconstructed], int]:
    """Rebuild source spans from inline markup and reject a non-exact result."""
    text = row.get("text")
    tagged = row.get("text_tagged")
    if not isinstance(text, str) or not isinstance(tagged, str):
        raise RowError("invalid_text", "text and text_tagged must be strings")
    source = _parse_spans(row.get("spans"))
    if not source:
        if text != tagged:
            raise RowError("stripped_text_mismatch", "markup exists without source spans")
        return [], 0

    solutions: list[list[Reconstructed]] = []

    def walk(index: int, tag_pos: int, text_pos: int, found: list[Reconstructed]) -> None:
        if len(solutions) > 1:
            return
        if index == len(source):
            suffix = tagged[tag_pos:]
            if text_pos + len(suffix) == len(text) and text.startswith(suffix, text_pos):
                solutions.append(found.copy())
            return

        item = source[index]
        marker = f"[{item['text']}]" + item["label"]
        marker_pos = tagged.find(marker, tag_pos)
        while marker_pos >= 0:
            prefix = tagged[tag_pos:marker_pos]
            entity_start = text_pos + len(prefix)
            if text.startswith(prefix, text_pos) and text.startswith(item["text"], entity_start):
                found.append(
                    Reconstructed(
                        start=entity_start,
                        end=entity_start + len(item["text"]),
                        label=item["label"],
                        text=item["text"],
                        reported_start=item["start"],
                        reported_end=item["end"],
                    )
                )
                walk(index + 1, marker_pos + len(marker), entity_start + len(item["text"]), found)
                found.pop()
            marker_pos = tagged.find(marker, marker_pos + 1)

    walk(0, 0, 0, [])
    if not solutions:
        missing = any(f"[{item['text']}]" + item["label"] not in tagged for item in source)
        reason = "marker_not_found" if missing else "stripped_text_mismatch"
        raise RowError(reason, "inline markup does not reconstruct text exactly")
    if len(solutions) != 1:
        raise RowError("ambiguous_markup", "inline markup has more than one exact reconstruction")

    spans = solutions[0]
    mismatches = sum(
        span.reported_start != span.start
        or span.reported_end != span.end
        or text[span.reported_start : span.reported_end] != span.text
        for span in spans
    )
    return spans, mismatches


def convert_public_row(row: dict[str, Any], source: str) -> Converted:
    annotations, mismatches = reconstruct_annotations(row)
    text = row["text"]
    spans, ignore = _map_annotations(text, annotations)
    uid = row.get("uid")
    if not isinstance(uid, str) or not uid:
        raise RowError("invalid_uid", "uid must be a nonempty string")
    family = _public_family(text, annotations)
    record = {
        "id": f"nemotron-{source}-{uid}",
        "source": f"nemotron-pii/{source}",
        "text": text,
        "spans": spans,
        "ignore": ignore,
        "group": f"public:{family}",
    }
    return Converted(record, mismatches)


def split_public_records(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    train_count: int,
    validation_count: int,
    test_count: int,
    seed: int,
    include_remaining_train: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Assign complete public template families without split leakage."""
    for count in (train_count, validation_count, test_count):
        if count < 0:
            raise ValueError("split counts must not be negative")

    groups = _group_records(train_rows, seed)
    used_groups: set[str] = set()
    used_texts: set[str] = set()
    selected_train = _take_groups(groups, train_count, used_groups, used_texts)
    selected_validation = _take_groups(groups, validation_count, used_groups, used_texts)

    audit = Counter()
    eligible_test: list[dict[str, Any]] = []
    for record in sorted(test_rows, key=lambda item: _rank(seed, item["id"])):
        digest = _text_digest(record["text"])
        if record["group"] in used_groups:
            audit["test_family_overlap"] += 1
        elif digest in used_texts:
            audit["test_exact_duplicate"] += 1
        else:
            eligible_test.append(record)
    selected_test = _take_groups(_group_records(eligible_test, seed + 1), test_count, used_groups, used_texts)

    if include_remaining_train:
        extra_train = _take_groups(groups, len(train_rows) - len(selected_train), used_groups, used_texts)
        selected_train.extend(extra_train)

    audit.update(
        {
            "official_train_candidates": len(train_rows),
            "official_train_exact_duplicate_rows": len(train_rows)
            - len({_text_digest(record["text"]) for record in train_rows}),
            "official_train_not_selected": len(train_rows) - len(selected_train) - len(selected_validation),
            "official_test_candidates": len(test_rows),
            "official_test_exact_duplicate_rows": len(test_rows)
            - len({_text_digest(record["text"]) for record in test_rows}),
            "official_test_not_selected": len(test_rows) - len(selected_test),
            "selected_train": len(selected_train),
            "selected_validation": len(selected_validation),
            "selected_test": len(selected_test),
        }
    )

    counts = (len(selected_validation), len(selected_test))
    wanted = (validation_count, test_count)
    if counts != wanted or len(selected_train) < train_count:
        raise RuntimeError(f"not enough leakage-free public records: wanted >= {train_count}, {wanted}, found {len(selected_train)}, {counts}")
    return {
        "train": selected_train,
        "validation": selected_validation,
        "test": selected_test,
    }, dict(audit)


def find_split_leaks(splits: dict[str, list[dict[str, Any]]]) -> list[str]:
    owners: dict[tuple[str, str], str] = {}
    leaks: list[str] = []
    for split, records in splits.items():
        for record in records:
            for kind, value in (("text", _text_digest(record["text"])), ("group", record["group"])):
                key = (kind, value)
                prior = owners.get(key)
                if prior is not None and prior != split:
                    leaks.append(f"{kind}:{value}:{prior}:{split}")
                else:
                    owners[key] = split
    return leaks


def download_sources(raw_dir: Path) -> dict[str, dict[str, Any]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict[str, Any]] = {}
    for split, spec in FILES.items():
        destination = raw_dir / f"{split}.parquet"
        method = _download(split, destination)
        digest = _sha256_file(destination)
        if digest != spec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {destination}: {digest}")
        report[split] = {
            "path": str(destination),
            "source_file": spec["name"],
            "bytes": destination.stat().st_size,
            "sha256": digest,
            "download_method": method,
        }
    return report


def build(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir / "raw" / "nemotron-pii"
    downloads = download_sources(raw_dir)

    public_audit: dict[str, Any] = {}
    public: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "test"):
        records, audit = _read_public(raw_dir / f"{split}.parquet", split)
        public[split] = records
        public_audit[split] = audit

    public_splits, selection_audit = split_public_records(
        public["train"],
        public["test"],
        args.public_train,
        args.public_validation,
        args.public_test,
        args.seed,
    )
    generated = {
        "train": generate_split("train", args.generated_train, args.generated_train_seed),
        "validation": generate_split("validation", args.generated_validation, args.generated_validation_seed),
        "test": generate_split("test", args.generated_test, args.generated_test_seed),
    }
    output_splits = {
        "train": _stable_mix(public_splits["train"] + generated["train"], args.seed),
        "validation": _stable_mix(public_splits["validation"] + generated["validation"], args.seed + 1),
        "test-public": public_splits["test"],
        "test-generated": generated["test"],
    }
    leaks = find_split_leaks(output_splits)
    if leaks:
        raise RuntimeError(f"split leakage found: {leaks[:3]}")

    data_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {}
    for name, records in output_splits.items():
        path = data_dir / f"{name}.jsonl"
        _write_jsonl(path, records)
        output_paths[name] = str(path)

    report = {
        "dataset": {
            "name": "NVIDIA Nemotron-PII",
            "repository": REPOSITORY,
            "revision": REVISION,
            "license": "CC BY 4.0",
            "urls": {split: _direct_url(spec["name"]) for split, spec in FILES.items()},
            "files": downloads,
            "schema": [
                "uid",
                "domain",
                "document_type",
                "document_description",
                "document_format",
                "locale",
                "text",
                "spans",
                "text_tagged",
            ],
            "schema_caveat": "The parquet spans column is a string representation of a list, not a nested parquet list.",
        },
        "policy": {
            "offsets": "Offsets come only from an exact text_tagged reconstruction. Numeric source offsets are audit data.",
            "mapped_source_labels": {
                "PERSON": sorted(_NAME_LABELS),
                "EMAIL": ["email"],
                "PHONE": ["phone_number"],
                "ADDRESS": ["street_address", *sorted(_ADDRESS_PARTS)],
                "DATE_OF_BIRTH": ["date_of_birth"],
                "US_SSN": ["ssn"],
                "PAYMENT_CARD": ["credit_debit_card"],
                "IP_ADDRESS": ["ipv4", "ipv6"],
            },
            "masking": "Unmapped annotations, uncertain repeated entities, obvious untagged identifiers, and uncertain postal tails are ignore ranges.",
            "unannotated_regions": "Remaining untagged regions act as negatives under the source closed-world assumption. The provenance report states this dataset-quality limit.",
            "split_control": "Official train supplies train and validation. Official test supplies test-public only. Exact text and delexicalized families cannot cross splits.",
        },
        "public_audit": public_audit,
        "selection_audit": selection_audit,
        "generated": {
            "counts": {split: len(records) for split, records in generated.items()},
            "seeds": {
                "train": args.generated_train_seed,
                "validation": args.generated_validation_seed,
                "test": args.generated_test_seed,
            },
            "safe_ranges": "Generated emails use .example domains. SSNs use invalid ranges. IPs use documentation ranges. Cards have invalid checksums.",
        },
        "outputs": {
            name: {
                "path": output_paths[name],
                "records": len(records),
                "labels": dict(sorted(_label_counts(records).items())),
                "sha256": _sha256_file(Path(output_paths[name])),
            }
            for name, records in output_splits.items()
        },
    }
    report_path = data_dir / "provenance.json"
    _write_json(report_path, report)
    report["provenance_path"] = str(report_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the scratch PII training and evaluation data.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--raw-dir")
    parser.add_argument("--public-train", type=int, default=20_000)
    parser.add_argument("--public-validation", type=int, default=1_500)
    parser.add_argument("--public-test", type=int, default=2_000)
    parser.add_argument("--generated-train", type=int, default=16_000)
    parser.add_argument("--generated-validation", type=int, default=1_500)
    parser.add_argument("--generated-test", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--generated-train-seed", type=int, default=DEFAULT_SEEDS["train"])
    parser.add_argument("--generated-validation-seed", type=int, default=DEFAULT_SEEDS["validation"])
    parser.add_argument("--generated-test-seed", type=int, default=DEFAULT_SEEDS["test"])
    args = parser.parse_args(argv)
    report = build(args)
    print(json.dumps({"provenance": report["provenance_path"], "outputs": report["outputs"]}, indent=2))


def _parse_spans(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise RowError("invalid_spans", "spans is not a Python literal") from error
    if not isinstance(value, list):
        raise RowError("invalid_spans", "spans must contain a list")
    parsed: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise RowError("invalid_spans", "each span must be an object")
        if not isinstance(item.get("text"), str) or not item["text"]:
            raise RowError("invalid_spans", "each span must have nonempty text")
        if not isinstance(item.get("label"), str) or not item["label"]:
            raise RowError("invalid_spans", "each span must have a label")
        if not isinstance(item.get("start"), int) or not isinstance(item.get("end"), int):
            raise RowError("invalid_spans", "each span must have integer offsets")
        parsed.append(item)
    return parsed


def _map_annotations(
    text: str, annotations: list[Reconstructed]
) -> tuple[list[dict[str, Any]], list[dict[str, int]]]:
    used: set[int] = set()
    mapped: list[dict[str, Any]] = []

    index = 0
    while index < len(annotations):
        if annotations[index].label not in _NAME_LABELS:
            index += 1
            continue
        end_index = index
        while end_index + 1 < len(annotations):
            current = annotations[end_index]
            following = annotations[end_index + 1]
            gap = text[current.end : following.start]
            if following.label not in _NAME_LABELS or not _NAME_GAP.fullmatch(gap):
                break
            end_index += 1
        used.update(range(index, end_index + 1))
        mapped.append({"start": annotations[index].start, "end": annotations[end_index].end, "label": "PERSON"})
        index = end_index + 1

    for street_index, annotation in enumerate(annotations):
        if annotation.label != "street_address" or street_index in used:
            continue
        first = last = street_index
        while first > 0 and first - 1 not in used and annotations[first - 1].label in _ADDRESS_PARTS:
            gap = text[annotations[first - 1].end : annotations[first].start]
            if not _ADDRESS_GAP.fullmatch(gap):
                break
            first -= 1
        while last + 1 < len(annotations) and last + 1 not in used and annotations[last + 1].label in _ADDRESS_PARTS:
            gap = text[annotations[last].end : annotations[last + 1].start]
            if not _ADDRESS_GAP.fullmatch(gap):
                break
            last += 1
        used.update(range(first, last + 1))
        mapped.append({"start": annotations[first].start, "end": annotations[last].end, "label": "ADDRESS"})

    for annotation_index, annotation in enumerate(annotations):
        if annotation_index in used:
            continue
        label = _DIRECT_LABELS.get(annotation.label)
        if label is None:
            continue
        start, end = _target_bounds(text, annotation)
        used.add(annotation_index)
        mapped.append({"start": start, "end": end, "label": label})

    mapped.sort(key=lambda span: (span["start"], span["end"]))
    if any(left["end"] > right["start"] for left, right in zip(mapped, mapped[1:])):
        raise RowError("mapped_overlap", "mapped target spans overlap")

    ignored = [
        {"start": annotation.start, "end": annotation.end}
        for annotation_index, annotation in enumerate(annotations)
        if annotation_index not in used
    ]
    ignored.extend(_uncertain_ranges(text, annotations))
    return mapped, _merge_ranges(ignored)


def _uncertain_ranges(text: str, annotations: list[Reconstructed]) -> list[dict[str, int]]:
    occupied = [(annotation.start, annotation.end) for annotation in annotations]
    ranges: list[dict[str, int]] = []

    for annotation in annotations:
        if annotation.label not in _TARGET_SOURCE_LABELS:
            continue
        start = text.find(annotation.text)
        while start >= 0:
            end = start + len(annotation.text)
            if not _overlaps(start, end, occupied):
                ranges.append({"start": start, "end": end})
            start = text.find(annotation.text, start + 1)

    for pattern in (_EMAIL, _SSN):
        for match in pattern.finditer(text):
            if not _overlaps(match.start(), match.end(), occupied):
                ranges.append({"start": match.start(), "end": match.end()})

    for match in _IP.finditer(text):
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            continue
        if not _overlaps(match.start(), match.end(), occupied):
            ranges.append({"start": match.start(), "end": match.end()})

    for annotation in annotations:
        if annotation.label != "street_address":
            continue
        match = _POSTAL_TAIL.match(text, annotation.end)
        if match is None:
            continue
        start, end = match.span("tail")
        if not _overlaps(start, end, occupied):
            ranges.append({"start": start, "end": end})
    return ranges


def _overlaps(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start < range_end and end > range_start for range_start, range_end in ranges)


def _target_bounds(text: str, annotation: Reconstructed) -> tuple[int, int]:
    start, end = annotation.start, annotation.end
    value = text[start:end]
    if annotation.label == "ipv6" and value.startswith("[") and "]" in value:
        close = value.index("]")
        start += 1
        end = annotation.start + close
        value = text[start:end]
    slash = value.rfind("/")
    if annotation.label in {"ipv4", "ipv6"} and slash > 0 and value[slash + 1 :].isdigit():
        end = start + slash
        value = text[start:end]
    if annotation.label == "ipv4" and ":" in value:
        address, port = value.rsplit(":", 1)
        if port.isdigit():
            end = start + len(address)
    return start, end


def _merge_ranges(ranges: list[dict[str, int]]) -> list[dict[str, int]]:
    if not ranges:
        return []
    ranges.sort(key=lambda span: (span["start"], span["end"]))
    merged = [ranges[0].copy()]
    for span in ranges[1:]:
        if span["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], span["end"])
        else:
            merged.append(span.copy())
    return merged


def _public_family(text: str, annotations: list[Reconstructed]) -> str:
    parts: list[str] = []
    cursor = 0
    for annotation in annotations:
        parts.append(text[cursor : annotation.start])
        parts.append("<entity>")
        cursor = annotation.end
    parts.append(text[cursor:])
    delexicalized = _SPACE.sub(" ", _DIGITS.sub("0", "".join(parts)).casefold()).strip()
    return hashlib.sha256(delexicalized.encode()).hexdigest()


def _read_public(path: Path, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError("pyarrow is necessary to read Nemotron parquet files") from error

    file = parquet.ParquetFile(path)
    missing = sorted(_REQUIRED_COLUMNS - set(file.schema_arrow.names))
    if missing:
        raise RuntimeError(f"{path} lacks columns: {', '.join(missing)}")

    records: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    source_rows = 0
    mismatch_records = 0
    mismatch_spans = 0
    rows_with_ignore = 0
    ignore_ranges = 0
    ignore_codepoints = 0
    for batch in file.iter_batches(batch_size=512, columns=sorted(_REQUIRED_COLUMNS)):
        for row in batch.to_pylist():
            source_rows += 1
            try:
                converted = convert_public_row(row, split)
            except RowError as error:
                exclusions[error.reason] += 1
                continue
            records.append(converted.record)
            if converted.record["ignore"]:
                rows_with_ignore += 1
                ignore_ranges += len(converted.record["ignore"])
                ignore_codepoints += sum(span["end"] - span["start"] for span in converted.record["ignore"])
            if converted.numeric_mismatches:
                mismatch_records += 1
                mismatch_spans += converted.numeric_mismatches
    return records, {
        "source_rows": source_rows,
        "accepted_rows": len(records),
        "excluded_rows": source_rows - len(records),
        "exclusions": dict(sorted(exclusions.items())),
        "numeric_offset_mismatch_records": mismatch_records,
        "numeric_offset_mismatch_spans": mismatch_spans,
        "rows_with_ignore": rows_with_ignore,
        "ignore_ranges": ignore_ranges,
        "ignore_codepoints": ignore_codepoints,
    }


def _group_records(records: list[dict[str, Any]], seed: int) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    for group in groups.values():
        group.sort(key=lambda item: _rank(seed, item["id"]))
    return sorted(groups.items(), key=lambda item: _rank(seed, item[0]))


def _take_groups(
    groups: list[tuple[str, list[dict[str, Any]]]],
    count: int,
    used_groups: set[str],
    used_texts: set[str],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for group_name, records in groups:
        if len(selected) == count:
            break
        if group_name in used_groups:
            continue
        fresh: list[dict[str, Any]] = []
        group_texts: set[str] = set()
        for record in records:
            digest = _text_digest(record["text"])
            if digest not in used_texts and digest not in group_texts:
                fresh.append(record)
                group_texts.add(digest)
        if not fresh:
            continue
        used_groups.add(group_name)
        for record in fresh[: count - len(selected)]:
            selected.append(record)
            used_texts.add(_text_digest(record["text"]))
    return selected


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _stable_mix(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    return sorted(records, key=lambda item: _rank(seed, item["id"]))


def _label_counts(records: Iterable[dict[str, Any]]) -> Counter[str]:
    return Counter(span["label"] for record in records for span in record["spans"])


def _download(split: str, destination: Path) -> str:
    spec = FILES[split]
    if destination.exists():
        digest = _sha256_file(destination)
        if digest != spec["sha256"]:
            raise RuntimeError(f"existing source has a wrong SHA-256 digest: {destination}")
        return "existing"

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        _download_direct(_direct_url(spec["name"]), destination, spec["sha256"])
        return "direct"
    except Exception as direct_error:
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(
                repo_id=REPOSITORY,
                repo_type="dataset",
                revision=REVISION,
                filename=spec["name"],
            )
            if _sha256_file(Path(cached)) != spec["sha256"]:
                raise RuntimeError("the Hugging Face cache file has a wrong SHA-256 digest")
            _copy_atomic(Path(cached), destination)
            return "hf_hub_download"
        except Exception as fallback_error:
            raise RuntimeError(
                f"download failed for {split}; direct error: {direct_error}; fallback error: {fallback_error}"
            ) from fallback_error


def _direct_url(filename: str) -> str:
    return f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{filename}?download=true"


def _download_direct(url: str, destination: Path, expected_sha256: str) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "gpu-pii-data/1"})
    descriptor, temporary_name = tempfile.mkstemp(prefix=destination.name, suffix=".part", dir=destination.parent)
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "wb") as output, urllib.request.urlopen(request) as response:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(f"downloaded source has a wrong SHA-256 digest: {url}")
        os.replace(temporary_name, destination)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _copy_atomic(source: Path, destination: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=destination.name, suffix=".part", dir=destination.parent)
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary_name)
        os.replace(temporary_name, destination)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, records: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name, suffix=".part", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _write_json(path: Path, value: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name, suffix=".part", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
