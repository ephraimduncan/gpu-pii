"""Emit metrics only after the full model and hardware-browser workload succeeds."""
import hashlib
import json
import math
import platform
from pathlib import Path


root = Path("runs/benchmark")
contract_bytes = Path("evaluation/benchmark.json").read_bytes()
contract = json.loads(contract_bytes)
quality = json.loads((root / "quality.json").read_text())
browser = json.loads((root / "browser.json").read_text())
assets = json.loads(Path("reports/assets.json").read_text())
corpus = json.loads((root / "browser-corpus.json").read_text())
manifest = json.loads(Path("dist/model.json").read_text())
model_hash = hashlib.sha256(Path("dist/model.bin").read_bytes()).hexdigest()
if not (model_hash == manifest["sha256"] == quality["model_sha256"]
        == browser["checks"]["artifact"] == corpus["artifact"] == browser["corpusParity"]["artifact"]):
    raise RuntimeError("Quality, browser, and download artifacts differ")
if quality["workload_sha256"] != hashlib.sha256(contract_bytes).hexdigest():
    raise RuntimeError("Benchmark contract changed during measurement")
if not browser["corpusParity"]["matched"] or browser["corpusParity"]["documents"] != len(corpus["cases"]):
    raise RuntimeError("Browser corpus parity is incomplete")
if browser["checks"]["runtime"]["adapter"]["fallback"] is not False or not browser["offline"]["fetchBlocked"]:
    raise RuntimeError("Hardware WebGPU and offline inference are required")

benchmark = browser["benchmark"]
rows = benchmark["results"]
expected = {(format_, length) for format_ in ("prose", "structured", "unicode") for length in (128, 1024, 8192, 32768)}
if len(rows) != len(expected) or {(row["format"], row["codeUnits"]) for row in rows} != expected:
    raise RuntimeError("Browser timing workload changed")
if any(row["milliseconds"]["count"] != 30 for row in rows) or len(browser["demoStartup"]["samples"]) != 5:
    raise RuntimeError("Browser timing sample counts changed")

standalone_bytes = sum(row["bytes"] for row in assets["runtime"] if row["path"] in ("model.json", "model.bin", "lib/gpu-pii.js"))
metrics = dict(quality["metrics"])
metrics.update({
    "download_bytes": max(assets["demoTotal"]["bytes"], standalone_bytes),
    "demo_bytes": assets["demoTotal"]["bytes"],
    "standalone_bytes": standalone_bytes,
    "startup_median_ms": browser["demoStartup"]["median"],
    "startup_p95_ms": browser["demoStartup"]["p95"],
    "first_inference_p95_ms": benchmark["firstInferenceMilliseconds"]["p95"],
    "gpu_buffer_bytes": benchmark["runtime"]["allocatedGpuBytes"],
    "browser_parity_documents": browser["corpusParity"]["documents"],
})
for length in (128, 1024, 8192, 32768):
    selected = [row for row in rows if row["codeUnits"] == length]
    metrics[f"warm_{length}_p95_ms"] = max(row["milliseconds"]["p95"] for row in selected)
    metrics[f"throughput_{length}_units_per_second"] = min(row["codeUnitsPerSecondAtMedian"] for row in selected)
heaps = [row["jsHeapSampledMaxBytes"] for row in rows if row["jsHeapSampledMaxBytes"] is not None]
if heaps:
    metrics["js_heap_sampled_max_bytes"] = max(heaps)
for name, value in metrics.items():
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise RuntimeError(f"Invalid metric: {name}")
passed = {name: metrics[name] >= target if name.endswith("_f1_pct") else metrics[name] <= target
          for name, target in contract["targets"].items()}
metrics["targets_met"] = int(all(passed.values()))
report = {
    "metrics": metrics, "targets": contract["targets"], "passed": passed,
    "model_sha256": model_hash, "workload_sha256": quality["workload_sha256"],
    "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
    "browser": browser["browser"], "runtime": benchmark["runtime"],
    "quality_report": "quality.json", "browser_report": "browser.json",
    "caveats": ["Development scores are not blind or human-reviewed evidence.",
                "A completed measurement can miss the model targets; targets_met reports this separately.",
                "Size is the larger uncompressed demo or standalone download, not weights alone.",
                "Timing varies with hardware load. HTTP caches are cleared; driver caches can remain warm.",
                "GPU buffers and sampled page heap do not measure full browser or driver memory."],
}
(root / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
for name, value in metrics.items():
    print(f"METRIC {name}={value:.8f}")
print("Targets: " + ", ".join(f"{name}={'pass' if value else 'MISS'}" for name, value in passed.items()))
