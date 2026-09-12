import { createDetector } from "../src/index.ts";
import { createGpuRuntime } from "../src/gpu.ts";
import { prepare } from "../src/features.ts";

/** Exercise actual trained weights and GPU kernels; throw on a behavioral regression. */
export async function runBrowserChecks() {
  const checks = [];
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const loaded = await createDetector({ modelUrl: new URL("./model.json", location.href).href });
  assert(loaded.ok, JSON.stringify(loaded));
  const detector = loaded.value;
  const [manifest, bytes, fixtures] = await Promise.all([
    fetch("./model.json").then(r => r.json()), fetch("./model.bin").then(r => r.arrayBuffer()), fetch("./parity.json").then(r => r.json()),
  ]);
  const gpu = await createGpuRuntime(manifest, new Float32Array(bytes));
  assert(gpu.ok, JSON.stringify(gpu));
  let maxAbsoluteError = 0;
  try {
    for (const fixture of fixtures) {
      const prepared = prepare(fixture.text);
      assert(JSON.stringify([...prepared.features]) === JSON.stringify(fixture.features), "Python/browser features differ");
      assert(JSON.stringify(prepared.ranges) === JSON.stringify(fixture.ranges), "Unicode UTF-16 ranges differ");
      if (!prepared.features.length) continue;
      const actual = new Float32Array(fixture.logits.length);
      for (let start = 0; start < prepared.ranges.length; start += 450) {
        const end = Math.min(prepared.ranges.length, start + 450);
        const left = Math.max(0, start - 31);
        const right = Math.min(prepared.ranges.length, end + 31);
        const output = await gpu.value.logits(prepared.features.subarray(left * 6, right * 6));
        assert(output.ok, JSON.stringify(output));
        assert(output.value.length === (right - left) * 17, "GPU output is incomplete");
        actual.set(output.value.subarray((start - left) * 17, (end - left) * 17), start * 17);
      }
      for (let i = 0; i < actual.length; i++) {
        const error = Math.abs(actual[i] - fixture.logits[i]);
        maxAbsoluteError = Math.max(maxAbsoluteError, error);
        assert(error <= 0.002 + 0.0002 * Math.abs(fixture.logits[i]), `GPU parity failed at ${i}: ${error}`);
      }
      for (let token = 0; token < fixture.labels.length; token++) {
        const logits = actual.subarray(token * 17, (token + 1) * 17);
        const best = logits.indexOf(Math.max(...logits));
        assert(best === fixture.labels[token], "GPU and PyTorch labels differ");
      }
    }
    checks.push("PyTorch feature, Unicode range, FP32 logit, and argmax parity");
    const empty = await detector.detect("");
    assert(empty.ok && empty.value.length === 0, "Empty input must succeed on a live detector");
    const short = "🙂 Email: contact@example.com.";
    const detected = await detector.detect(short);
    assert(detected.ok && detected.value.some(s => s.label === "EMAIL" && short.slice(s.start, s.end) === "contact@example.com"), "Real model email span is missing or has wrong UTF-16 offsets");
    checks.push("Actual trained email span after non-BMP Unicode");
    const base = "note ".repeat(222) + "Email: boundary@example.com. " + "note ".repeat(240) + "Email: final@example.net.";
    const long = await detector.detect(base);
    assert(long.ok, JSON.stringify(long));
    for (const value of ["boundary@example.com", "final@example.net"]) {
      assert(long.value.some(s => s.label === "EMAIL" && base.slice(s.start, s.end) === value), `Long input omitted ${value}`);
    }
    const concurrent = await Promise.all([detector.detect(short), detector.detect(base)]);
    assert(JSON.stringify(concurrent[0]) === JSON.stringify(detected) && JSON.stringify(concurrent[1]) === JSON.stringify(long), "Concurrent calls corrupt shared GPU buffers");
    checks.push("Long-input boundary, tail coverage, and concurrent-call isolation");
    const huge = await detector.detect("x".repeat(1_000_001));
    assert(!huge.ok && huge.error.code === "INPUT_TOO_LARGE", "Oversized input silently truncated");
    const missing = await createDetector({ modelUrl: new URL("./does-not-exist.json", location.href).href });
    assert(!missing.ok, "Missing model appears successful");
    const invalid = await createDetector({ modelUrl: "data:application/json,%7B%7D" });
    assert(!invalid.ok && invalid.error.code === "MODEL_MANIFEST_INVALID", "Invalid model manifest accepted");
    for (const variant of ["corrupt", "truncated"]) {
      const broken = await createDetector({ modelUrl: new URL(`./${variant}/model.json`, location.href).href });
      assert(!broken.ok && ["MODEL_HASH_MISMATCH", "MODEL_WEIGHTS_INVALID"].includes(broken.error.code), `Broken ${variant} weights accepted`);
    }
    detector.dispose();
    const disposed = await detector.detect(short);
    assert(!disposed.ok && disposed.error.code === "DETECTOR_DISPOSED", "Disposed detector returns predictions");
    checks.push("Explicit input-limit, missing, corrupt, truncated, invalid-model, and disposed errors");
    // Capture and destroy a real GPUDevice; predictions still use the actual GPU kernels.
    const requestDevice = GPUAdapter.prototype.requestDevice;
    let realDevice;
    let lossDetector;
    try {
      GPUAdapter.prototype.requestDevice = async function (...args) {
        realDevice = await requestDevice.apply(this, args);
        return realDevice;
      };
      lossDetector = await createDetector({ modelUrl: "./model.json" });
    } finally {
      GPUAdapter.prototype.requestDevice = requestDevice;
    }
    assert(lossDetector.ok && realDevice, "Device-loss probe did not load");
    realDevice.destroy();
    await realDevice.lost;
    for (const text of [short, ""]) {
      const lost = await lossDetector.value.detect(text);
      assert(!lost.ok && lost.error.code === "GPU_DEVICE_LOST", "Device loss appears as a successful result");
    }
    lossDetector.value.dispose();
    checks.push("Real GPUDevice loss rejects normal and empty input");
    return { checks, maxAbsoluteError, fixtures: fixtures.length, artifact: manifest.sha256, runtime: gpu.value.info, userAgent: navigator.userAgent };
  } finally {
    detector.dispose();
    gpu.value.dispose();
  }
}

/** End-to-end times include preparation, transfers, GPU execution, and span decoding. */
export async function runBrowserBenchmark({ repetitions = 30, coldRuns = 5 } = {}) {
  const startup = [];
  const first = [];
  const example = "Contact Maya Chen at maya@example.com. DOB: 1991-04-03. IP: 10.0.0.1.\n";
  let info;
  for (let i = 0; i < coldRuns; i++) {
    const start = performance.now();
    const result = await createDetector({ modelUrl: `./model.json?cold=${crypto.randomUUID()}` });
    if (!result.ok) throw new Error(result.error.message);
    startup.push(performance.now() - start);
    const inference = performance.now();
    const prediction = await result.value.detect(example);
    if (!prediction.ok) throw new Error(prediction.error.message);
    first.push(performance.now() - inference);
    info = result.value.info;
    result.value.dispose();
  }
  const loaded = await createDetector({ modelUrl: "./model.json" });
  if (!loaded.ok) throw new Error(loaded.error.message);
  const formats = {
    prose: example,
    structured: '{"email":"maya@example.com","dob":"1991-04-03","ip":"2001:db8::1"}\n',
    unicode: "🙂 Zoë O’Neill: zoe@example.com\r\n住所: none. Café é.\n",
  };
  const results = [];
  try {
    for (const [format, unit] of Object.entries(formats)) for (const length of [128, 1024, 8192, 32768]) {
      const text = unit.repeat(Math.ceil(length / unit.length)).slice(0, length);
      const warmup = await loaded.value.detect(text);
      if (!warmup.ok) throw new Error(warmup.error.message);
      const times = [];
      let heapMax = performance.memory?.usedJSHeapSize ?? null;
      for (let i = 0; i < repetitions; i++) {
        const start = performance.now();
        const prediction = await loaded.value.detect(text);
        if (!prediction.ok) throw new Error(prediction.error.message);
        times.push(performance.now() - start);
        if (performance.memory) heapMax = Math.max(heapMax ?? 0, performance.memory.usedJSHeapSize);
      }
      const milliseconds = distribution(times);
      results.push({ format, codeUnits: text.length, utf8Bytes: new TextEncoder().encode(text).length,
        tokens: prepare(text).ranges.length, milliseconds,
        codeUnitsPerSecondAtMedian: text.length / (milliseconds.median / 1000),
        jsHeapSampledMaxBytes: heapMax, allocatedGpuBytes: loaded.value.info.allocatedGpuBytes });
    }
    return { userAgent: navigator.userAgent, runtime: info, repetitions, coldRuns,
      startupMilliseconds: distribution(startup), firstInferenceMilliseconds: distribution(first),
      coldCaveat: "Fresh detectors; unique manifest URLs. Browser HTTP and driver shader caches may remain warm. Fresh navigation measured separately.",
      jsHeap: performance.memory ? { used: performance.memory.usedJSHeapSize, total: performance.memory.totalJSHeapSize, limit: performance.memory.jsHeapSizeLimit } : null,
      memoryCaveat: "GPU bytes are owned buffers only. Browser and driver allocations are not exposed. JS heap counters, when present, cover the page and are approximate.", results };
  } finally { loaded.value.dispose(); }
}

function distribution(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const percentile = p => sorted[Math.min(sorted.length - 1, Math.ceil(p * sorted.length) - 1)];
  return { count: sorted.length, min: sorted[0], median: percentile(0.5), p90: percentile(0.9), p95: percentile(0.95), max: sorted.at(-1), samples: values };
}

Object.assign(globalThis, { runBrowserChecks, runBrowserBenchmark });
