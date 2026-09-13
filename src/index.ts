import { decode, LABELS, prepare } from "./features";
import type { PreparedText, Span } from "./features";
import { createGpuRuntime } from "./gpu";
import type { GpuRuntime, ModelManifest, Result, RuntimeInfo, TensorLayout } from "./gpu";

const FEATURE_COUNT = 6;
const CLASS_COUNT = 17;
const CORE_SIZE = 450;
const HALO_SIZE = 31;
const MAX_INPUT_CODE_UNITS = 1_000_000;

const MODEL_LABELS = [
  "O",
  ...LABELS.flatMap((label) => [`B-${label}`, `I-${label}`]),
] as const;

const ARCHITECTURE = {
  vocabSize: 8_744,
  featureCount: 6,
  convKernelSize: 3,
  convDilations: [1, 2, 4, 8, 16],
  classCount: 17,
  windowSize: 512,
  coreSize: 450,
  haloSize: 31,
} as const;

function tensorLayout(width: number) {
  const tensors: Record<string, TensorLayout> = {};
  let offset = 0;
  const add = (name: string, ...shape: number[]): void => {
    tensors[name] = { shape, offset };
    offset += shape.reduce((size, dimension) => size * dimension, 1);
  };
  add("embedding", ARCHITECTURE.vocabSize, width);
  for (let layer = 0; layer < ARCHITECTURE.convDilations.length; layer += 1) {
    add(`conv${layer}Weight`, width, width, ARCHITECTURE.convKernelSize);
    add(`conv${layer}Bias`, width);
  }
  add("classifierWeight", CLASS_COUNT, width);
  add("classifierBias", CLASS_COUNT);
  return { tensors, byteLength: offset * 4 };
}

/** Options for loading a browser detector. */
export type CreateDetectorOptions = {
  /** URL of `model.json`; `model.bin` must be beside it. */
  readonly modelUrl: string;
};

/** Model adapter and resident allocation details. */
export type DetectorInfo = RuntimeInfo;

/** A loaded local PII detector backed only by WebGPU. */
export interface Detector {
  /** Adapter, precision, and accounted resident GPU memory. */
  readonly info: DetectorInfo;

  /**
   * Detect PII and return exclusive UTF-16 spans in the original text.
   * A resource, device, or inference failure is never returned as an empty result.
   */
  detect(text: string): Promise<Result<Span[]>>;

  /** Reject new detection calls and release GPU resources after accepted GPU work settles. */
  dispose(): void;
}

/**
 * Fetch, verify, and load a format-1 detector and its sibling `model.bin` file.
 * Returns an explicit error when assets or WebGPU cannot be used; there is no CPU fallback.
 */
export async function createDetector(options: CreateDetectorOptions): Promise<Result<Detector>> {
  if (typeof options?.modelUrl !== "string" || options.modelUrl.length === 0) {
    return fail("INVALID_MODEL_URL", "modelUrl must be a non-empty model.json URL");
  }
  if (globalThis.navigator?.gpu === undefined) {
    return fail("WEBGPU_UNAVAILABLE", "WebGPU is unavailable in this browser");
  }

  let manifestUrl: URL;
  try {
    manifestUrl = new URL(options.modelUrl, globalThis.location.href);
  } catch (cause) {
    return fail("INVALID_MODEL_URL", `modelUrl is invalid: ${message(cause)}`);
  }

  const model = await loadModel(manifestUrl);
  if (!model.ok) return model;
  const gpu = await createGpuRuntime(model.value.manifest, model.value.weights);
  if (!gpu.ok) return gpu;
  return { ok: true, value: detector(gpu.value) };
}

function detector(gpu: GpuRuntime): Detector {
  let disposed = false;

  return {
    info: gpu.info,
    async detect(text: string): Promise<Result<Span[]>> {
      if (disposed) return fail("DETECTOR_DISPOSED", "The detector has been disposed");
      if (typeof text !== "string") return fail("INVALID_INPUT", "Detector input must be a string");
      if (text.length > MAX_INPUT_CODE_UNITS) {
        return fail(
          "INPUT_TOO_LARGE",
          `Detector input exceeds the ${MAX_INPUT_CODE_UNITS} UTF-16 code-unit limit`,
        );
      }

      let prepared: PreparedText;
      try {
        prepared = prepare(text);
      } catch (cause) {
        const code = cause instanceof RangeError ? "INPUT_TOO_LARGE" : "TEXT_PREPARATION_FAILED";
        return fail(code, `Detector could not prepare the input: ${message(cause)}`);
      }
      if (prepared.ranges.length === 0) {
        const output = await gpu.logits(prepared.features);
        return output.ok ? { ok: true, value: [] } : output;
      }

      let labels: Uint32Array<ArrayBuffer>;
      try {
        labels = new Uint32Array(prepared.ranges.length);
      } catch (cause) {
        return fail("INPUT_TOO_LARGE", `Detector could not allocate input labels: ${message(cause)}`);
      }

      for (let coreStart = 0; coreStart < labels.length; coreStart += CORE_SIZE) {
        const coreEnd = Math.min(coreStart + CORE_SIZE, labels.length);
        const windowStart = Math.max(0, coreStart - HALO_SIZE);
        const windowEnd = Math.min(labels.length, coreEnd + HALO_SIZE);
        const features = prepared.features.subarray(windowStart * FEATURE_COUNT, windowEnd * FEATURE_COUNT);
        const output = await gpu.logits(features);
        if (!output.ok) return output;

        for (let token = coreStart; token < coreEnd; token += 1) {
          const base = (token - windowStart) * CLASS_COUNT;
          let best = 0;
          let bestValue = output.value[base] ?? Number.NEGATIVE_INFINITY;
          for (let category = 1; category < CLASS_COUNT; category += 1) {
            const value = output.value[base + category] ?? Number.NEGATIVE_INFINITY;
            if (value > bestValue) {
              best = category;
              bestValue = value;
            }
          }
          labels[token] = best;
        }
      }

      return { ok: true, value: decode(prepared.ranges, labels) };
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      gpu.dispose();
    },
  };
}

async function loadModel(
  manifestUrl: URL,
): Promise<Result<{ readonly manifest: ModelManifest; readonly weights: Float32Array<ArrayBuffer> }>> {
  let response: Response;
  try {
    response = await fetch(manifestUrl);
  } catch (cause) {
    return fail("MODEL_FETCH_FAILED", `Model manifest fetch failed: ${message(cause)}`);
  }
  if (!response.ok) {
    return fail("MODEL_FETCH_FAILED", `Model manifest fetch failed with HTTP ${response.status}`);
  }

  let manifestValue: unknown;
  try {
    manifestValue = await response.json();
  } catch (cause) {
    return fail("MODEL_MANIFEST_INVALID", `Model manifest is not valid JSON: ${message(cause)}`);
  }
  const parsed = parseManifest(manifestValue);
  if (!parsed.ok) return parsed;

  const finalManifestUrl = response.url.length > 0 ? new URL(response.url) : manifestUrl;
  let weightsResponse: Response;
  try {
    weightsResponse = await fetch(new URL("model.bin", finalManifestUrl));
  } catch (cause) {
    return fail("MODEL_FETCH_FAILED", `Model weights fetch failed: ${message(cause)}`);
  }
  if (!weightsResponse.ok) {
    return fail("MODEL_FETCH_FAILED", `Model weights fetch failed with HTTP ${weightsResponse.status}`);
  }

  let bytes: ArrayBuffer;
  try {
    bytes = await weightsResponse.arrayBuffer();
  } catch (cause) {
    return fail("MODEL_FETCH_FAILED", `Model weights read failed: ${message(cause)}`);
  }
  if (bytes.byteLength !== parsed.value.byteLength) {
    return fail(
      "MODEL_WEIGHTS_INVALID",
      `Model weights have ${bytes.byteLength} bytes; expected ${parsed.value.byteLength}`,
    );
  }

  let digest: ArrayBuffer;
  try {
    digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  } catch (cause) {
    return fail("MODEL_HASH_FAILED", `Model SHA-256 failed: ${message(cause)}`);
  }
  const actualHash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (actualHash !== parsed.value.sha256) {
    return fail("MODEL_HASH_MISMATCH", `Model SHA-256 mismatch: expected ${parsed.value.sha256}, got ${actualHash}`);
  }

  if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) {
    return fail("MODEL_WEIGHTS_INVALID", "Model weights require a little-endian browser");
  }
  const weights = new Float32Array(bytes);
  for (const value of weights) {
    if (!Number.isFinite(value)) return fail("MODEL_WEIGHTS_INVALID", "Model weights contain a non-finite value");
  }
  return { ok: true, value: { manifest: parsed.value, weights } };
}

function parseManifest(value: unknown): Result<ModelManifest> {
  if (
    typeof value !== "object"
    || value === null
    || Array.isArray(value)
    || !hasKeys(value, ["format", "architecture", "labels", "byteLength", "sha256", "tensors"])
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest fields do not match format 1");
  }

  const format = Reflect.get(value, "format");
  const byteLength = Reflect.get(value, "byteLength");
  const sha256 = Reflect.get(value, "sha256");
  const labels = Reflect.get(value, "labels");
  if (format !== 1) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest format or byte length does not match format 1");
  }
  if (typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest sha256 must be 64 lowercase hexadecimal characters");
  }
  if (!sameArray(labels, MODEL_LABELS)) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest BIO label ordering does not match format 1");
  }

  const architecture = Reflect.get(value, "architecture");
  if (
    typeof architecture !== "object"
    || architecture === null
    || Array.isArray(architecture)
    || !hasKeys(architecture, [...Object.keys(ARCHITECTURE), "embeddingSize", "hiddenSize"])
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest architecture fields do not match format 1");
  }
  for (const [name, expected] of Object.entries(ARCHITECTURE)) {
    const actual = Reflect.get(architecture, name);
    const matches = Array.isArray(expected) ? sameArray(actual, expected) : actual === expected;
    if (!matches) return fail("MODEL_MANIFEST_INVALID", `Model architecture field ${name} does not match format 1`);
  }
  const width: unknown = Reflect.get(architecture, "hiddenSize");
  if (typeof width !== "number" || !Number.isInteger(width) || width < 1 || width > 128
    || Reflect.get(architecture, "embeddingSize") !== width) {
    return fail("MODEL_MANIFEST_INVALID", "Model embedding and hidden widths must match and be integers from 1 to 128");
  }
  const expectedLayout = tensorLayout(width);
  if (byteLength !== expectedLayout.byteLength || expectedLayout.byteLength > 5_000_000) {
    return fail("MODEL_MANIFEST_INVALID", "Model byte length does not match its architecture or exceeds the weight limit");
  }

  const tensors = Reflect.get(value, "tensors");
  if (
    typeof tensors !== "object"
    || tensors === null
    || Array.isArray(tensors)
    || !hasKeys(tensors, Object.keys(expectedLayout.tensors))
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest tensor fields do not match format 1");
  }
  for (const [name, expected] of Object.entries(expectedLayout.tensors)) {
    const tensor = Reflect.get(tensors, name);
    if (
      typeof tensor !== "object"
      || tensor === null
      || Array.isArray(tensor)
      || !hasKeys(tensor, ["shape", "offset"])
    ) {
      return fail("MODEL_MANIFEST_INVALID", `Model tensor ${name} is malformed`);
    }
    if (
      Reflect.get(tensor, "offset") !== expected.offset
      || !sameArray(Reflect.get(tensor, "shape"), expected.shape)
    ) {
      return fail("MODEL_MANIFEST_INVALID", `Model tensor ${name} layout does not match format 1`);
    }
  }

  return {
    ok: true,
    value: {
      format: 1,
      architecture: { ...ARCHITECTURE, embeddingSize: width, hiddenSize: width },
      labels: MODEL_LABELS,
      byteLength: expectedLayout.byteLength,
      sha256,
      tensors: expectedLayout.tensors,
    },
  };
}

function hasKeys(value: object, expected: ReadonlyArray<string>): boolean {
  const keys = Object.keys(value);
  return keys.length === expected.length && expected.every((key) => Object.hasOwn(value, key));
}

function sameArray(value: unknown, expected: ReadonlyArray<unknown>): boolean {
  return Array.isArray(value)
    && value.length === expected.length
    && expected.every((item, index) => value[index] === item);
}

function fail<T>(code: string, text: string): Result<T> {
  return { ok: false, error: { code, message: text } };
}

function message(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}

export type { DetectorError, Result, RuntimeInfo } from "./gpu";
export type { Label, Span } from "./features";
