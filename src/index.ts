import { decode, LABELS, makeCrfParams, prepare } from "./features";
import type { CrfParams, PreparedText, Span } from "./features";
import { createGpuRuntime } from "./gpu";
import type { GpuRuntime, ModelManifest, Result, RuntimeInfo, TensorLayout } from "./gpu";

const CLASS_COUNT = 17;
const MAX_INPUT_CODE_UNITS = 1_000_000;
const MAX_MODEL_BYTES = 1_000_000;

const MODEL_LABELS = [
  "O",
  ...LABELS.flatMap((label) => [`B-${label}`, `I-${label}`]),
] as const;

const ARCHITECTURE = {
  vocabSize: 7_792,
  featureCount: 8,
  convKernelSize: 3,
  convDilations: [1, 2, 4, 8, 16, 32],
  classCount: 17,
  windowSize: 512,
  coreSize: 386,
  haloSize: 63,
} as const;

function tensorLayout(width: number) {
  const tensors: Record<string, TensorLayout> = {};
  let byteOffset = 0;

  const add = (name: string, dtype: "int8" | "float32", ...shape: number[]): void => {
    const elements = shape.reduce((size, dim) => size * dim, 1);
    const byteLength = dtype === "int8" ? elements : elements * 4;
    tensors[name] = { dtype, shape, byteOffset, byteLength };
    byteOffset += byteLength;
    const pad = (4 - (byteOffset % 4)) % 4;
    byteOffset += pad;
  };

  add("embedding", "int8", ARCHITECTURE.vocabSize, width);
  for (let layer = 0; layer < ARCHITECTURE.convDilations.length; layer += 1) {
    add(`conv${layer}Weight`, "int8", width, ARCHITECTURE.convKernelSize, width);
  }
  const i8ByteLength = byteOffset;

  add("embeddingScale", "float32", ARCHITECTURE.vocabSize);
  add("embedNormWeight", "float32", width);
  for (let layer = 0; layer < ARCHITECTURE.convDilations.length; layer += 1) {
    add(`conv${layer}Scale`, "float32", width);
    add(`conv${layer}Bias`, "float32", width);
    add(`norm${layer}Weight`, "float32", width);
  }
  add("classifierWeight", "float32", CLASS_COUNT, width);
  add("classifierBias", "float32", CLASS_COUNT);
  add("crfStart", "float32", CLASS_COUNT);
  add("crfTrans", "float32", CLASS_COUNT, CLASS_COUNT);
  add("crfEnd", "float32", CLASS_COUNT);

  return { tensors, i8ByteLength, byteLength: byteOffset };
}

/** Options for loading a browser detector. */
export type CreateDetectorOptions = {
  /** URL of `model.json`; `model.bin` must be beside it. */
  readonly modelUrl: string;
};

/** Model adapter and peak allocation details. */
export type DetectorInfo = RuntimeInfo;

/** A loaded local PII detector backed only by WebGPU. */
export interface Detector {
  /** Adapter, precision, and peak accounted GPU memory. */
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
 * Fetch, verify, and load a Format-2 INT8 detector and its sibling `model.bin` file.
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
  const gpu = await createGpuRuntime(model.value.manifest, model.value.binary);
  if (!gpu.ok) return gpu;
  return { ok: true, value: detector(gpu.value, model.value.crf) };
}

function detector(gpu: GpuRuntime, crf: CrfParams): Detector {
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

      if (prepared.count === 0) return { ok: true, value: [] };

      const labels = await gpu.predictLabels(prepared.features, crf, true);
      if (!labels.ok) return labels;
      try {
        return { ok: true, value: decode(prepared.starts, prepared.ends, labels.value) };
      } catch (cause) {
        const code = cause instanceof RangeError ? "INPUT_TOO_LARGE" : "TEXT_DECODING_FAILED";
        return fail(code, `Detector could not decode the input: ${message(cause)}`);
      }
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
): Promise<Result<{ readonly manifest: ModelManifest; readonly binary: ArrayBuffer; readonly crf: CrfParams }>> {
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

  let binary: ArrayBuffer;
  try {
    binary = await weightsResponse.arrayBuffer();
  } catch (cause) {
    return fail("MODEL_FETCH_FAILED", `Model weights read failed: ${message(cause)}`);
  }
  if (binary.byteLength !== parsed.value.byteLength) {
    return fail(
      "MODEL_WEIGHTS_INVALID",
      `Model weights have ${binary.byteLength} bytes; expected ${parsed.value.byteLength}`,
    );
  }

  let digest: ArrayBuffer;
  try {
    digest = await globalThis.crypto.subtle.digest("SHA-256", binary);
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

  // Validate only the compact FP32 parameter section (scales, norms, biases, classifier, CRF).
  const f32Section = new Float32Array(binary, parsed.value.i8ByteLength);
  for (let i = 0; i < f32Section.length; i += 1) {
    if (!Number.isFinite(f32Section[i]!)) {
      return fail("MODEL_WEIGHTS_INVALID", "Model parameters contain a non-finite value");
    }
  }

  const sliceF32 = (name: string): Float32Array => {
    const t = parsed.value.tensors[name]!;
    return new Float32Array(binary.slice(t.byteOffset, t.byteOffset + t.byteLength));
  };
  const crf = makeCrfParams(
    sliceF32("crfStart"),
    sliceF32("crfTrans"),
    sliceF32("crfEnd"),
  );
  return { ok: true, value: { manifest: parsed.value, binary, crf } };
}

function parseManifest(value: unknown): Result<ModelManifest> {
  if (
    typeof value !== "object"
    || value === null
    || Array.isArray(value)
    || !hasKeys(value, ["format", "precision", "architecture", "labels", "i8ByteLength", "byteLength", "sha256", "tensors"])
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest fields do not match format 2");
  }

  const format = Reflect.get(value, "format");
  const precision = Reflect.get(value, "precision");
  const i8ByteLength = Reflect.get(value, "i8ByteLength");
  const byteLength = Reflect.get(value, "byteLength");
  const sha256 = Reflect.get(value, "sha256");
  const labels = Reflect.get(value, "labels");
  if (format !== 2 || precision !== "int8") {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest format or precision does not match format 2 int8");
  }
  if (typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest sha256 must be 64 lowercase hexadecimal characters");
  }
  if (!sameArray(labels, MODEL_LABELS)) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest BIO label ordering does not match format 2");
  }

  const architecture = Reflect.get(value, "architecture");
  if (
    typeof architecture !== "object"
    || architecture === null
    || Array.isArray(architecture)
    || !hasKeys(architecture, [...Object.keys(ARCHITECTURE), "embeddingSize", "hiddenSize"])
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest architecture fields do not match format 2");
  }
  for (const [name, expected] of Object.entries(ARCHITECTURE)) {
    const actual = Reflect.get(architecture, name);
    const matches = Array.isArray(expected) ? sameArray(actual, expected) : actual === expected;
    if (!matches) return fail("MODEL_MANIFEST_INVALID", `Model architecture field ${name} does not match format 2`);
  }
  const width: unknown = Reflect.get(architecture, "hiddenSize");
  if (
    typeof width !== "number"
    || !Number.isInteger(width)
    || width < 16
    || width > 128
    || width % 4 !== 0
    || Reflect.get(architecture, "embeddingSize") !== width
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model width must be a multiple of 4 between 16 and 128");
  }
  const expectedLayout = tensorLayout(width);
  if (
    i8ByteLength !== expectedLayout.i8ByteLength
    || byteLength !== expectedLayout.byteLength
    || expectedLayout.byteLength > MAX_MODEL_BYTES
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model byte length does not match its architecture or exceeds the 1MB limit");
  }

  const tensors = Reflect.get(value, "tensors");
  if (
    typeof tensors !== "object"
    || tensors === null
    || Array.isArray(tensors)
    || !hasKeys(tensors, Object.keys(expectedLayout.tensors))
  ) {
    return fail("MODEL_MANIFEST_INVALID", "Model manifest tensor fields do not match format 2");
  }
  for (const [name, expected] of Object.entries(expectedLayout.tensors)) {
    const tensor = Reflect.get(tensors, name);
    if (
      typeof tensor !== "object"
      || tensor === null
      || Array.isArray(tensor)
      || !hasKeys(tensor, ["dtype", "shape", "byteOffset", "byteLength"])
    ) {
      return fail("MODEL_MANIFEST_INVALID", `Model tensor ${name} is malformed`);
    }
    if (
      Reflect.get(tensor, "dtype") !== expected.dtype
      || Reflect.get(tensor, "byteOffset") !== expected.byteOffset
      || Reflect.get(tensor, "byteLength") !== expected.byteLength
      || !sameArray(Reflect.get(tensor, "shape"), expected.shape)
    ) {
      return fail("MODEL_MANIFEST_INVALID", `Model tensor ${name} layout does not match format 2`);
    }
  }

  return {
    ok: true,
    value: {
      format: 2,
      precision: "int8",
      architecture: { ...ARCHITECTURE, embeddingSize: width, hiddenSize: width },
      labels: MODEL_LABELS,
      i8ByteLength: expectedLayout.i8ByteLength,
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
