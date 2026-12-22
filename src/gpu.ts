import { viterbi } from "./features";
import type { CrfParams } from "./features";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const MAP_MODE_READ = 1;
const COMPUTE = 4;

const DOCUMENT_TOKEN_LIMIT = 1_000_000;
const CHUNK_TOKENS = 32_768;
const HALO_SIZE = 63;
const CHUNK_CORE = CHUNK_TOKENS - 2 * HALO_SIZE;
const INITIAL_CAPACITY = 1_024;
const FEATURE_COUNT = 8;
const VOCAB_SIZE = 7_792;
const CLASS_COUNT = 17;
const CONV_LAYERS = 6;
const TILE_EMBED = 16;
const TILE_TOKENS = 16;
const TILE_CLASSIFY = 16;
const LAYER_UNIFORM_STRIDE = 256;

/** A recoverable detector failure. */
export type DetectorError = {
  /** Stable machine-readable failure code. */
  readonly code: string;
  /** Safe diagnostic for a user or log. */
  readonly message: string;
};

/** A success value or an explicit detector failure. */
export type Result<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: DetectorError };

/** One tensor's byte layout in the Format-2 model binary. */
export type TensorLayout = {
  readonly dtype: "int8" | "float32";
  readonly shape: ReadonlyArray<number>;
  readonly byteOffset: number;
  readonly byteLength: number;
};

/** Parsed Format-2 model metadata accepted by the GPU runtime. */
export type ModelManifest = {
  readonly format: 2;
  readonly precision: "int8";
  readonly architecture: {
    readonly vocabSize: 7_792;
    readonly embeddingSize: number;
    readonly hiddenSize: number;
    readonly featureCount: 8;
    readonly convKernelSize: 3;
    readonly convDilations: readonly [1, 2, 4, 8, 16, 32];
    readonly classCount: 17;
    readonly windowSize: 512;
    readonly coreSize: 386;
    readonly haloSize: 63;
  };
  readonly labels: ReadonlyArray<string>;
  readonly i8ByteLength: number;
  readonly byteLength: number;
  readonly sha256: string;
  readonly tensors: Readonly<Record<string, TensorLayout>>;
};

/** Adapter identity and resources owned by one detector. */
export type RuntimeInfo = {
  /** Browser-reported adapter details; fields may be blank for privacy. */
  readonly adapter: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
    readonly fallback: boolean;
  };
  readonly precision: "int8";
  /** Peak bytes in resident buffers plus the largest working set allocated so far. */
  readonly allocatedGpuBytes: number;
};

/** Resident WebGPU model used by the document-level detector. */
export interface GpuRuntime {
  /** Adapter, precision, and peak accounted GPU memory. */
  readonly info: RuntimeInfo;

  /** Run a complete token sequence and return row-major `[token, class]` FP32 logits. */
  logits(features: Uint32Array<ArrayBuffer>): Promise<Result<Float32Array<ArrayBuffer>>>;

  /**
   * Run inference and decode directly from the mapped GPU readback buffer without copying logits
   * when the document fits in one chunk.
   */
  predictLabels(features: Uint32Array<ArrayBuffer>, crf: CrfParams, trusted?: boolean): Promise<Result<Uint32Array<ArrayBuffer>>>;

  /** Reject new work and release the owned device after accepted work settles. */
  dispose(): void;
}

/**
 * Request a WebGPU device and upload a validated Format-2 INT8 model.
 * Weights are stored packed in INT8 and accumulated in FP32 for exact cross-platform parity.
 */
export async function createGpuRuntime(
  manifest: ModelManifest,
  binary: ArrayBuffer,
): Promise<Result<GpuRuntime>> {
  const gpu = globalThis.navigator?.gpu;
  if (gpu === undefined) return fail("WEBGPU_UNAVAILABLE", "WebGPU is unavailable in this browser");

  let adapter: GPUAdapter | null;
  try {
    adapter = await gpu.requestAdapter();
  } catch (cause) {
    return fail("GPU_ADAPTER_REQUEST_FAILED", `WebGPU adapter request failed: ${message(cause)}`);
  }
  if (adapter === null) return fail("WEBGPU_UNAVAILABLE", "WebGPU did not provide an adapter");

  let device: GPUDevice;
  try {
    device = await adapter.requestDevice();
  } catch (cause) {
    return fail("GPU_DEVICE_REQUEST_FAILED", `WebGPU device request failed: ${message(cause)}`);
  }

  const width = manifest.architecture.hiddenSize;
  const i8Bytes = manifest.i8ByteLength;
  const f32Bytes = manifest.byteLength - i8Bytes;
  const ownedBuffers: GPUBuffer[] = [];

  device.pushErrorScope("validation");
  device.pushErrorScope("out-of-memory");
  let scopesOpen = true;
  try {
    const module = device.createShaderModule({
      label: "gpu-pii format-2",
      code: buildShader(width, manifest),
    });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(({ type }) => type === "error");
    if (errors.length > 0) {
      await popErrors(device).catch(() => null);
      scopesOpen = false;
      device.destroy();
      return fail(
        "GPU_SHADER_INVALID",
        `WebGPU shader compilation failed: ${errors.map(({ message: text }) => text).join("; ")}`,
      );
    }

    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: COMPUTE, buffer: { type: "uniform" } },
        { binding: 4, visibility: COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 5, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 6, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 7, visibility: COMPUTE, buffer: { type: "storage" } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const [embedPipeline, convPipeline, classifyPipeline] = await Promise.all([
      device.createComputePipelineAsync({ label: "gpu-pii embed", layout: pipelineLayout, compute: { module, entryPoint: "embed" } }),
      device.createComputePipelineAsync({ label: "gpu-pii conv", layout: pipelineLayout, compute: { module, entryPoint: "conv" } }),
      device.createComputePipelineAsync({ label: "gpu-pii classify", layout: pipelineLayout, compute: { module, entryPoint: "classify" } }),
    ]);

    const makeStatic = (label: string, size: number, usage: number): GPUBuffer => {
      const buf = device.createBuffer({ label, size, usage });
      ownedBuffers.push(buf);
      return buf;
    };

    const i8WeightBuf = makeStatic("gpu-pii i8 weights", i8Bytes, STORAGE | COPY_DST);
    const f32ParamBuf = makeStatic("gpu-pii f32 params", f32Bytes, STORAGE | COPY_DST);
    const docParamsBuf = makeStatic("gpu-pii doc params", 16, UNIFORM | COPY_DST);
    const layerParamsBuf = makeStatic("gpu-pii layer params", CONV_LAYERS * LAYER_UNIFORM_STRIDE, UNIFORM | COPY_DST);

    device.queue.writeBuffer(i8WeightBuf, 0, binary, 0, i8Bytes);
    device.queue.writeBuffer(f32ParamBuf, 0, binary, i8Bytes, f32Bytes);

    const layerUniformData = new Uint32Array((CONV_LAYERS * LAYER_UNIFORM_STRIDE) / 4);
    for (let layer = 0; layer < CONV_LAYERS; layer += 1) {
      const base = (layer * LAYER_UNIFORM_STRIDE) / 4;
      const wTensor = manifest.tensors[`conv${layer}Weight`]!;
      const sTensor = manifest.tensors[`conv${layer}Scale`]!;
      const bTensor = manifest.tensors[`conv${layer}Bias`]!;
      const nTensor = manifest.tensors[`norm${layer}Weight`]!;
      layerUniformData[base] = manifest.architecture.convDilations[layer]!;
      layerUniformData[base + 1] = wTensor.byteOffset / 4;
      layerUniformData[base + 2] = (sTensor.byteOffset - i8Bytes) / 4;
      layerUniformData[base + 3] = (bTensor.byteOffset - i8Bytes) / 4;
      layerUniformData[base + 4] = (nTensor.byteOffset - i8Bytes) / 4;
      layerUniformData[base + 5] = (layer & 1) === 0 ? 1 : 0;
    }
    device.queue.writeBuffer(layerParamsBuf, 0, layerUniformData);

    const setupError = await popErrors(device);
    scopesOpen = false;
    if (setupError !== null) {
      for (const b of ownedBuffers) b.destroy();
      device.destroy();
      return gpuSetupFailure(setupError);
    }

    return {
      ok: true,
      value: createRuntimeInstance(
        device,
        adapter,
        bindGroupLayout,
        embedPipeline,
        convPipeline,
        classifyPipeline,
        ownedBuffers,
        i8WeightBuf,
        f32ParamBuf,
        docParamsBuf,
        layerParamsBuf,
        width,
      ),
    };
  } catch (cause) {
    const setupError = scopesOpen ? await popErrors(device).catch(() => null) : null;
    scopesOpen = false;
    for (const b of ownedBuffers) b.destroy();
    device.destroy();
    return setupError === null
      ? fail("GPU_INITIALIZATION_FAILED", `WebGPU model setup failed: ${message(cause)}`)
      : gpuSetupFailure(setupError);
  }
}

type WorkingSet = {
  capacity: number;
  featureBuf: GPUBuffer;
  stateA: GPUBuffer;
  stateB: GPUBuffer;
  logitsBuf: GPUBuffer;
  readBuf: GPUBuffer;
  bindGroup: GPUBindGroup;
  totalBytes: number;
};

function createRuntimeInstance(
  device: GPUDevice,
  adapter: GPUAdapter,
  bindGroupLayout: GPUBindGroupLayout,
  embedPipeline: GPUComputePipeline,
  convPipeline: GPUComputePipeline,
  classifyPipeline: GPUComputePipeline,
  staticBuffers: ReadonlyArray<GPUBuffer>,
  i8WeightBuf: GPUBuffer,
  f32ParamBuf: GPUBuffer,
  docParamsBuf: GPUBuffer,
  layerParamsBuf: GPUBuffer,
  width: number,
): GpuRuntime {
  let disposed = false;
  let destroyed = false;
  let lost: DetectorError | null = null;
  let tail = Promise.resolve();
  let signalLoss: (error: DetectorError) => void = () => {};
  const lossSignal = new Promise<DetectorError>((resolve) => {
    signalLoss = resolve;
  });
  const docParams = new Uint32Array(4);
  const staticBytes = staticBuffers.reduce((sum, b) => sum + b.size, 0);

  const allocWorking = (capacity: number): WorkingSet => {
    const featSize = capacity * FEATURE_COUNT * 4;
    const stateSize = capacity * width * 4;
    const logitsSize = capacity * CLASS_COUNT * 4;
    const featureBuf = device.createBuffer({ label: "gpu-pii features", size: featSize, usage: STORAGE | COPY_DST });
    const stateA = device.createBuffer({ label: "gpu-pii stateA", size: stateSize, usage: STORAGE });
    const stateB = device.createBuffer({ label: "gpu-pii stateB", size: stateSize, usage: STORAGE });
    const logitsBuf = device.createBuffer({ label: "gpu-pii logits", size: logitsSize, usage: STORAGE | COPY_SRC });
    const readBuf = device.createBuffer({ label: "gpu-pii readback", size: logitsSize, usage: MAP_READ | COPY_DST });
    const bindGroup = device.createBindGroup({
      label: "gpu-pii working bind group",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: featureBuf } },
        { binding: 1, resource: { buffer: i8WeightBuf } },
        { binding: 2, resource: { buffer: f32ParamBuf } },
        { binding: 3, resource: { buffer: docParamsBuf } },
        { binding: 4, resource: { buffer: layerParamsBuf, size: 32 } },
        { binding: 5, resource: { buffer: stateA } },
        { binding: 6, resource: { buffer: stateB } },
        { binding: 7, resource: { buffer: logitsBuf } },
      ],
    });
    return {
      capacity,
      featureBuf,
      stateA,
      stateB,
      logitsBuf,
      readBuf,
      bindGroup,
      totalBytes: featSize + stateSize * 2 + logitsSize * 2,
    };
  };

  let working: WorkingSet | null = allocWorking(INITIAL_CAPACITY);
  let historyScratch = new Uint8Array(INITIAL_CAPACITY * CLASS_COUNT);

  const destroyWorking = (ws: WorkingSet | null): void => {
    if (ws === null) return;
    ws.featureBuf.destroy();
    ws.stateA.destroy();
    ws.stateB.destroy();
    ws.logitsBuf.destroy();
    ws.readBuf.destroy();
  };

  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    destroyWorking(working);
    working = null;
    for (const b of staticBuffers) b.destroy();
    device.destroy();
  };

  void device.lost.then((info) => {
    if (disposed) return;
    lost = {
      code: "GPU_DEVICE_LOST",
      message: `WebGPU device lost (${info.reason}): ${info.message || "no detail provided"}`,
    };
    signalLoss(lost);
    void tail.then(destroy);
  });

  const details = adapter.info;
  const info = {
    adapter: {
      vendor: details.vendor,
      architecture: details.architecture,
      device: details.device,
      description: details.description,
      fallback: details.isFallbackAdapter,
    },
    precision: "int8" as const,
    allocatedGpuBytes: staticBytes + working.totalBytes,
  };

  const ensureCapacity = (needed: number): WorkingSet => {
    const capped = Math.min(needed, CHUNK_TOKENS);
    if (working !== null && working.capacity >= capped) return working;
    let nextCap = working === null ? INITIAL_CAPACITY : working.capacity;
    while (nextCap < capped) nextCap = Math.min(CHUNK_TOKENS, nextCap * 2);
    destroyWorking(working);
    working = allocWorking(nextCap);
    info.allocatedGpuBytes = Math.max(info.allocatedGpuBytes, staticBytes + working.totalBytes);
    return working;
  };

  const submitChunk = (
    ws: WorkingSet,
    features: Uint32Array<ArrayBuffer>,
    windowStart: number,
    windowEnd: number,
    coreStart: number,
    coreEnd: number,
  ): number => {
    const windowTokens = windowEnd - windowStart;
    device.queue.writeBuffer(
      ws.featureBuf,
      0,
      features.buffer,
      features.byteOffset + windowStart * FEATURE_COUNT * 4,
      windowTokens * FEATURE_COUNT * 4,
    );
    docParams[0] = windowTokens;
    device.queue.writeBuffer(docParamsBuf, 0, docParams);

    const encoder = device.createCommandEncoder({ label: "gpu-pii infer" });
    const pass = encoder.beginComputePass({ label: "gpu-pii pass" });

    pass.setPipeline(embedPipeline);
    pass.setBindGroup(0, ws.bindGroup, [0]);
    pass.dispatchWorkgroups(Math.ceil(windowTokens / TILE_EMBED));

    pass.setPipeline(convPipeline);
    const convGroups = Math.ceil(windowTokens / TILE_TOKENS);
    for (let layer = 0; layer < CONV_LAYERS; layer += 1) {
      pass.setBindGroup(0, ws.bindGroup, [layer * LAYER_UNIFORM_STRIDE]);
      pass.dispatchWorkgroups(convGroups);
    }

    pass.setPipeline(classifyPipeline);
    pass.setBindGroup(0, ws.bindGroup, [0]);
    pass.dispatchWorkgroups(Math.ceil(windowTokens / TILE_CLASSIFY));
    pass.end();

    const coreTokens = coreEnd - coreStart;
    const coreBytes = coreTokens * CLASS_COUNT * 4;
    const srcOffset = (coreStart - windowStart) * CLASS_COUNT * 4;
    encoder.copyBufferToBuffer(ws.logitsBuf, srcOffset, ws.readBuf, 0, coreBytes);
    device.queue.submit([encoder.finish()]);
    return coreBytes;
  };

  const runLogits = async (features: Uint32Array<ArrayBuffer>, tokenCount: number): Promise<Result<Float32Array<ArrayBuffer>>> => {
    if (lost !== null) return { ok: false, error: lost };
    if (tokenCount === 0) return { ok: true, value: new Float32Array(0) };

    const outBytes = tokenCount * CLASS_COUNT * 4;
    if (outBytes > device.limits.maxBufferSize) {
      return fail(
        "INPUT_TOO_LARGE",
        `GPU output requires ${outBytes} bytes but this device allows ${device.limits.maxBufferSize}`,
      );
    }

    device.pushErrorScope("validation");
    device.pushErrorScope("out-of-memory");
    let scopesOpen = true;
    try {
      const ws = ensureCapacity(tokenCount);
      const output = new Float32Array(tokenCount * CLASS_COUNT);

      if (tokenCount <= CHUNK_TOKENS) {
        const coreBytes = submitChunk(ws, features, 0, tokenCount, 0, tokenCount);
        const outcome = await Promise.race([
          ws.readBuf.mapAsync(MAP_MODE_READ, 0, coreBytes).then(() => null),
          lossSignal,
        ]);
        if (outcome !== null) return { ok: false, error: outcome };
        output.set(new Float32Array(ws.readBuf.getMappedRange(0, coreBytes)), 0);
        ws.readBuf.unmap();
      } else {
        for (let coreStart = 0; coreStart < tokenCount; coreStart += CHUNK_CORE) {
          const coreEnd = Math.min(coreStart + CHUNK_CORE, tokenCount);
          const winStart = Math.max(0, coreStart - HALO_SIZE);
          const winEnd = Math.min(tokenCount, coreEnd + HALO_SIZE);
          const coreBytes = submitChunk(ws, features, winStart, winEnd, coreStart, coreEnd);
          const outcome = await Promise.race([
            ws.readBuf.mapAsync(MAP_MODE_READ, 0, coreBytes).then(() => null),
            lossSignal,
          ]);
          if (outcome !== null) return { ok: false, error: outcome };
          output.set(new Float32Array(ws.readBuf.getMappedRange(0, coreBytes)), coreStart * CLASS_COUNT);
          ws.readBuf.unmap();
        }
      }

      const gpuError = await popErrors(device);
      scopesOpen = false;
      if (gpuError !== null) return gpuFailure(gpuError);
      return lost === null ? { ok: true, value: output } : { ok: false, error: lost };
    } catch (cause) {
      if (working?.readBuf.mapState === "mapped") working.readBuf.unmap();
      const gpuError = scopesOpen ? await popErrors(device).catch(() => null) : null;
      scopesOpen = false;
      if (lost !== null) return { ok: false, error: lost };
      return gpuError === null
        ? fail("GPU_INFERENCE_FAILED", `WebGPU inference failed: ${message(cause)}`)
        : gpuFailure(gpuError);
    } finally {
      if (working?.readBuf.mapState === "mapped") working.readBuf.unmap();
      if (scopesOpen) await popErrors(device).catch(() => null);
    }
  };

  const runPredict = async (
    features: Uint32Array<ArrayBuffer>,
    tokenCount: number,
    crf: CrfParams,
  ): Promise<Result<Uint32Array<ArrayBuffer>>> => {
    if (lost !== null) return { ok: false, error: lost };
    if (tokenCount === 0) return { ok: true, value: new Uint32Array(0) };

    if (tokenCount > CHUNK_TOKENS) {
      const full = await runLogits(features, tokenCount);
      if (!full.ok) return full;
      return { ok: true, value: viterbi(full.value, crf) };
    }

    const outBytes = tokenCount * CLASS_COUNT * 4;
    if (outBytes > device.limits.maxBufferSize) {
      return fail(
        "INPUT_TOO_LARGE",
        `GPU output requires ${outBytes} bytes but this device allows ${device.limits.maxBufferSize}`,
      );
    }

    device.pushErrorScope("validation");
    device.pushErrorScope("out-of-memory");
    let scopesOpen = true;
    try {
      const ws = ensureCapacity(tokenCount);
      const coreBytes = submitChunk(ws, features, 0, tokenCount, 0, tokenCount);
      const outcome = await Promise.race([
        ws.readBuf.mapAsync(MAP_MODE_READ, 0, coreBytes).then(() => null),
        lossSignal,
      ]);
      if (outcome !== null) return { ok: false, error: outcome };

      // Decode directly from the mapped GPU buffer using a reused history scratch array.
      const neededHist = tokenCount * CLASS_COUNT;
      if (historyScratch.length < neededHist) historyScratch = new Uint8Array(neededHist);
      const labels = viterbi(new Float32Array(ws.readBuf.getMappedRange(0, coreBytes)), crf, historyScratch);
      ws.readBuf.unmap();

      const gpuError = await popErrors(device);
      scopesOpen = false;
      if (gpuError !== null) return gpuFailure(gpuError);
      return lost === null ? { ok: true, value: labels } : { ok: false, error: lost };
    } catch (cause) {
      if (working?.readBuf.mapState === "mapped") working.readBuf.unmap();
      const gpuError = scopesOpen ? await popErrors(device).catch(() => null) : null;
      scopesOpen = false;
      if (lost !== null) return { ok: false, error: lost };
      return gpuError === null
        ? fail("GPU_INFERENCE_FAILED", `WebGPU inference failed: ${message(cause)}`)
        : gpuFailure(gpuError);
    } finally {
      if (working?.readBuf.mapState === "mapped") working.readBuf.unmap();
      if (scopesOpen) await popErrors(device).catch(() => null);
    }
  };

  const validateFeatures = (features: Uint32Array<ArrayBuffer>, trusted: boolean): Result<number> => {
    if (disposed) return fail("DETECTOR_DISPOSED", "The detector has been disposed");
    if (lost !== null) return { ok: false, error: lost };
    if (features.length % FEATURE_COUNT !== 0) {
      return fail("INVALID_FEATURES", `Feature data must contain ${FEATURE_COUNT} IDs per token`);
    }
    const tokenCount = features.length / FEATURE_COUNT;
    if (tokenCount > DOCUMENT_TOKEN_LIMIT) {
      return fail("INPUT_TOO_LARGE", `GPU input cannot exceed ${DOCUMENT_TOKEN_LIMIT} tokens`);
    }
    if (!trusted) {
      for (let i = 0; i < features.length; i += 1) {
        if (features[i]! >= VOCAB_SIZE) {
          return fail("INVALID_FEATURES", `Feature ID ${features[i]} is outside the model vocabulary`);
        }
      }
    }
    return { ok: true, value: tokenCount };
  };

  return {
    info,
    logits(features: Uint32Array<ArrayBuffer>): Promise<Result<Float32Array<ArrayBuffer>>> {
      const check = validateFeatures(features, false);
      if (!check.ok) return Promise.resolve(check);
      const result = tail.then(() => runLogits(features, check.value));
      tail = result.then(() => undefined, () => undefined);
      return result;
    },
    predictLabels(features: Uint32Array<ArrayBuffer>, crf: CrfParams, trusted = false): Promise<Result<Uint32Array<ArrayBuffer>>> {
      const check = validateFeatures(features, trusted);
      if (!check.ok) return Promise.resolve(check);
      const result = tail.then(() => runPredict(features, check.value, crf));
      tail = result.then(() => undefined, () => undefined);
      return result;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      void tail.then(destroy);
    },
  };
}

async function popErrors(device: GPUDevice): Promise<GPUError | null> {
  const outOfMemory = await device.popErrorScope();
  const validation = await device.popErrorScope();
  return outOfMemory ?? validation;
}

function gpuSetupFailure(error: GPUError): Result<never> {
  const code = error.constructor.name.includes("OutOfMemory") ? "GPU_OUT_OF_MEMORY" : "GPU_INITIALIZATION_FAILED";
  return fail(code, `WebGPU model setup failed: ${error.message}`);
}

function gpuFailure(error: GPUError): Result<never> {
  const code = error.constructor.name.includes("OutOfMemory") ? "GPU_OUT_OF_MEMORY" : "GPU_INFERENCE_FAILED";
  return fail(code, `WebGPU inference failed: ${error.message}`);
}

function fail<T>(code: string, text: string): Result<T> {
  return { ok: false, error: { code, message: text } };
}

function message(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}

function buildShader(width: number, manifest: ModelManifest): string {
  const w4 = width / 4;
  const i8Bytes = manifest.i8ByteLength;
  const f32Off = (name: string): number => (manifest.tensors[name]!.byteOffset - i8Bytes) / 4;

  const embScaleOff = f32Off("embeddingScale");
  const embNormOff = f32Off("embedNormWeight");
  const clsWeightOff = f32Off("classifierWeight");
  const clsBiasOff = f32Off("classifierBias");

  const convDotLines = Array.from(
    { length: TILE_TOKENS },
    (_, b) => `      acc[${b}u] += dot(convTile[${b}u * W4 + ic4], w4);`,
  ).join("\n");
  const clsDotLines = Array.from(
    { length: TILE_CLASSIFY },
    (_, b) => `        acc[${b}u] += dot(clsTile[${b}u * W4 + c4], w4);`,
  ).join("\n");

  return /* wgsl */ `
struct DocParams {
  tokenCount: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

struct LayerParams {
  dilation: u32,
  weightOffsetU32: u32,
  scaleOffsetF32: u32,
  biasOffsetF32: u32,
  normOffsetF32: u32,
  readFromA: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> features: array<u32>;
@group(0) @binding(1) var<storage, read> i8Weights: array<u32>;
@group(0) @binding(2) var<storage, read> f32Params: array<f32>;
@group(0) @binding(3) var<uniform> doc: DocParams;
@group(0) @binding(4) var<uniform> layer: LayerParams;
@group(0) @binding(5) var<storage, read_write> stateA: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stateB: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> logits: array<f32>;

const W: u32 = ${width}u;
const W4: u32 = ${w4}u;
const TILE_E: u32 = ${TILE_EMBED}u;
const TILE_T: u32 = ${TILE_TOKENS}u;
const TILE_C: u32 = ${TILE_CLASSIFY}u;
const FEATURE_COUNT: u32 = ${FEATURE_COUNT}u;
const CLASS_COUNT: u32 = ${CLASS_COUNT}u;
const EMB_SCALE_OFF: u32 = ${embScaleOff}u;
const EMB_NORM_OFF: u32 = ${embNormOff}u;
const CLS_WEIGHT_OFF: u32 = ${clsWeightOff}u;
const CLS_BIAS_OFF: u32 = ${clsBiasOff}u;

fn silu4(v: vec4<f32>) -> vec4<f32> {
  return v / (vec4<f32>(1.0) + exp(-v));
}

fn readState4(token: u32, c4: u32, readA: bool) -> vec4<f32> {
  let idx = token * W4 + c4;
  if (readA) { return stateA[idx]; }
  return stateB[idx];
}

var<workgroup> embFids: array<u32, ${TILE_EMBED * FEATURE_COUNT}>;
var<workgroup> embScales: array<f32, ${TILE_EMBED * FEATURE_COUNT}>;
var<workgroup> embVals: array<f32, ${TILE_EMBED * width}>;
var<workgroup> embInvRms: array<f32, ${TILE_EMBED}>;

@compute @workgroup_size(${width})
fn embed(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let baseToken = wid.x * TILE_E;
  let c = lid.x;
  let totalFeats = TILE_E * FEATURE_COUNT;
  for (var idx = c; idx < totalFeats; idx += W) {
    let b = idx / FEATURE_COUNT;
    let f = idx % FEATURE_COUNT;
    let t = baseToken + b;
    if (t < doc.tokenCount) {
      let fid = features[t * FEATURE_COUNT + f];
      embFids[idx] = fid;
      embScales[idx] = f32Params[EMB_SCALE_OFF + fid];
    } else {
      embFids[idx] = 0u;
      embScales[idx] = 0.0;
    }
  }
  workgroupBarrier();

  let wordIdx = c >> 2u;
  let bitShift = (c & 3u) * 8u;
  for (var b = 0u; b < TILE_E; b += 1u) {
    let t = baseToken + b;
    if (t < doc.tokenCount) {
      var sum = 0.0;
      let fBase = b * FEATURE_COUNT;
      for (var f = 0u; f < FEATURE_COUNT; f += 1u) {
        let packed = i8Weights[embFids[fBase + f] * W4 + wordIdx];
        sum += f32(extractBits(i32(packed), bitShift, 8u)) * embScales[fBase + f];
      }
      embVals[b * W + c] = sum;
    } else {
      embVals[b * W + c] = 0.0;
    }
  }
  workgroupBarrier();

  if (c < TILE_E) {
    var sq = 0.0;
    let rowBase = c * W;
    for (var i = 0u; i < W; i += 1u) {
      let v = embVals[rowBase + i];
      sq += v * v;
    }
    embInvRms[c] = inverseSqrt(sq / f32(W) + 1e-5);
  }
  workgroupBarrier();

  let totalVecs = TILE_E * W4;
  for (var idx = c; idx < totalVecs; idx += W) {
    let b = idx / W4;
    let c4 = idx % W4;
    let t = baseToken + b;
    if (t < doc.tokenCount) {
      let inv = embInvRms[b];
      let vBase = b * W + c4 * 4u;
      let nBase = EMB_NORM_OFF + c4 * 4u;
      stateA[t * W4 + c4] = vec4<f32>(
        embVals[vBase] * inv * f32Params[nBase],
        embVals[vBase + 1u] * inv * f32Params[nBase + 1u],
        embVals[vBase + 2u] * inv * f32Params[nBase + 2u],
        embVals[vBase + 3u] * inv * f32Params[nBase + 3u],
      );
    }
  }
}

var<workgroup> convTile: array<vec4<f32>, ${TILE_TOKENS * w4}>;
var<workgroup> convVals: array<f32, ${TILE_TOKENS * width}>;
var<workgroup> convInvRms: array<f32, ${TILE_TOKENS}>;

@compute @workgroup_size(${width})
fn conv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let baseToken = wid.x * TILE_T;
  let oc = lid.x;
  let readA = layer.readFromA == 1u;
  let dil = i32(layer.dilation);
  let totalTokens = i32(doc.tokenCount);

  var acc: array<f32, ${TILE_TOKENS}>;
  for (var b = 0u; b < TILE_T; b += 1u) {
    acc[b] = 0.0;
  }

  let totalTileVecs = TILE_T * W4;
  for (var k = 0u; k < 3u; k += 1u) {
    let shift = (i32(k) - 1) * dil;
    for (var idx = oc; idx < totalTileVecs; idx += W) {
      let b = idx / W4;
      let c4 = idx % W4;
      let pos = i32(baseToken + b) + shift;
      if (pos >= 0 && pos < totalTokens) {
        let raw = readState4(u32(pos), c4, readA);
        if (k == 1u) {
          let vBase = b * W + c4 * 4u;
          convVals[vBase] = raw.x;
          convVals[vBase + 1u] = raw.y;
          convVals[vBase + 2u] = raw.z;
          convVals[vBase + 3u] = raw.w;
        }
        convTile[idx] = silu4(raw);
      } else {
        if (k == 1u) {
          let vBase = b * W + c4 * 4u;
          convVals[vBase] = 0.0;
          convVals[vBase + 1u] = 0.0;
          convVals[vBase + 2u] = 0.0;
          convVals[vBase + 3u] = 0.0;
        }
        convTile[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    let wBase = layer.weightOffsetU32 + (oc * 3u + k) * W4;
    for (var ic4 = 0u; ic4 < W4; ic4 += 1u) {
      let w4 = vec4<f32>(unpack4xI8(i8Weights[wBase + ic4]));
${convDotLines}
    }
    workgroupBarrier();
  }

  let scale = f32Params[layer.scaleOffsetF32 + oc];
  let bias = f32Params[layer.biasOffsetF32 + oc];

  for (var b = 0u; b < TILE_T; b += 1u) {
    let t = baseToken + b;
    let idx = b * W + oc;
    if (t < doc.tokenCount) {
      convVals[idx] = convVals[idx] + acc[b] * scale + bias;
    } else {
      convVals[idx] = 0.0;
    }
  }
  workgroupBarrier();

  if (oc < TILE_T) {
    var sq = 0.0;
    let rowBase = oc * W;
    for (var c = 0u; c < W; c += 1u) {
      let v = convVals[rowBase + c];
      sq += v * v;
    }
    convInvRms[oc] = inverseSqrt(sq / f32(W) + 1e-5);
  }
  workgroupBarrier();

  for (var idx = oc; idx < totalTileVecs; idx += W) {
    let b = idx / W4;
    let c4 = idx % W4;
    let t = baseToken + b;
    if (t < doc.tokenCount) {
      let inv = convInvRms[b];
      let vBase = b * W + c4 * 4u;
      let nBase = layer.normOffsetF32 + c4 * 4u;
      let out4 = vec4<f32>(
        convVals[vBase] * inv * f32Params[nBase],
        convVals[vBase + 1u] * inv * f32Params[nBase + 1u],
        convVals[vBase + 2u] * inv * f32Params[nBase + 2u],
        convVals[vBase + 3u] * inv * f32Params[nBase + 3u],
      );
      if (readA) {
        stateB[t * W4 + c4] = out4;
      } else {
        stateA[t * W4 + c4] = out4;
      }
    }
  }
}

var<workgroup> clsTile: array<vec4<f32>, ${TILE_CLASSIFY * w4}>;

@compute @workgroup_size(32)
fn classify(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let baseToken = wid.x * TILE_C;
  let tid = lid.x;
  let finalInA = (${CONV_LAYERS}u & 1u) == 0u;
  let totalTileVecs = TILE_C * W4;

  for (var idx = tid; idx < totalTileVecs; idx += 32u) {
    let b = idx / W4;
    let c4 = idx % W4;
    let t = baseToken + b;
    if (t < doc.tokenCount) {
      clsTile[idx] = silu4(readState4(t, c4, finalInA));
    } else {
      clsTile[idx] = vec4<f32>(0.0);
    }
  }
  workgroupBarrier();

  if (tid < CLASS_COUNT) {
    let bias = f32Params[CLS_BIAS_OFF + tid];
    var acc: array<f32, ${TILE_CLASSIFY}>;
    for (var b = 0u; b < TILE_C; b += 1u) {
      acc[b] = bias;
    }
    let wBase = CLS_WEIGHT_OFF + tid * W;
    for (var c4 = 0u; c4 < W4; c4 += 1u) {
      let base = wBase + c4 * 4u;
      let w4 = vec4<f32>(f32Params[base], f32Params[base + 1u], f32Params[base + 2u], f32Params[base + 3u]);
${clsDotLines}
    }
    for (var b = 0u; b < TILE_C; b += 1u) {
      let t = baseToken + b;
      if (t < doc.tokenCount) {
        logits[t * CLASS_COUNT + tid] = acc[b];
      }
    }
  }
}
`;
}
