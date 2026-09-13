const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const MAP_MODE_READ = 1;
const COMPUTE = 4;
const WINDOW_SIZE = 512;
const CORE_SIZE = 450;
const HALO_SIZE = 31;
const DOCUMENT_TOKEN_LIMIT = 1_000_000;
const FEATURE_COUNT = 6;
const VOCAB_SIZE = 8_744;
const CLASS_COUNT = 17;
const WORKGROUP_SIZE = 64;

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

/** One tensor's row-major location in the float32 model file. */
export type TensorLayout = {
  readonly shape: ReadonlyArray<number>;
  /** Offset from the start of the model file, in float elements. */
  readonly offset: number;
};

/** Parsed format-1 model metadata accepted by the GPU runtime. */
export type ModelManifest = {
  readonly format: 1;
  readonly architecture: {
    readonly vocabSize: 8_744;
    readonly embeddingSize: number;
    readonly hiddenSize: number;
    readonly featureCount: 6;
    readonly convKernelSize: 3;
    readonly convDilations: readonly [1, 2, 4, 8, 16];
    readonly classCount: 17;
    readonly windowSize: 512;
    readonly coreSize: 450;
    readonly haloSize: 31;
  };
  readonly labels: ReadonlyArray<string>;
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
  readonly precision: "float32";
  /** Peak bytes in resident buffers plus the largest document readback allocated so far. */
  readonly allocatedGpuBytes: number;
};

/** Resident WebGPU model used by the document-level detector and parity tools. */
export interface GpuRuntime {
  /** Adapter, precision, and peak accounted GPU memory. */
  readonly info: RuntimeInfo;

  /**
   * Run a complete token sequence and return row-major `[token, class]` FP32 logits.
   * Calls share fixed window buffers and run one at a time in arrival order.
   */
  logits(features: Uint32Array<ArrayBuffer>): Promise<Result<Float32Array<ArrayBuffer>>>;

  /** Reject new work and release the owned device after accepted work settles. */
  dispose(): void;
}

/**
 * Request a WebGPU device and upload a validated format-1 model.
 * No CPU fallback is used when WebGPU setup fails.
 */
export async function createGpuRuntime(
  manifest: ModelManifest,
  weights: Float32Array<ArrayBuffer>,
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

  const hiddenSize = manifest.architecture.hiddenSize;
  const buffers: GPUBuffer[] = [];
  device.pushErrorScope("validation");
  device.pushErrorScope("out-of-memory");
  let scopesOpen = true;
  try {
    const module = device.createShaderModule({ label: "gpu-pii format-1", code: shader(hiddenSize) });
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
        { binding: 2, visibility: COMPUTE, buffer: { type: "uniform" } },
        { binding: 3, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 5, visibility: COMPUTE, buffer: { type: "storage" } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const entryPoints = ["embed", "conv0", "conv1", "conv2", "conv3", "conv4", "classify"];
    const pipelines = await Promise.all(entryPoints.map((entryPoint) => device.createComputePipelineAsync({
      label: `gpu-pii ${entryPoint}`,
      layout: pipelineLayout,
      compute: { module, entryPoint },
    })));

    const makeBuffer = (label: string, size: number, usage: number): GPUBuffer => {
      const buffer = device.createBuffer({ label, size, usage });
      buffers.push(buffer);
      return buffer;
    };
    const weightBuffer = makeBuffer("gpu-pii weights", manifest.byteLength, STORAGE | COPY_DST);
    const featureBuffer = makeBuffer("gpu-pii features", WINDOW_SIZE * FEATURE_COUNT * 4, STORAGE | COPY_DST);
    const stateA = makeBuffer("gpu-pii state a", WINDOW_SIZE * hiddenSize * 4, STORAGE);
    const stateB = makeBuffer("gpu-pii state b", WINDOW_SIZE * hiddenSize * 4, STORAGE);
    const logitsBuffer = makeBuffer("gpu-pii logits", WINDOW_SIZE * CLASS_COUNT * 4, STORAGE | COPY_SRC);
    const readBuffer = makeBuffer("gpu-pii logits readback", WINDOW_SIZE * CLASS_COUNT * 4, MAP_READ | COPY_DST);
    const paramsBuffer = makeBuffer("gpu-pii parameters", 16, UNIFORM | COPY_DST);
    device.queue.writeBuffer(weightBuffer, 0, weights.buffer, weights.byteOffset, weights.byteLength);

    const bindGroup = device.createBindGroup({
      label: "gpu-pii resident buffers",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: featureBuffer } },
        { binding: 1, resource: { buffer: weightBuffer } },
        { binding: 2, resource: { buffer: paramsBuffer } },
        { binding: 3, resource: { buffer: stateA } },
        { binding: 4, resource: { buffer: stateB } },
        { binding: 5, resource: { buffer: logitsBuffer } },
      ],
    });
    await device.queue.onSubmittedWorkDone();
    const setupError = await popErrors(device);
    scopesOpen = false;
    if (setupError !== null) {
      for (const buffer of buffers) buffer.destroy();
      device.destroy();
      return gpuSetupFailure(setupError);
    }

    return {
      ok: true,
      value: runtime(device, adapter, pipelines, bindGroup, buffers, featureBuffer, paramsBuffer, logitsBuffer, readBuffer, hiddenSize),
    };
  } catch (cause) {
    const setupError = scopesOpen ? await popErrors(device).catch(() => null) : null;
    scopesOpen = false;
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
    return setupError === null
      ? fail("GPU_INITIALIZATION_FAILED", `WebGPU model setup failed: ${message(cause)}`)
      : gpuSetupFailure(setupError);
  }
}

function runtime(
  device: GPUDevice,
  adapter: GPUAdapter,
  pipelines: ReadonlyArray<GPUComputePipeline>,
  bindGroup: GPUBindGroup,
  buffers: ReadonlyArray<GPUBuffer>,
  featureBuffer: GPUBuffer,
  paramsBuffer: GPUBuffer,
  logitsBuffer: GPUBuffer,
  readBuffer: GPUBuffer,
  hiddenSize: number,
): GpuRuntime {
  let disposed = false;
  let destroyed = false;
  let lost: DetectorError | null = null;
  let tail = Promise.resolve();
  let signalLoss: (error: DetectorError) => void = () => {};
  const lossSignal = new Promise<DetectorError>((resolve) => {
    signalLoss = resolve;
  });
  const parameters = new Uint32Array(4);

  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    for (const buffer of buffers) buffer.destroy();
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
  const residentGpuBytes = buffers.reduce((total, buffer) => total + buffer.size, 0);
  const info = {
    adapter: {
      vendor: details.vendor,
      architecture: details.architecture,
      device: details.device,
      description: details.description,
      fallback: details.isFallbackAdapter,
    },
    precision: "float32" as const,
    allocatedGpuBytes: residentGpuBytes,
  };

  const run = (features: Uint32Array<ArrayBuffer>): Promise<Result<Float32Array<ArrayBuffer>>> => {
    if (disposed) return Promise.resolve(fail("DETECTOR_DISPOSED", "The detector has been disposed"));
    if (lost !== null) return Promise.resolve({ ok: false, error: lost });
    if (features.length % FEATURE_COUNT !== 0) {
      return Promise.resolve(fail("INVALID_FEATURES", "Feature data must contain six IDs per token"));
    }
    const tokenCount = features.length / FEATURE_COUNT;
    if (tokenCount > DOCUMENT_TOKEN_LIMIT) {
      return Promise.resolve(fail("INPUT_TOO_LARGE", `GPU input cannot exceed ${DOCUMENT_TOKEN_LIMIT} tokens`));
    }
    for (const feature of features) {
      if (feature >= VOCAB_SIZE) {
        return Promise.resolve(fail("INVALID_FEATURES", `Feature ID ${feature} is outside the model vocabulary`));
      }
    }

    const result = tail.then(() => infer(
      device,
      pipelines,
      bindGroup,
      featureBuffer,
      paramsBuffer,
      parameters,
      logitsBuffer,
      readBuffer,
      features,
      tokenCount,
      lossSignal,
      () => lost,
      hiddenSize,
      (bytes) => {
        info.allocatedGpuBytes = Math.max(info.allocatedGpuBytes, residentGpuBytes + bytes);
      },
    ));
    tail = result.then(() => undefined, () => undefined);
    return result;
  };

  return {
    info,
    logits: run,
    dispose(): void {
      if (disposed) return;
      disposed = true;
      void tail.then(destroy);
    },
  };
}

async function infer(
  device: GPUDevice,
  pipelines: ReadonlyArray<GPUComputePipeline>,
  bindGroup: GPUBindGroup,
  featureBuffer: GPUBuffer,
  paramsBuffer: GPUBuffer,
  parameters: Uint32Array<ArrayBuffer>,
  logitsBuffer: GPUBuffer,
  readBuffer: GPUBuffer,
  features: Uint32Array<ArrayBuffer>,
  tokenCount: number,
  lossSignal: Promise<DetectorError>,
  currentLoss: () => DetectorError | null,
  hiddenSize: number,
  recordTransientReadback: (bytes: number) => void,
): Promise<Result<Float32Array<ArrayBuffer>>> {
  const priorLoss = currentLoss();
  if (priorLoss !== null) return { ok: false, error: priorLoss };
  if (tokenCount === 0) return { ok: true, value: new Float32Array() };

  const byteLength = tokenCount * CLASS_COUNT * 4;
  if (byteLength > device.limits.maxBufferSize) {
    return fail(
      "INPUT_TOO_LARGE",
      `GPU output requires ${byteLength} bytes but this device allows ${device.limits.maxBufferSize}`,
    );
  }

  device.pushErrorScope("validation");
  device.pushErrorScope("out-of-memory");
  let scopesOpen = true;
  let outputBuffer = readBuffer;
  try {
    if (tokenCount > WINDOW_SIZE) {
      outputBuffer = device.createBuffer({
        label: "gpu-pii document logits readback",
        size: byteLength,
        usage: MAP_READ | COPY_DST,
      });
      recordTransientReadback(byteLength);
    }

    const submit = (coreStart: number, coreEnd: number, windowStart: number, windowEnd: number): void => {
      const windowTokenCount = windowEnd - windowStart;
      device.queue.writeBuffer(
        featureBuffer,
        0,
        features.buffer,
        features.byteOffset + windowStart * FEATURE_COUNT * 4,
        windowTokenCount * FEATURE_COUNT * 4,
      );
      parameters[0] = windowTokenCount;
      device.queue.writeBuffer(paramsBuffer, 0, parameters.buffer, parameters.byteOffset, parameters.byteLength);

      const encoder = device.createCommandEncoder({ label: "gpu-pii inference" });
      const pass = encoder.beginComputePass({ label: "gpu-pii inference" });
      for (let index = 0; index < pipelines.length; index += 1) {
        const pipeline = pipelines[index];
        if (pipeline === undefined) throw new Error("WebGPU pipeline set is incomplete");
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        const items = index === pipelines.length - 1
          ? windowTokenCount * CLASS_COUNT
          : windowTokenCount * hiddenSize;
        pass.dispatchWorkgroups(Math.ceil(items / WORKGROUP_SIZE));
      }
      pass.end();

      const coreByteLength = (coreEnd - coreStart) * CLASS_COUNT * 4;
      const sourceOffset = (coreStart - windowStart) * CLASS_COUNT * 4;
      encoder.copyBufferToBuffer(logitsBuffer, sourceOffset, outputBuffer, coreStart * CLASS_COUNT * 4, coreByteLength);
      device.queue.submit([encoder.finish()]);
    };

    if (tokenCount <= WINDOW_SIZE) {
      submit(0, tokenCount, 0, tokenCount);
    } else {
      for (let coreStart = 0; coreStart < tokenCount; coreStart += CORE_SIZE) {
        const coreEnd = Math.min(coreStart + CORE_SIZE, tokenCount);
        submit(
          coreStart,
          coreEnd,
          Math.max(0, coreStart - HALO_SIZE),
          Math.min(tokenCount, coreEnd + HALO_SIZE),
        );
      }
    }

    const outcome = await Promise.race([
      outputBuffer.mapAsync(MAP_MODE_READ, 0, byteLength).then(() => null),
      lossSignal,
    ]);
    if (outcome !== null) return { ok: false, error: outcome };

    const result = new Float32Array(tokenCount * CLASS_COUNT);
    result.set(new Float32Array(outputBuffer.getMappedRange(0, byteLength)));
    outputBuffer.unmap();

    const gpuError = await popErrors(device);
    scopesOpen = false;
    if (gpuError !== null) return gpuFailure(gpuError);
    const newLoss = currentLoss();
    return newLoss === null ? { ok: true, value: result } : { ok: false, error: newLoss };
  } catch (cause) {
    if (outputBuffer.mapState === "mapped") outputBuffer.unmap();
    const gpuError = scopesOpen ? await popErrors(device).catch(() => null) : null;
    scopesOpen = false;
    const deviceLoss = currentLoss();
    if (deviceLoss !== null) return { ok: false, error: deviceLoss };
    return gpuError === null
      ? fail("GPU_INFERENCE_FAILED", `WebGPU inference failed: ${message(cause)}`)
      : gpuFailure(gpuError);
  } finally {
    if (outputBuffer.mapState === "mapped") outputBuffer.unmap();
    if (outputBuffer !== readBuffer) outputBuffer.destroy();
    if (scopesOpen) await popErrors(device).catch(() => null);
  }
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

function shader(hiddenSize: number): string {
  return /* wgsl */ `
struct Params {
  tokenCount: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> features: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> stateA: array<f32>;
@group(0) @binding(4) var<storage, read_write> stateB: array<f32>;
@group(0) @binding(5) var<storage, read_write> logits: array<f32>;

const FEATURE_COUNT: u32 = 6u;
const HIDDEN_SIZE: u32 = ${hiddenSize}u;
const CLASS_COUNT: u32 = 17u;
const EMBEDDING_SIZE: u32 = 8744u * HIDDEN_SIZE;
const CONV_WEIGHTS: u32 = 3u * HIDDEN_SIZE * HIDDEN_SIZE;
const CONV_STRIDE: u32 = CONV_WEIGHTS + HIDDEN_SIZE;
const CLASSIFIER_START: u32 = EMBEDDING_SIZE + 5u * CONV_STRIDE;

fn source(index: u32, readA: bool) -> f32 {
  if (readA) { return stateA[index]; }
  return stateB[index];
}

fn conv(index: u32, dilation: u32, weightOffset: u32, biasOffset: u32, readA: bool) {
  if (index >= params.tokenCount * HIDDEN_SIZE) { return; }
  let token = index / HIDDEN_SIZE;
  let outputChannel = index % HIDDEN_SIZE;
  var sum = weights[biasOffset + outputChannel];
  for (var kernel = 0u; kernel < 3u; kernel += 1u) {
    let position = i32(token) + (i32(kernel) - 1) * i32(dilation);
    if (position >= 0 && position < i32(params.tokenCount)) {
      for (var inputChannel = 0u; inputChannel < HIDDEN_SIZE; inputChannel += 1u) {
        let inputIndex = u32(position) * HIDDEN_SIZE + inputChannel;
        let weightIndex = weightOffset + (outputChannel * HIDDEN_SIZE + inputChannel) * 3u + kernel;
        sum += source(inputIndex, readA) * weights[weightIndex];
      }
    }
  }
  let value = max(0.0, source(index, readA) + sum);
  if (readA) { stateB[index] = value; } else { stateA[index] = value; }
}

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.tokenCount * HIDDEN_SIZE) { return; }
  let token = index / HIDDEN_SIZE;
  let channel = index % HIDDEN_SIZE;
  var value = 0.0;
  for (var feature = 0u; feature < FEATURE_COUNT; feature += 1u) {
    value += weights[features[token * FEATURE_COUNT + feature] * HIDDEN_SIZE + channel];
  }
  stateA[index] = max(0.0, value);
}

@compute @workgroup_size(64)
fn conv0(@builtin(global_invocation_id) id: vec3<u32>) {
  conv(id.x, 1u, EMBEDDING_SIZE, EMBEDDING_SIZE + CONV_WEIGHTS, true);
}

@compute @workgroup_size(64)
fn conv1(@builtin(global_invocation_id) id: vec3<u32>) {
  conv(id.x, 2u, EMBEDDING_SIZE + CONV_STRIDE, EMBEDDING_SIZE + CONV_STRIDE + CONV_WEIGHTS, false);
}

@compute @workgroup_size(64)
fn conv2(@builtin(global_invocation_id) id: vec3<u32>) {
  conv(id.x, 4u, EMBEDDING_SIZE + 2u * CONV_STRIDE, EMBEDDING_SIZE + 2u * CONV_STRIDE + CONV_WEIGHTS, true);
}

@compute @workgroup_size(64)
fn conv3(@builtin(global_invocation_id) id: vec3<u32>) {
  conv(id.x, 8u, EMBEDDING_SIZE + 3u * CONV_STRIDE, EMBEDDING_SIZE + 3u * CONV_STRIDE + CONV_WEIGHTS, false);
}

@compute @workgroup_size(64)
fn conv4(@builtin(global_invocation_id) id: vec3<u32>) {
  conv(id.x, 16u, EMBEDDING_SIZE + 4u * CONV_STRIDE, EMBEDDING_SIZE + 4u * CONV_STRIDE + CONV_WEIGHTS, true);
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.tokenCount * CLASS_COUNT) { return; }
  let token = index / CLASS_COUNT;
  let category = index % CLASS_COUNT;
  var value = weights[CLASSIFIER_START + CLASS_COUNT * HIDDEN_SIZE + category];
  for (var channel = 0u; channel < HIDDEN_SIZE; channel += 1u) {
    value += stateB[token * HIDDEN_SIZE + channel] * weights[CLASSIFIER_START + category * HIDDEN_SIZE + channel];
  }
  logits[index] = value;
}
`;
}
