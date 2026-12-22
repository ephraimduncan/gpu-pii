import { createDetector } from "../src/index";

const LENGTHS = [128, 1_024, 8_192, 32_768] as const;
const REPEATS = 10;
const TEXT = "This public benchmark passage contains ordinary words for local timing. It has no private identifiers. ";

type Timing = {
  readonly codeUnits: number;
  readonly medianMilliseconds: number;
  readonly p95Milliseconds: number;
};

/** Progress and results from the isolated browser timing worker. */
export type BenchmarkReply =
  | { readonly kind: "progress"; readonly message: string }
  | { readonly kind: "result"; readonly loadMilliseconds: number; readonly timings: ReadonlyArray<Timing>; readonly adapter: string }
  | { readonly kind: "error"; readonly message: string };

const send = (reply: BenchmarkReply): void => postMessage(reply);

self.onmessage = async ({ data }: MessageEvent<unknown>) => {
  if (
    typeof data !== "object"
    || data === null
    || !("kind" in data)
    || data.kind !== "run"
    || !("modelUrl" in data)
    || typeof data.modelUrl !== "string"
  ) return;

  send(await run(data.modelUrl));
};

async function run(modelUrl: string): Promise<BenchmarkReply> {
  send({ kind: "progress", message: "Loading and verifying the model…" });
  const loadStart = performance.now();
  const loaded = await createDetector({ modelUrl });
  const loadMilliseconds = performance.now() - loadStart;
  if (!loaded.ok) return { kind: "error", message: loaded.error.message };

  const detector = loaded.value;
  try {
    const timings: Timing[] = [];
    for (const codeUnits of LENGTHS) {
      const text = TEXT.repeat(Math.ceil(codeUnits / TEXT.length)).slice(0, codeUnits);
      send({ kind: "progress", message: `Warming up ${codeUnits.toLocaleString()} UTF-16 units…` });
      const warmup = await detector.detect(text);
      if (!warmup.ok) return { kind: "error", message: warmup.error.message };

      const samples: number[] = [];
      for (let repeat = 1; repeat <= REPEATS; repeat += 1) {
        send({ kind: "progress", message: `Measuring ${codeUnits.toLocaleString()} units · ${repeat}/${REPEATS}` });
        const start = performance.now();
        const result = await detector.detect(text);
        const elapsed = performance.now() - start;
        if (!result.ok) return { kind: "error", message: result.error.message };
        samples.push(elapsed);
      }
      samples.sort((a, b) => a - b);
      timings.push({
        codeUnits,
        medianMilliseconds: median(samples),
        p95Milliseconds: samples[Math.ceil(samples.length * 0.95) - 1] ?? 0,
      });
    }
    const { vendor, architecture, device, fallback } = detector.info.adapter;
    const name = [vendor, architecture, device].filter(Boolean).join(" · ");
    const adapter = `${name || "Adapter details withheld by browser"}${fallback ? " · fallback adapter" : ""}`;
    return { kind: "result", loadMilliseconds, timings, adapter };
  } finally {
    detector.dispose();
  }
}

function median(sorted: ReadonlyArray<number>): number {
  const left = sorted[Math.floor((sorted.length - 1) / 2)] ?? 0;
  const right = sorted[Math.ceil((sorted.length - 1) / 2)] ?? 0;
  return (left + right) / 2;
}
