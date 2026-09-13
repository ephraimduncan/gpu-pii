# gpu-pii

An experimental, scratch-trained PII span detector for local browser use. Python and PyTorch train the model. TypeScript and WebGPU run it.

The browser sends no input text or predictions to a server. It downloads the model and application assets, then runs inference on the device.
The demo uses a worker so GPU work and text preparation do not block the interface.

**Warning:** Do not treat a prediction as guaranteed anonymization. The model can miss PII and can mark ordinary text.
The delivered model scores 97.76% exact-entity F1 on the filtered public synthetic test subset.
It scores 74.67% on the small, agent-authored challenge set. The 90% unfamiliar-example target remains unmet.
Use it for experiments and assisted review, not automatic release of sensitive text. Refer to [RESULTS.md](RESULTS.md) for the full results.

## Local use

Install Node.js 22.12 or later and Bun. Then run:

```sh
bun install --frozen-lockfile
bun run build
bun run preview --port 4173
```

Open `http://127.0.0.1:4173`. Select **Load example**, then **Detect PII**.
The delivered files in `public/model.json` and `public/model.bin` supply the trained model. Local use does not require Python or training data.

WebGPU requires HTTPS or a trusted local origin such as `localhost`. A browser without WebGPU returns an explicit error.
There is no CPU fallback or server inference. The measured browser and hardware are in [RESULTS.md](RESULTS.md).

For development, run `bun run dev`.

## Use in another application

The build writes the reusable ES module and TypeScript declarations to `dist/lib/`.
Serve that directory and the two model files from your application. Keep `model.bin` beside `model.json`.

```ts
import { createDetector } from "./lib/gpu-pii.js";

const loaded = await createDetector({ modelUrl: "/pii-model/model.json" });
if (!loaded.ok) {
  throw new Error(loaded.error.message);
}

const detector = loaded.value;
const result = await detector.detect("Email: hello@example.com");
if (!result.ok) {
  // A failure is not an empty prediction.
  throw new Error(result.error.message);
}

for (const span of result.value) {
  const value = "Email: hello@example.com".slice(span.start, span.end);
  // Use value locally. Do not send sensitive text to logging services.
}
detector.dispose();
```

`detect()` returns `{ ok: true, value: Span[] }` or `{ ok: false, error: { code, message } }`.
Each span contains `start`, `end`, and `label`. Offsets count UTF-16 code units, and `end` is exclusive.
The original string remains unchanged. Internal spaces, Unicode, punctuation, and line breaks retain their original positions.

A detector keeps its GPU pipelines, weights, and buffers resident. Reuse the detector across calls. Call `dispose()` when finished.
Concurrent calls share a serialized GPU queue. Callers retain separate text and output state.
`detector.info` reports the adapter, FP32 precision, and resident GPU buffer bytes plus the largest document readback allocated so far.

The runtime processes every token in overlapping windows. It decodes spans across window boundaries.
It submits all windows before it reads the complete document output from the GPU once.
Viterbi decoding rejects invalid BIO transitions across the complete document. It adds no entity-specific rules or learned parameters.
The explicit limit is 1,000,000 UTF-16 code units per call. Larger inputs return `INPUT_TOO_LARGE`, never partial results.

`dist/consumer.html` is a separate plain HTML application. It imports the built library without Vite source imports or a frontend framework.
The production consumer is available at `http://127.0.0.1:4173/consumer.html`.

## Taxonomy and scope

| Label | Boundary policy |
| --- | --- |
| `PERSON` | Explicit personal name, including internal spaces, apostrophes, and hyphens. Titles and surrounding punctuation are excluded. |
| `EMAIL` | Ordinary email and the trained `at`/`dot` or `[at]`/`[dot]` forms. |
| `PHONE` | Number and a directly attached `ext`, `ext.`, `extension`, or `x` suffix with its digits. |
| `ADDRESS` | Explicit street address and contiguous postal components, including internal separators and line breaks. |
| `DATE_OF_BIRTH` | A date with explicit birth context. Ordinary dates are not this category. |
| `US_SSN` | US Social Security number only. Other government IDs are outside scope. |
| `PAYMENT_CARD` | Card number only, excluding amounts, expiration dates, and security codes. |
| `IP_ADDRESS` | Explicit IPv4 or IPv6, including private ranges. Brackets, ports, and CIDR suffixes are excluded. |

The initial scope is English text, US postal formats, US identifiers, common telephone notation, and numeric or English-month birth dates.
The external corpus contains international examples, but this does not establish uniform regional coverage.
Unicode preservation does not establish multilingual detection quality. Exact tested results, difficult cases, and limitations appear in [RESULTS.md](RESULTS.md).

## Reproduce training

Install `uv`. Then run these commands from the repository root:

```sh
uv sync --python 3.12 --frozen
uv run python -m training.data
uv run python -m training.train
uv run python -m training.export
uv run python -m training.evaluate
```

The training command starts every learned parameter from random initialization. It does not load a pretrained checkpoint, encoder, tokenizer, or embedding.
The selected checkpoint is `artifacts/model.pt`. The browser export preserves FP32 weights without quantization.
The training report records the seed, initial parameter digest, data digests, epochs, validation scores, and selected epoch.
Different PyTorch backends can produce different floating-point results. A fixed seed does not promise identical training across hardware.

The default corpus contains 36,000 training documents and 3,000 validation documents.
Training adds 16,000 synthetic examples and 24,000 examples with replaced entities, for 76,000 training documents.
Entity replacement combines values and contexts from the public and generated training data.
Synthetic names include typographic apostrophes. Long training contexts use existing benign distractors.
The augmentation does not change the frozen corpus files.

Validation macro exact-entity F1 with the complete-document BIO decoder selects the checkpoint within each run.
Research compares candidates on the frozen benchmark described below.
The retained 96-channel model completed 72 epochs and selected epoch 72, with batch size 64 and seed 1729.

Training replaces 10% of letter-token hashes with random hashes and applies 15% dropout to convolution branches. Neither operation runs during inference.

[DATA.md](DATA.md) gives source attribution, the pinned revision, split rules, and masking policy.
[DESIGN.md](DESIGN.md) defines the model, tokenizer, annotation contract, and numerical tolerances.
Raw data stays under the ignored `data/` directory. [reports/data.json](reports/data.json) preserves the delivered corpus provenance.

## Automated checks and browser measurements

```sh
uv run python -m unittest discover -s tests -p 'test_*.py'
bun run test
bun run build
node scripts/assets.mjs
```

The asset script prepares corrupt and truncated model fixtures in `dist/`. It also records complete runtime size and compression estimates.

Start the production preview. Open `/browser.html` to run the GPU checks or benchmark from the browser.
The checks require the trained model and exercise the real GPU kernels. They do not mock neural predictions.

For an automated run, start a separate Chrome instance with a dedicated profile and a local debugging port.
Then pass its debugging endpoint to the native Chrome DevTools Protocol runner:

```sh
node scripts/browser-check.mjs http://127.0.0.1:4173 http://127.0.0.1:9222
```

The runner opens and closes its own tab. It compares GPU logits with PyTorch, measures latency distributions, and disables network access for an offline inference check.
Use a dedicated browser profile. The runner clears that browser's HTTP cache to measure complete demo startup.
The default output is `reports/browser.json`. Browser driver memory is not fully observable. Reports distinguish accounted buffers from unavailable memory counters.

## Repeatable research benchmark

Install the locked dependencies and prepare the corpus first. Start the production preview on port 4173 and a dedicated hardware-WebGPU Chrome on debugging port 9224.
Then run:

```sh
bash autoresearch.sh
```

`BENCHMARK_URL` and `BENCHMARK_CDP` can select different local endpoints. The benchmark does not download dependencies or data.
It rebuilds the current checkpoint export and application, then executes Python inference and real browser inference.
Each run also executes the Python and Bun suites and activates the built HTML consumer through native browser input.

The fixed workload includes all 36,000 training documents, 3,000 validation documents, and 52 project-authored challenge documents.
`evaluation/benchmark.json` pins the input digests and targets. Changed inputs cause failure rather than a silent benchmark change.
The primary metric, `unfamiliar_f1_pct`, is the lowest micro or macro exact-span F1 across public validation, generated validation, and challenges.
The training metric is the lower of training micro and macro exact-span F1. The targets are 90% and 99%, respectively.
Macro F1 gives each category equal weight. Detailed reports include category scores, boundary errors, missed spans, false alarms, and rule-based comparisons.

The browser must match Python spans on every validation and challenge document. The benchmark also requires numerical GPU parity and offline inference.
Size is the larger complete uncompressed demo or standalone download, with a maximum of 5,000,000 bytes.
The local speed targets are at most 50 ms for 95th-percentile warm inference on 32,768 characters and 100 ms for median startup.
These speed targets apply to the measured machine, not to every browser or device.
Three text formats, four input lengths, 30 warm calls per case, and five cold-cache demo starts provide the timing distributions.

Results appear in `runs/benchmark/result.json`, `quality.json`, and `browser.json`. `METRIC` lines appear only after successful execution of the complete workload.
Exit zero means that measurement succeeded, not that the model reached its targets. `targets_met=1` requires all quality, size, and speed targets.
Failures in inference, artifact matching, input digests, or hardware WebGPU produce a nonzero exit.

The challenge set now contributes to research selection. It is development evidence, not an independent final test.
The public and generated test files remain outside this loop. Earlier published test results are not new blind evidence.
No evaluation is human-reviewed. Source masking and the small challenge set limit the reliability claims.

The completed capacity segment ran 20 scratch-training trials, with complete downloads up to 4,902,880 bytes.
The retained model uses 96 channels and downloads 3,947,169 bytes with the complete demo.
Its final measured warm p95 is 39.0 ms at 32,768 UTF-16 units, with 32.1 ms median startup.
The final model passes the browser checks but still misses sensitive text and marks ordinary text.
[RESULTS.md](RESULTS.md) contains the final scores and limitations. [All 20 trials](reports/capacity.json) and the [final benchmark](reports/benchmark.json) preserve the measurements.

## Engineering reference and data attribution

The reference is [gpu-lexer at commit 3bf1085](https://github.com/vercel-labs/gpu-lexer/tree/3bf10853186b20070096ed40d5986e0bf48742c1).
This project applies its mechanical features, resident GPU resources, source offsets, and complete-runtime measurements to a different task.
It does not reuse gpu-lexer weights or its training objectives.

The public training source is [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Attribution: Amy Steier, Andre Manoel, Alexa Haushalter, and Maarten Van Segbroeck. *Nemotron-PII: Synthesized Data for Privacy-Preserving AI*. NVIDIA, 2025.
The pipeline filters and remaps source annotations. The controlled generator and challenge set are project-authored synthetic data, not human-reviewed evidence.
