# gpu-pii

An experimental PII detector trained from scratch with PyTorch. TypeScript and WebGPU run the model locally in the browser.
Input text and predictions stay on the device.

**Warning:** Do not use predictions as proof that text is safe to share. The model can miss sensitive text and mark ordinary text.

## Web app

Install Node.js 22.12 or later and Bun, then run:

```sh
bun install --frozen-lockfile
bun run dev
```

The live demo lists seven short example texts. Select one to load its text. The model marks entities as you type.
The texts are invented: a support email, a clinic intake form, a server log, an HR note, a group chat, an invoice, and meeting notes without personal information.
They are not from the training or test data. Each text has a note on its format and its edge cases.

The benchmark section shows exact-entity precision, recall, F1, false positives, and misses for 3,052 synthetic test documents.
The unfamiliar challenge set is `public/challenges.jsonl`: 52 short agent-written documents with unusual formats. Copy it to `data/challenges.jsonl` to evaluate it.
The scores in `public/benchmark.json` identify the measured model by SHA-256 and include the evaluation limits.
Select **Run on this device** for browser timings at four input lengths. These timings exclude model loading and warmup.
They are not a CPU comparison or evidence that text is safe to share.

For deployment:

```sh
bun run build
bun run preview --port 4173
```

Deploy `dist/` to a static host with HTTPS. WebGPU requires HTTPS or a trusted local origin such as `localhost`.
The model files in `public/` are necessary for inference. Python and training data are not necessary to run the web app.

The live app is at https://pii.ephraimduncan.com. To deploy to Cloudflare Workers, authenticate with `bunx wrangler login`, then run:

```sh
bunx wrangler deploy
```

Wrangler builds the app and deploys `dist/` to the custom domain.
The `public/_headers` file prevents Cloudflare from injecting an analytics script.

The build also writes a reusable ES module and TypeScript declarations to `dist/lib/`.
`createDetector({ modelUrl })` loads the model. `detector.detect(text)` returns a result with spans or an error.
Span offsets use UTF-16 code units with exclusive ends. Call `detector.dispose()` to release GPU resources.

## npm package

Install the package:

```sh
npm install gpu-pii
```

Copy `model.json` and `model.bin` from `node_modules/gpu-pii/public/` to the same directory on your static host.
Use HTTPS or `localhost` in a browser with WebGPU:

```js
import { createDetector } from "gpu-pii";

const result = await createDetector({ modelUrl: "/model.json" });
if (!result.ok) throw new Error(result.error.message);

const detector = result.value;
try {
  const prediction = await detector.detect("Contact alex@example.com.");
  if (!prediction.ok) throw new Error(prediction.error.message);
  console.log(prediction.value);
} finally {
  detector.dispose();
}
```

The package includes the ES module, TypeScript declarations, and model files. It does not include training data or the demo.

## Training

Install `uv`, then run:

```sh
uv sync --python 3.12 --frozen
uv run python -m training.data
uv run python -m training.train
uv run python -m training.export
uv run python -m training.evaluate
```

Training starts with random parameters, uses two-stage cross-entropy and INT8 quantization-aware linear-chain CRF training, and selects a checkpoint through validation macro F1.
The export writes packed INT8 weights and FP32 scales/CRF parameters (~614 KB) to `public/`. Git excludes downloaded data, training checkpoints, and generated reports.

The model detects names, email addresses, phone numbers, street addresses, birth dates, US Social Security numbers, payment cards, and IP addresses.
The initial scope is English text and common US formats. Evaluation data is synthetic and is not human-reviewed.

## Attribution

The engineering reference is [gpu-lexer](https://github.com/vercel-labs/gpu-lexer/tree/3bf10853186b20070096ed40d5986e0bf48742c1).
The public training source is [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Amy Steier, Andre Manoel, Alexa Haushalter, and Maarten Van Segbroeck. *Nemotron-PII: Synthesized Data for Privacy-Preserving AI*. NVIDIA, 2025.
The pipeline pins revision `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`, filters records, and remaps annotations.
