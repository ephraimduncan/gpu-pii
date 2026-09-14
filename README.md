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

For deployment:

```sh
bun run build
bun run preview --port 4173
```

Deploy `dist/` to a static host with HTTPS. WebGPU requires HTTPS or a trusted local origin such as `localhost`.
The model files in `public/` are necessary for inference. Python and training data are not necessary to run the web app.

The build also writes a reusable ES module and TypeScript declarations to `dist/lib/`.
`createDetector({ modelUrl })` loads the model. `detector.detect(text)` returns a result with spans or an error.
Span offsets use UTF-16 code units with exclusive ends. Call `detector.dispose()` to release GPU resources.

## Training

Install `uv`, then run:

```sh
uv sync --python 3.12 --frozen
uv run python -m training.data
uv run python -m training.train
uv run python -m training.export
uv run python -m training.evaluate
```

Training starts with random parameters and selects a checkpoint through validation scores.
The export writes FP32 weights to `public/`. Git excludes downloaded data, training checkpoints, and generated reports.

The model detects names, email addresses, phone numbers, street addresses, birth dates, US Social Security numbers, payment cards, and IP addresses.
The initial scope is English text and common US formats. Evaluation data is synthetic and is not human-reviewed.

## Attribution

The engineering reference is [gpu-lexer](https://github.com/vercel-labs/gpu-lexer/tree/3bf10853186b20070096ed40d5986e0bf48742c1).
The public training source is [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Amy Steier, Andre Manoel, Alexa Haushalter, and Maarten Van Segbroeck. *Nemotron-PII: Synthesized Data for Privacy-Preserving AI*. NVIDIA, 2025.
The pipeline pins revision `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`, filters records, and remaps annotations.
