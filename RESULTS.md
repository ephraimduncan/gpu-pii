# Measured results

## Conclusion

The complete scratch-training and hardware-WebGPU path works. Detection quality supports experimental use only.

**Warning:** Do not use this model to authorize release of sensitive text. The challenge results show missed PII, broken boundaries, and ordinary-text false positives.

The filtered public synthetic set gives 94.82% exact-entity F1. The small, agent-authored challenge set gives only 41.38%.

These scores do not establish general real-world accuracy. The shape baseline is stronger than the neural model on the unfamiliar identifier examples.

## Selected model and training

- Artifact: `public/model.bin`.
- SHA-256: `6f40a1f500e328ae0a9b5987c1eeb01565f4e54a8469a56cdaf1f3180645e919`.
- Parameters: 455,345.
- Weights: 1,821,380 bytes, unchanged FP32.
- Checkpoint: `artifacts/model.pt`, epoch 8.
- Training: PyTorch 2.8.0 on Apple MPS, seed 1729.
- Corpus: 36,000 training documents, 42,269 training windows, and 3,000 validation documents.

Every learned parameter starts from random initialization. There are no pretrained embeddings, pretrained encoders, imported weights, or distillation targets.

Validation macro exact-entity F1 selects the checkpoint. The selected run completed 13 epochs and stopped after five epochs without a better score.

The initial run reached 88.84% validation macro F1. Validation errors showed split spans around unfamiliar address words and obfuscated email domains.

Training-only token-hash dropout increased validation macro F1 to 94.61%. Address F1 increased from 62.83% to 86.78%, and email F1 from 77.67% to 98.41%.

The adjustment did not add inference parameters, semantic regex corrections, or browser operations. Final-test labels did not select the model.

Evidence: [selected training](reports/training.json), [initial training](reports/training-first.json), and [initial validation errors](reports/validation-first.json).

## Evaluation method

An exact match requires the correct label, start, and end. A wrong boundary counts as a false positive and a false negative.

The public-source score excludes predictions and gold spans that overlap uncertain regions. It is not a score for unrestricted detection across every source character.

The public source is independently produced synthetic data. The generator and challenge labels are agent-authored synthetic data. None of these evaluations is human-reviewed.

The challenge set was frozen before training. It contains unfamiliar contexts, short forms, punctuation, multiline text, and difficult negative examples.

The public split uses exact-document and delexicalized-family isolation. Generated splits use different templates, entity pools, and seeds.

These controls remove exact normalized family matches. They do not prove the absence of every semantic near-duplicate in the public source.

The source card states 100,000 records. The pinned files contain 100,000 rows per split. Actual source counts and exclusions appear in [reports/data.json](reports/data.json).

### Summary

| Set | Documents | Gold entities | Precision % | Recall % | Micro F1 % | Macro F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Filtered public synthetic | 2,000 | 4,804 | 92.94 | 96.77 | 94.82 | 95.89 |
| Held-out generator | 1,000 | 1,028 | 95.28 | 96.21 | 95.74 | 95.90 |
| Agent-authored challenges | 52 | 35 | 34.62 | 51.43 | 41.38 | 40.93 |

### Per-category results

Gold and predicted counts include only eligible spans. Baseline columns compare the same category, documents, masks, and exact boundaries.

#### Filtered public synthetic

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PERSON | 1894 | 2010 | 89.05 | 94.51 | 91.70 | Not implemented |
| EMAIL | 1164 | 1191 | 96.81 | 99.05 | 97.92 | 93.24 |
| PHONE | 481 | 489 | 96.93 | 98.54 | 97.73 | 80.79 |
| ADDRESS | 341 | 363 | 88.98 | 94.72 | 91.76 | Not implemented |
| DATE_OF_BIRTH | 333 | 340 | 97.06 | 99.10 | 98.07 | 56.16 |
| US_SSN | 117 | 124 | 94.35 | 100.00 | 97.10 | 100.00 |
| PAYMENT_CARD | 262 | 266 | 95.11 | 96.56 | 95.83 | 88.19 |
| IP_ADDRESS | 212 | 219 | 95.43 | 98.58 | 96.98 | 99.53 |

#### Held-out generator

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PERSON | 129 | 147 | 73.47 | 83.72 | 78.26 | Not implemented |
| EMAIL | 129 | 129 | 100.00 | 100.00 | 100.00 | 100.00 |
| PHONE | 129 | 129 | 96.90 | 96.90 | 96.90 | 100.00 |
| ADDRESS | 128 | 129 | 98.45 | 99.22 | 98.83 | Not implemented |
| DATE_OF_BIRTH | 128 | 130 | 96.92 | 98.44 | 97.67 | 0.00 |
| US_SSN | 129 | 118 | 100.00 | 91.47 | 95.55 | 78.30 |
| PAYMENT_CARD | 128 | 128 | 100.00 | 100.00 | 100.00 | 100.00 |
| IP_ADDRESS | 128 | 128 | 100.00 | 100.00 | 100.00 | 100.00 |

#### Agent-authored challenges

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PERSON | 5 | 9 | 55.56 | 100.00 | 71.43 | Not implemented |
| EMAIL | 4 | 5 | 20.00 | 25.00 | 22.22 | 100.00 |
| PHONE | 4 | 7 | 28.57 | 50.00 | 36.36 | 85.71 |
| ADDRESS | 4 | 5 | 60.00 | 75.00 | 66.67 | Not implemented |
| DATE_OF_BIRTH | 4 | 12 | 16.67 | 50.00 | 25.00 | 0.00 |
| US_SSN | 4 | 4 | 75.00 | 75.00 | 75.00 | 75.00 |
| PAYMENT_CARD | 4 | 3 | 0.00 | 0.00 | 0.00 | 100.00 |
| IP_ADDRESS | 6 | 7 | 28.57 | 33.33 | 30.77 | 100.00 |

### Baseline scope

The baseline uses explicit identifier patterns. Email patterns include the documented obfuscation forms. The Python standard library validates IP candidates.

Phone and SSN patterns have limited regional and separator coverage. Birth-date patterns recognize only ISO dates after `DOB: ` or `born on `.

The baseline does not implement PERSON or ADDRESS. Thus, its full-taxonomy aggregate is not evidence that neural detection beats a complete rule-based system.

The neural model adds name and address detection and recognizes more birth-date contexts in the synthetic corpus. It does not consistently beat identifier patterns.

The all-negative baseline has zero recall and zero F1 on each set. It has no false positives.

The browser never invokes these baselines. Every browser prediction comes from neural logits and BIO decoding.

### Errors and negative examples

| Set | False positives | Missed exact entities | Boundary-overlap predictions | Missed with no overlap | Negative documents | Negative documents with false positives | Ignored predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Filtered public synthetic | 353 | 155 | 123 | 62 | 342 | 14 | 3654 |
| Held-out generator | 49 | 39 | 49 | 11 | 143 | 0 | 0 |
| Agent-authored challenges | 34 | 17 | 15 | 3 | 20 | 8 | 0 |

Public negative documents have no eligible target labels. They can still contain masked annotations. They are not confirmed PII-free documents.

Boundary-overlap counts describe predicted fragments, not distinct missed entities. One missed gold span can have several fragments.

The public evaluation excludes 3,654 predictions in uncertain regions. Public annotation noise and the closed-world assumption limit interpretation of its high score.

Observed challenge failures include:

- Split email spans around `+` and obfuscation words.
- Missing phone extensions and wrong labels for dot-separated phone numbers.
- A trailing line break inside an address prediction.
- Ordinary meeting dates marked as birth dates.
- All four challenge payment-card entities missed as exact spans.
- Ports and brackets included in IP predictions.
- No detection of `::1` and `fe80::1` in one short sentence.
- MAC addresses and elapsed times marked as IP fragments.

The demo also splits `123-45-6789` and marks part of an ordinary meeting date. The separate consumer detects its email but also marks the `Email` label.

The screenshots preserve these errors. They do not present a corrected or filtered result. Full counts and examples appear in [reports/quality.json](reports/quality.json).

## Browser correctness

The final artifact passed these checks on actual hardware-backed WebGPU:

- Python and TypeScript token features and original UTF-16 ranges agree.
- GPU and PyTorch argmax labels agree across six fixtures, including a long input.
- Chunked GPU logits agree with whole-document PyTorch logits.
- Long-input boundary and final email spans remain present.
- Concurrent calls keep separate results.
- Missing, corrupt, truncated, and invalid manifests or weights return explicit errors.
- Disposed detectors and real device loss return errors, including for empty input.
- Network-disabled inference works after model assets load.
- A separate plain HTML consumer imports `dist/lib/gpu-pii.js` and runs without development source imports.
- The demo worker processes text, preserves Unicode, and renders HTML-shaped input as text.
- Native pointer input works, and the 390-pixel layout has no horizontal overflow.

The maximum absolute GPU logit error was 0.0000095367. The permitted tolerance was `0.002 + 0.0002 × abs(reference)` per logit.

The tolerance accounts for FP32 accumulation order. The observed error is much smaller, and every fixture argmax agrees.

The Python suite has 19 passing tests. The Bun suite has 6 passing tests. TypeScript checks, the production demo build, and the library build passed.

Evidence: [GPU checks and benchmark](reports/browser.json), [UI and consumer](reports/ui.json), [desktop image](reports/demo-desktop.png), and [mobile image](reports/demo-mobile.png).

## Browser performance

Measurement time: `2026-09-12T17:58:40.836Z`. Browser: `Chrome/150.0.7871.24`. Hardware: Apple M5 Pro, macOS Darwin 25.6.0.

WebGPU reported vendor `apple`, architecture `metal-3`, and `isFallbackAdapter=false`. Device and description strings were empty. This was not a software adapter.

The weights and kernels use FP32. There is no ONNX Runtime, WASM engine, or remote inference service in the runtime download.

### Complete asset size

| Download | Bytes | Gzip estimate | Brotli estimate |
| --- | ---: | ---: | ---: |
| Weights | 1,821,380 | 1,690,317 | 1,671,197 |
| Complete demo | 1,848,525 | 1,700,873 | 1,680,178 |
| Reusable ES module | 20,838 | 6,597 | 5,760 |

The complete demo includes HTML, CSS, JavaScript, the worker, manifest, and weights. No external font or inference-library download is necessary.

The standalone integration needs its ES module, manifest, and weights. Type declarations are development assets, not browser downloads.

Gzip and Brotli values are offline compression measurements. Recorded browser transfers include compressed text assets and uncompressed weights. Test fixtures and benchmark pages are not demo downloads.

### Startup and first inference

| Measurement | Samples | Median ms | P95 ms |
| --- | ---: | ---: | ---: |
| Complete demo startup | 5 | 27.20 | 62.40 |
| Detector initialization | 5 | 9.50 | 10.20 |
| First inference after initialization | 5 | 0.70 | 1.30 |

Complete startup includes navigation, all demo assets, worker startup, model fetch and digest verification, GPU initialization, and the ready message.

The runner clears HTTP caches before each complete-startup sample. It does not restart the browser or clear the hardware driver cache.

These are local-server, cold-HTTP measurements, not cold-operating-system or internet-download measurements. The first-inference metric excludes initialization.

### Warm end-to-end inference

Each case has one warm-up and 30 measured calls. Times include token preparation, GPU transfers, kernel work, readback, and span decoding.

| Format | UTF-16 units | Tokens | Median ms | P90 ms | P95 ms | Maximum ms | Million units/s at median | Sampled page heap MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 128 | 63 | 0.50 | 0.60 | 0.60 | 0.90 | 0.256 | 24.00 |
| prose | 1,024 | 536 | 1.40 | 1.50 | 1.90 | 2.50 | 0.731 | 25.04 |
| prose | 8,192 | 4,330 | 6.70 | 7.70 | 10.60 | 10.80 | 1.223 | 27.86 |
| prose | 32,768 | 17,318 | 31.50 | 35.20 | 35.40 | 37.20 | 1.040 | 35.03 |
| structured | 128 | 74 | 0.40 | 0.50 | 0.80 | 1.70 | 0.320 | 7.81 |
| structured | 1,024 | 609 | 1.30 | 1.60 | 2.00 | 2.20 | 0.788 | 17.03 |
| structured | 8,192 | 4,889 | 7.20 | 9.10 | 9.30 | 10.10 | 1.138 | 20.94 |
| structured | 32,768 | 19,563 | 28.60 | 38.50 | 38.70 | 39.70 | 1.146 | 30.08 |
| unicode | 128 | 64 | 0.30 | 0.40 | 0.40 | 0.40 | 0.427 | 17.41 |
| unicode | 1,024 | 511 | 0.80 | 0.90 | 0.90 | 1.10 | 1.280 | 33.38 |
| unicode | 8,192 | 4,095 | 4.80 | 5.70 | 6.20 | 6.20 | 1.707 | 33.38 |
| unicode | 32,768 | 16,385 | 17.90 | 37.40 | 37.90 | 39.40 | 1.831 | 39.09 |

The runtime owns 2,099,924 GPU-buffer bytes, or 2.00 MiB, at every measured length. It reuses fixed-size buffers across windows.

Page-heap values are the largest samples after measured calls. They include the benchmark harness, fixtures, and garbage that the browser did not yet collect.

They are not isolated detector memory or exact peak memory. GPU driver allocations, browser-process totals, and compositor memory are unavailable.

Browser timers have limited resolution. These short-run distributions are not performance guarantees for other machines or browsers. Raw samples appear in [reports/browser.json](reports/browser.json).

## Limits and unverified environments

The initial scope is English and the regional formats in [README.md](README.md). Unicode offsets do not establish multilingual accuracy.

The browser rejects inputs longer than 1,000,000 UTF-16 units. It does not silently truncate them. Long-input tests prove chunk behavior, not million-character latency.

Safari, Firefox, Android, iOS, discrete GPUs, software WebGPU, and slower hardware were not measured. Their compatibility and performance remain unverified.

There is no human-reviewed or private real-world evaluation. The source masking policy cannot prove that all remaining unlabeled source text is truly negative.

The model is useful as a complete local research implementation. The evidence does not support automatic anonymization or reliable general-purpose PII detection.

