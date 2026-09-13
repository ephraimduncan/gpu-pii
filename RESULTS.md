# Measured results

This report describes the original 20-run capacity segment, not the current model.
Later experiment results are in `runs/benchmark/result.json`. Linked reports and model files can change with later experiments.

## Conclusion

The 20-run capacity segment is complete. The retained model scores **74.67% unfamiliar-example exact-span F1**, compared with 64.10% before this segment.
The **90% accuracy target remains unmet**. Training accuracy, complete download, startup, warm latency, and browser correctness meet their benchmark requirements.

**Warning:** Do not use this model to authorize release of sensitive text. It misses PII and marks ordinary text.
The challenge set contains 35 eligible entities. The model misses 7 exact entities and returns 12 false positives.
It returns false positives on 5 of 20 negative challenge documents.

The filtered public synthetic test score is 97.76% F1. The held-out generator score is 97.11%.
These scores do not establish general real-world accuracy. All evaluation data is synthetic, and no evaluation is human-reviewed.

## Selected model and training

- Artifact: public/model.bin
- SHA-256: ec9d1a6a2cfb948b21bb59cfd6bd8976ad5b234ace2f333a05300d59a6dfa3c5
- Parameters: 979,793
- Weights: 3,919,172 bytes, unchanged FP32
- Architecture: 96-channel embeddings and five residual dilated convolutions
- Checkpoint: artifacts/model.pt, epoch 53 from 72 completed epochs
- Training: PyTorch 2.8.0 on Apple MPS, seed 1729, batch size 64
- Corpus: 36,000 training documents, 42,269 training windows, and 3,000 validation documents.

Every run starts all learned parameters from random initialization. There are no imported weights, pretrained embeddings, pretrained encoders, or distillation targets.
The selected initial-parameter SHA-256 is 86ff647658d8c2de8d5317bd47d49a9fa232623aa6d63557d667fd046aca57c2.
Validation macro exact-entity F1 selects the checkpoint within each run. The selected epoch has 97.51% validation macro F1.

Training replaces 50% of letter-token hashes with random hashes and applies 15% dropout to each convolution branch.
It uses AdamW, a 0.002 initial learning rate, 0.01 weight decay, and a declining learning-rate schedule.
The non-PII loss weight is 0.35. These defaults reproduce the selected configuration.
Neither hash replacement nor residual dropout runs during inference.

The export and WebGPU runtime derive tensor offsets, buffer sizes, shader dimensions, and dispatch counts from the validated model width.
No neural prediction receives semantic regex correction.

Evidence: [selected training](reports/training.json), [model manifest](public/model.json), and [design contract](DESIGN.md).

## Final target checks

| Measure | Retained result | Requirement | Result |
| --- | --- | --- | --- |
| Unfamiliar exact-span F1 | 74.67% | At least 90% | Not met |
| Training exact-span F1 | 99.80% | At least 99% | Pass |
| Complete download | 3,947,169 bytes | At most 5,000,000 bytes | Pass |
| Warm inference, 32,768 UTF-16 units, worst-format p95 | 39.00 ms | At most 50 ms | Pass |
| Complete startup, median | 32.10 ms | At most 100 ms | Pass |

The unfamiliar metric is the lowest micro or macro F1 across public validation, generated validation, and challenges.
The training metric is the lower of training micro and macro F1. Challenge micro F1 determines this model's unfamiliar score.
The canonical command is `bash autoresearch.sh`. Exit zero means measurement succeeded, not that every target passed.
The final report records `targets_met=0`.

Evidence: [final benchmark](reports/benchmark.json), [full research workload scores](reports/benchmark-quality.json), and [all capacity trials](reports/capacity.json).

## Bounded capacity research

This segment completed 20 scratch-training runs and then stopped. No more training started after the cap.
It tested widths 64, 80, 96, 104, 112, and 116, with 48 to 96 epochs.
The largest measured complete download was 4,902,880 bytes. Thus, this segment used substantially more of the permitted download size.

The benchmark, data, labels, masks, scoring, and targets remained unchanged.
Each run selected its epoch through validation. Candidate retention required a higher unfamiliar score and all other benchmark gates.
The two long-input failures were rejected, regardless of their CPU scores. Trial 15 is the final selection.
The earlier model and research history remain preserved. Local logs and snapshots are under the ignored `runs/capacity/` directory.
There was no paid compute or external publication.

| Run | Width | Epochs | Batch | Residual dropout | Unfamiliar F1 % | Complete bytes | Disposition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 48 | 64 | 10.00% | 54.12 | 2517921 | Discarded |
| 2 | 80 | 48 | 64 | 10.00% | 51.22 | 3217185 | Discarded |
| 3 | 96 | 48 | 64 | 10.00% | 64.20 | 3947169 | Kept, then superseded |
| 4 | 112 | 48 | 64 | 10.00% | 62.34 | 4707903 | Discarded |
| 5 | 64 | 96 | 64 | 10.00% | 60.24 (CPU only) | Not measured | Checks failed |
| 6 | 80 | 96 | 64 | 10.00% | 60.53 | 3217185 | Discarded |
| 7 | 96 | 96 | 64 | 10.00% | 65.00 | 3947169 | Kept, then superseded |
| 8 | 112 | 96 | 64 | 10.00% | 57.83 (CPU only) | Not measured | Checks failed |
| 9 | 104 | 72 | 64 | 10.00% | 47.73 | 4323707 | Discarded |
| 10 | 116 | 72 | 64 | 10.00% | 60.53 | 4902880 | Discarded |
| 11 | 80 | 72 | 64 | 5.00% | 61.54 | 3217185 | Discarded |
| 12 | 96 | 72 | 64 | 5.00% | 61.73 | 3947169 | Discarded |
| 13 | 112 | 72 | 64 | 5.00% | 62.65 | 4707903 | Discarded |
| 14 | 80 | 72 | 64 | 15.00% | 61.73 | 3217185 | Discarded |
| 15 | 96 | 72 | 64 | 15.00% | 74.67 | 3947169 | Selected |
| 16 | 112 | 72 | 64 | 15.00% | 59.52 | 4707903 | Discarded |
| 17 | 96 | 72 | 64 | 20.00% | 60.00 | 3947169 | Discarded |
| 18 | 112 | 72 | 64 | 20.00% | 61.73 | 4707903 | Discarded |
| 19 | 96 | 96 | 64 | 15.00% | 66.67 | 3947169 | Discarded |
| 20 | 96 | 72 | 32 | 15.00% | 54.32 | 3947169 | Discarded |

A larger architecture alone did not establish better accuracy. Most larger candidates scored worse than the preceding retained model.
The selected model increased the development score by 10.56 percentage points, but this does not establish reliable detection.

## Evaluation method

An exact match requires the correct label, start, and end. A wrong boundary counts as a false positive and a false negative.

The public-source score excludes predictions and gold spans that overlap uncertain regions. It is not a score for unrestricted detection across every source character.

The public source is independently produced synthetic data. The generator and challenge labels are agent-authored synthetic data. None of these evaluations is human-reviewed.

The frozen challenge set contains unfamiliar contexts, short forms, punctuation, multiline text, and difficult negatives.
It contributes to research selection, so it is development evidence rather than an independent final test.
The public and generated test files stayed outside this segment's selection loop. Earlier evaluations mean they are not new blind evidence.

The public split uses exact-document and delexicalized-family isolation. Generated splits use different templates, entity pools, and seeds.

These controls remove exact normalized family matches. They do not prove the absence of every semantic near-duplicate in the public source.

The source card states 100,000 records. The pinned files contain 100,000 rows per split. Actual source counts and exclusions appear in [reports/data.json](reports/data.json).

### Summary

| Set | Documents | Gold entities | Precision % | Recall % | Micro F1 % | Macro F1 % |
| --- | --- | --- | --- | --- | --- | --- |
| Filtered public synthetic | 2000 | 4804 | 96.97 | 98.56 | 97.76 | 98.45 |
| Held-out generator | 1000 | 1028 | 96.27 | 97.96 | 97.11 | 97.28 |
| Agent-authored challenges | 52 | 35 | 70.00 | 80.00 | 74.67 | 77.24 |

### Per-category results

Gold and predicted counts include only eligible spans. Baseline columns compare the same category, documents, masks, and exact boundaries.

#### Filtered public synthetic

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | --- | --- | --- | --- | --- | --- |
| PERSON | 1894 | 1951 | 94.52 | 97.36 | 95.92 | Not implemented |
| EMAIL | 1164 | 1165 | 99.57 | 99.66 | 99.61 | 93.24 |
| PHONE | 481 | 483 | 99.17 | 99.58 | 99.38 | 80.79 |
| ADDRESS | 341 | 352 | 94.89 | 97.95 | 96.39 | Not implemented |
| DATE_OF_BIRTH | 333 | 334 | 98.80 | 99.10 | 98.95 | 56.16 |
| US_SSN | 117 | 117 | 100.00 | 100.00 | 100.00 | 100.00 |
| PAYMENT_CARD | 262 | 265 | 97.74 | 98.85 | 98.29 | 88.19 |
| IP_ADDRESS | 212 | 216 | 98.15 | 100.00 | 99.07 | 99.53 |

#### Held-out generator

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | --- | --- | --- | --- | --- | --- |
| PERSON | 129 | 147 | 73.47 | 83.72 | 78.26 | Not implemented |
| EMAIL | 129 | 129 | 100.00 | 100.00 | 100.00 | 100.00 |
| PHONE | 129 | 129 | 100.00 | 100.00 | 100.00 | 100.00 |
| ADDRESS | 128 | 128 | 100.00 | 100.00 | 100.00 | Not implemented |
| DATE_OF_BIRTH | 128 | 128 | 100.00 | 100.00 | 100.00 | 0.00 |
| US_SSN | 129 | 129 | 100.00 | 100.00 | 100.00 | 78.30 |
| PAYMENT_CARD | 128 | 128 | 100.00 | 100.00 | 100.00 | 100.00 |
| IP_ADDRESS | 128 | 128 | 100.00 | 100.00 | 100.00 | 100.00 |

#### Agent-authored challenges

| Category | Gold | Predicted | Precision % | Recall % | Neural F1 % | Baseline F1 % |
| --- | --- | --- | --- | --- | --- | --- |
| PERSON | 5 | 7 | 71.43 | 100.00 | 83.33 | Not implemented |
| EMAIL | 4 | 3 | 66.67 | 50.00 | 57.14 | 100.00 |
| PHONE | 4 | 4 | 100.00 | 100.00 | 100.00 | 85.71 |
| ADDRESS | 4 | 5 | 80.00 | 100.00 | 88.89 | Not implemented |
| DATE_OF_BIRTH | 4 | 6 | 50.00 | 75.00 | 60.00 | 0.00 |
| US_SSN | 4 | 4 | 100.00 | 100.00 | 100.00 | 75.00 |
| PAYMENT_CARD | 4 | 3 | 100.00 | 75.00 | 85.71 | 100.00 |
| IP_ADDRESS | 6 | 8 | 37.50 | 50.00 | 42.86 | 100.00 |

### Baseline scope

The baseline uses explicit identifier patterns. Email patterns include the documented obfuscation forms. The Python standard library validates IP candidates.

Phone and SSN patterns have limited regional and separator coverage. Birth-date patterns recognize only ISO dates after `DOB: ` or `born on `.

The baseline does not implement PERSON or ADDRESS. Thus, its full-taxonomy aggregate is not evidence that neural detection beats a complete rule-based system.

The neural model adds name and address detection and recognizes more birth-date contexts in the synthetic corpus. It does not consistently beat identifier patterns.

The all-negative baseline has zero recall and zero F1 on each set. It has no false positives.

The browser never invokes these baselines. Every browser prediction comes from neural logits and BIO decoding.

### Errors and negative examples

| Set | False positives | Missed exact entities | Boundary-overlap predictions | Missed with no overlap | Negative documents | Negative documents with false positives | Ignored predictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Filtered public synthetic | 148 | 69 | 46 | 39 | 342 | 8 | 2550 |
| Held-out generator | 39 | 21 | 39 | 0 | 143 | 0 | 0 |
| Agent-authored challenges | 12 | 7 | 4 | 4 | 20 | 5 | 0 |

Public negative documents have no eligible target labels. They can still contain masked annotations. They are not confirmed PII-free documents.

Boundary-overlap counts describe predicted fragments, not distinct missed entities. One missed gold span can have several fragments.

The public evaluation excludes 2,550 predictions in uncertain regions. Annotation noise and incomplete negative labels limit interpretation of its high score.

Observed challenge failures include:

- An email split after its plus-addressing prefix
- An undetected `help at example dot com` email
- An ordinary issue date marked as a birth date
- An undetected birth date after `DOB=`
- An undetected 15-digit payment card
- A port included in an IPv4 span
- Missing or fragmented short IPv6 addresses
- False positives on city names, a MAC address, project names, and a domain without a mailbox.

The visible demo detects all eight category types but splits the example postal address before its ZIP code.
Its nine displayed spans preserve this boundary error. The separate consumer returns the exact `consumer@example.com` span without an extra label span.
The images and reports contain actual predictions, not corrected results. Full counts and examples appear in [reports/quality.json](reports/quality.json).

## Browser correctness

The final artifact passed these checks on actual hardware-backed WebGPU:

- Python and TypeScript token features and original UTF-16 ranges agree.
- GPU and PyTorch argmax labels agree across six fixtures, including a long input.
- Chunked GPU logits agree with whole-document PyTorch logits.
- Browser spans match Python spans on all 3,052 validation and challenge documents.
- Long-input boundary and final email spans remain present.
- Concurrent calls keep separate results.
- Missing, corrupt, truncated, and invalid manifests or weights return explicit errors.
- Disposed detectors and real device loss return errors, including for empty input.
- Network-disabled inference works after model assets load.
- A separate plain HTML consumer imports `dist/lib/gpu-pii.js` and runs without development source imports.
- Native pointer input activates the demo and consumer controls. The demo renders the retained model's results.

The maximum absolute GPU logit error was 0.00006103515625. The unchanged tolerance was `0.002 + 0.0002 * abs(reference)` per logit.

The tolerance accounts for FP32 accumulation order. The observed error is much smaller, and every fixture argmax agrees.

The Python suite has 19 passing tests. The Bun suite has 6 passing tests. TypeScript checks, the production demo build, and the library build passed.

Evidence: [GPU checks and benchmark](reports/browser.json), [UI and consumer](reports/ui.json), and [retained-model demo image](reports/demo-desktop.png).

## Browser performance

Measurement time: 2026-09-13T02:13:27.518Z. Browser: Chrome/150.0.7871.24. Hardware: Apple M5 Pro, macOS Darwin 25.6.0.

WebGPU reported vendor `apple`, architecture `metal-3`, and `isFallbackAdapter=false`. Device and description strings were empty. This was not a software adapter.

The weights and kernels use FP32. There is no ONNX Runtime, WASM engine, or remote inference service in the runtime download.

### Complete asset size

| Download | Bytes | Gzip estimate | Brotli estimate |
| --- | --- | --- | --- |
| Weights | 3919172 | 3625188 | 3587425 |
| Complete demo | 3947169 | 3635970 | 3596627 |
| Reusable ES module | 21715 | 6840 | 5995 |

The complete demo includes HTML, CSS, JavaScript, the worker, manifest, and weights. No external font or inference-library download is necessary.

The standalone integration requires 3,942,923 bytes for its ES module, manifest, and weights. Type declarations are development assets, not browser downloads.

Gzip and Brotli values are offline compression measurements. Actual transfers depend on server compression and caching. Test fixtures and benchmark pages are not demo downloads.

### Startup and first inference

| Measurement | Samples | Median ms | P95 ms |
| --- | --- | --- | --- |
| Complete demo startup | 5 | 32.10 | 135.40 |
| Detector initialization | 5 | 15.70 | 16.60 |
| First inference after initialization | 5 | 0.90 | 1.10 |

Complete startup includes navigation, all demo assets, worker startup, model fetch and digest verification, GPU initialization, and the ready message.

The runner clears HTTP caches before each complete-startup sample. It does not restart the browser or clear the hardware driver cache.

These are local-server, cold-HTTP measurements, not cold-operating-system or internet-download measurements. The first-inference metric excludes initialization.
The 100 ms startup target applies to the median, not p95.

### Warm end-to-end inference

Each case has one warm-up and 30 measured calls. Times include token preparation, GPU transfers, kernel work, readback, and span decoding.

| Format | UTF-16 units | Tokens | Median ms | P90 ms | P95 ms | Maximum ms | Million units/s at median | Sampled page heap MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prose | 128 | 63 | 0.70 | 0.90 | 1.00 | 1.10 | 0.183 | 46.63 |
| prose | 1024 | 536 | 2.10 | 2.80 | 3.20 | 4.80 | 0.488 | 46.63 |
| prose | 8192 | 4330 | 7.00 | 9.10 | 9.90 | 11.10 | 1.170 | 51.79 |
| prose | 32768 | 17318 | 31.10 | 34.30 | 34.50 | 35.20 | 1.054 | 59.58 |
| structured | 128 | 74 | 0.40 | 0.40 | 0.50 | 0.60 | 0.320 | 12.78 |
| structured | 1024 | 609 | 1.30 | 1.50 | 1.70 | 2.00 | 0.788 | 22.83 |
| structured | 8192 | 4889 | 9.20 | 9.90 | 10.20 | 10.80 | 0.890 | 22.83 |
| structured | 32768 | 19563 | 36.90 | 38.30 | 39.00 | 39.50 | 0.888 | 30.11 |
| unicode | 128 | 64 | 0.40 | 0.40 | 0.50 | 0.70 | 0.320 | 30.11 |
| unicode | 1024 | 511 | 1.20 | 1.30 | 1.50 | 1.60 | 0.853 | 30.11 |
| unicode | 8192 | 4095 | 8.20 | 8.70 | 9.20 | 9.30 | 0.999 | 32.45 |
| unicode | 32768 | 16385 | 31.40 | 33.70 | 34.40 | 35.10 | 1.044 | 39.11 |

The runtime owns 4,394,324 GPU-buffer bytes, or 4.19 MiB, at every measured length. It reuses fixed-size buffers across windows.

Page-heap values are the largest samples after measured calls. They include the benchmark harness, fixtures, and garbage that the browser did not yet collect.

They are not isolated detector memory or exact peak memory. GPU driver allocations, browser-process totals, and compositor memory are unavailable.

Browser timers have limited resolution. These short-run distributions are not performance guarantees for other machines or browsers. Raw samples appear in [reports/browser.json](reports/browser.json).

## Limits and unverified environments

The initial scope is English and the regional formats in [README.md](README.md). Unicode offsets do not establish multilingual accuracy.

The browser rejects inputs longer than 1,000,000 UTF-16 units. It does not silently truncate them. Long-input tests prove chunk behavior, not million-character latency.

Safari, Firefox, Android, iOS, discrete GPUs, software WebGPU, and slower hardware were not measured. Their compatibility and performance remain unverified.

There is no human-reviewed or private real-world evaluation. The source masking policy cannot prove that all remaining unlabeled source text is truly negative.

The model is useful as a complete local research implementation. The evidence does not support automatic anonymization or reliable general-purpose PII detection.

