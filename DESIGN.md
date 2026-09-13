# Design and evaluation contract

## Reference

The engineering reference is gpu-lexer at commit `3bf10853186b20070096ed40d5986e0bf48742c1`.
Its mechanical segmentation, learned sparse features, resident GPU resources, original UTF-16 offsets, and full-runtime measurements transfer to this task.
Its lexical labels, weights, distillation, and warm-start training do not transfer.
This project uses no pretrained parameters or embeddings.

## Model format 1

A mechanical tokenizer emits letter/mark runs, ASCII digit runs, space/tab runs, CRLF or individual newlines, and individual remaining Unicode code points.
No token is discarded. A token has original start and end offsets.
Python offsets use Unicode code points. The browser API uses UTF-16 code units, with exclusive ends suitable for `text.slice(start, end)`.

Six feature IDs describe each token:

1. FNV-1a hash of code points, modulo 8192. ASCII uppercase becomes lowercase and ASCII digits become `0` before hashing.
2. Shape at offset 8192: lowercase=0, uppercase=1, title case=2, mixed letters=3, digits=4, horizontal space=5, newline=6, other=7. Case checks use ASCII letters only. Non-ASCII-only letters use mixed=3.
3. First original code point, capped at 255, at offset 8208.
4. Last original code point, capped at 255, at offset 8464.
5. Code-point length capped at 15, at offset 8720.
6. Kind at offset 8736: letters=0, digits=1, horizontal space=2, newline=3, other=4.

The vocabulary has 8744 rows. The delivered model uses one randomly initialized embedding table with 96 channels.
The model applies ReLU to the sum of six embeddings.
During training only, the model replaces each letter-token hash with a random hash with probability 0.1.
Other feature IDs remain unchanged. This adds no parameters or browser operations.
Five width-96 convolutions use kernel size 3 and dilations 1, 2, 4, 8, and 16.
Each layer computes `relu(x + conv(x))`, with zero padding and learned bias. Training applies 15% dropout to each convolution branch.
A linear classifier produces 17 logits: O, then B/I pairs in taxonomy order.
The taxonomy order is PERSON, EMAIL, PHONE, ADDRESS, DATE_OF_BIRTH, US_SSN, PAYMENT_CARD, IP_ADDRESS.
Viterbi decoding selects the highest-scoring valid BIO sequence across the complete document.
An I label can only follow a B or I label of the same category. A B starts a new span.
No semantic regex changes predictions.

The browser uses custom WebGPU FP32 kernels, not a CPU model or an inference server.
For width W, weights use little-endian float32 in this order: embedding [8744,W], five convolution weights [W,W,3] and biases [W], classifier weight [17,W], and bias [17].
The manifest records the architecture, labels, byte count, SHA-256, and tensor offsets in float elements.
The browser validates equal embedding and hidden widths, derived tensor shapes and offsets, total weight bytes, and the weight digest before inference.
GPU buffer sizes, dispatch counts, and shader offsets use the validated width. The complete download limit remains a separate benchmark requirement.
The trained checkpoint and export keep the same precision.

Windows have 512 tokens, with 31 context tokens on each side of each 450-token core.
Each core contributes its predictions exactly once. Document ends receive zero padding at every layer.
Window submissions share fixed input and state buffers. Each submission copies its core logits into a document readback buffer.
The runtime maps that buffer once after all submissions, then releases it after it copies the output.
Short documents reuse the fixed readback buffer. Reported GPU bytes include resident buffers plus the largest temporary document readback.
Decoding occurs across all core outputs, not separately per window.
The finite receptive field makes this tiling equivalent to whole-document evaluation, apart from floating-point rounding.
A resource limit must return an explicit error, never a partial result.

## Annotation policy

PERSON includes contiguous explicit personal-name parts and internal spaces, apostrophes, and hyphens. Titles and surrounding punctuation are outside the span.
EMAIL includes ordinary addresses and generator-supported `name [at] domain [dot] com` and `name at domain dot com` forms.
PHONE includes the number and a directly attached `ext`, `ext.`, `extension`, or `x` suffix with its digits and internal separator.
ADDRESS includes an explicit street address, optional unit, and contiguous postal components with their separators and line breaks.
A city, state, country, or postal code alone is not ADDRESS.
DATE_OF_BIRTH requires explicit birth context. Ordinary dates remain outside this category.
US_SSN covers US Social Security numbers only, not generic national IDs or arbitrary numeric IDs.
PAYMENT_CARD covers number spans only, not amounts, expiration dates, or security codes.
IP_ADDRESS covers explicit IPv4 and IPv6, including private ranges. URL brackets, ports, and CIDR suffixes remain outside the address.

Initial scope is English prose and structured text, US names and postal formats, US and common international phone notation, and numeric or English-month birth dates.
Unicode preservation is an offset guarantee, not a claim of multilingual detection quality.
All quality claims must identify the evaluated formats. The model is experimental, not guaranteed anonymization.

## Data separation

The first substantial training run combines an independently controlled generator and NVIDIA Nemotron-PII.
The pinned public revision is `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`, under CC BY 4.0.
Only raw text and span annotations supervise the model.
The source contains inconsistent numeric offsets. An exact reconstruction of inline span markup can recover offsets only when stripped markup equals raw text.
Documents with uncertain reconstruction are excluded. Unmapped annotations are ignored, not confirmed negatives.
Incomplete address components and uncertain regions are masked or excluded under recorded rules.

Generated train, validation, and test sets use separate template families, entity pools, and seeds.
Public documents use duplicate and delexicalized-family controls before split assignment.
The official public test split never enters training or model selection.
Validation macro F1 selects the epoch within each training run. The public and generated test files remain outside the research loop.
The frozen challenge set contributes to comparison between research candidates. It is development evidence, not an independent final test.
Agent-authored challenge labels are not human-reviewed labels.

## Evaluation

Primary metrics are exact entity precision, recall, and F1 by category, with gold and predicted counts.
Boundary overlaps, missed spans, wrong labels, and false positives on negative-only documents are separate error measures.
Reports distinguish public synthetic data, generator data, and agent-authored challenges.
A shape-oriented regex baseline covers the same eligible regions and exact-span task. An all-negative baseline reports the cost of predicting nothing.
Context-dependent categories must not inherit a misleading aggregate score from easy identifier patterns.
No quality threshold is retroactively selected from final-test results. Deployment claims require useful per-category evidence, not character accuracy.

Browser parity requires identical argmax labels on the reference corpus and FP32 logits within `atol=0.002, rtol=0.0002`.
The tolerance accommodates different FP32 accumulation orders across Metal and PyTorch. Larger differences require investigation.
Tests cover original spans, Unicode, chunk boundaries, corrupt assets, unavailable GPU, device loss, and released resources.
Measurements include full download, startup, first inference, warm latency distributions, throughput, and accounted memory across input lengths.
Hardware-backed and software adapters must be distinguished. Unavailable browser memory counters remain unavailable, not zero.
