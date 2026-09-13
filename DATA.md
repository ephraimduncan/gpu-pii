# Data

This project uses NVIDIA Nemotron-PII and a controlled synthetic generator. All source and generated values are synthetic.

## Build the corpus

Install the locked dependencies. Then run this command from the repository root:

```sh
uv run python -m training.data
```

The default build writes these files:

| File | Contents |
| --- | --- |
| `data/train.jsonl` | 20,000 public records and 16,000 generated records |
| `data/validation.jsonl` | 1,500 public records and 1,500 generated records |
| `data/test-public.jsonl` | 2,000 records from the official public test split |
| `data/test-generated.jsonl` | 1,000 records from the generated test split |
| `data/provenance.json` | Source digests, counts, exclusions, label counts, and policies |

Use the count options for a smaller development corpus:

```sh
uv run python -m training.data \
  --public-train 1000 \
  --public-validation 200 \
  --public-test 200 \
  --generated-train 1000 \
  --generated-validation 200 \
  --generated-test 200
```

The script first uses the pinned direct Hugging Face files. If that method is not successful, it uses `hf_hub_download`.

The script stores the public parquet files in `data/raw/nemotron-pii/`. The repository ignores all files below `data/`.

## Public source

The public source is [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII). NVIDIA supplies it under the CC BY 4.0 license.

The build pins revision `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`. It accepts only these source files and SHA-256 digests:

| Split | Source file | SHA-256 |
| --- | --- | --- |
| Train | `data/train-00000-of-00001.parquet` | `9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece` |
| Test | `data/test-00000-of-00001.parquet` | `1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247` |

The source card describes a 100,000-record corpus. The pinned parquet metadata contains 100,000 rows in each file, or 200,000 rows total.
The delivered audit uses the actual file counts, not the card total.

The source card specifies these columns:

`uid`, `domain`, `document_type`, `document_description`, `document_format`, `locale`, `text`, `spans`, and `text_tagged`.

The source card describes `spans` as a list. In the pinned parquet files, `spans` contains a string representation of a Python list.

Each source row contains synthetic English text. The source covers US and international formats from many document domains.

Use this citation for the public data:

> Amy Steier, Andre Manoel, Alexa Haushalter, and Maarten Van Segbroeck. Nemotron-PII: Synthesized Data for Privacy-Preserving AI. NVIDIA, 2025.

## Span reconstruction

The source numeric offsets can disagree with `text`. The pipeline does not use these offsets for labels.

The pipeline removes each `[value]label` marker from `text_tagged`. It accepts the row only when the result equals `text` exactly.

The reconstruction uses the ordered label and text values from `spans`. Thus, values that contain brackets do not break the marker parser.

The pipeline rejects a row in these conditions:

- A span cell has an invalid structure.
- A marker is absent.
- The stripped marked text does not equal the raw text.
- More than one exact reconstruction exists.
- Mapped target spans overlap.

`data/provenance.json` gives the exact exclusion count for each condition. It also gives separate numeric-offset mismatch counts.

## Label and mask policy

The target labels have this explicit source mapping:

| Target | Source label |
| --- | --- |
| `PERSON` | `first_name`, `last_name` |
| `EMAIL` | `email` |
| `PHONE` | `phone_number` |
| `ADDRESS` | `street_address` |
| `DATE_OF_BIRTH` | `date_of_birth` |
| `US_SSN` | `ssn` |
| `PAYMENT_CARD` | `credit_debit_card` |
| `IP_ADDRESS` | `ipv4`, `ipv6` |

The pipeline joins adjacent first-name and last-name annotations. The gap can contain horizontal white space, an apostrophe, or a hyphen.

An address starts with an explicit `street_address` annotation. The pipeline can join contiguous `city`, `state`, `country`, `county`, and `postcode` annotations.

Only white space and comma separators can join postal components. A city, state, country, county, or postal code without a joined street address stays masked.

The pipeline masks all other source annotations with `ignore` ranges. Thus, a generic date, city, national ID, or numeric ID cannot become a target label.

The pipeline masks a repeated copy of known target text when the source leaves that copy untagged.

The pipeline also masks obvious untagged email, SSN, IPv4, and IPv6 forms. These masks are uncertain regions, not new labels.

If an untagged postal tail continues a street annotation, the pipeline masks the tail. It does not add the tail to the address label.

Remaining untagged regions act as negative examples under a closed-world source assumption. This assumption is a dataset-quality limit, not confirmed negative truth.

The pipeline adds no heuristic target labels. It excludes brackets, ports, and CIDR suffixes from IP address boundaries when source annotations include them.

## Split isolation

The official train split supplies public training and validation records. The official test split supplies only `test-public.jsonl`.

The pipeline first replaces each public annotation with one generic entity token. It also folds case, space, and digit variations.

A SHA-256 digest of that text identifies a public template family. One family cannot occur in more than one output split.

Exact document text cannot occur in more than one output split. The script stops if it finds a cross-split text or family leak.

Generated train, validation, and test records use different templates, entity pools, and seeds. Validation alone is suitable for checkpoint selection.

Do not use either test file for training or checkpoint selection. Run the final tests only after checkpoint selection.

## Generated data

The generator covers all eight target labels. It includes prose, forms, chat, JSON, logs, and negative-only records.

The generated cases include Unicode names, obfuscated email addresses, phone extensions, multiline addresses, IPv6, and hard span boundaries.

Negative records include ordinary dates, cities, job IDs, amounts, expiration dates, and card security metadata. These values do not receive target labels.

Generated email addresses use reserved example domains. IP values use documentation, private, link-local, or loopback ranges.

Generated SSNs use invalid ranges. Generated card numbers use invalid checksums and cannot represent payable test credentials.

Training adds 16,000 examples through `augment_training`, with separate values, contexts, and negative distractors.
Synthetic names include straight and typographic apostrophes.
Long contexts surround 12.5% of these examples with benign text.
Each side contains 8 to 64 copies of one training distractor.
The context generator seed is the synthetic seed plus three.

Training also adds 24,000 examples through `mix_training`, with entity values and contexts from public and generated training data.
The mixed examples keep their source families and ignored text. Annotation offsets move with the replacement values.
The synthetic seed is the training seed plus one. The mixing seed is the training seed plus two.
The training report records the document count and the SHA-256 of all added examples.

The augmentation stays in memory. It does not change the frozen train, validation, test, or challenge files.

## Record format

Each JSONL row has this form:

```json
{
  "id": "generated-train-000001",
  "source": "generated/train",
  "text": "...",
  "spans": [{"start": 12, "end": 28, "label": "EMAIL"}],
  "ignore": [{"start": 45, "end": 55}],
  "group": "generated:train:case-prose"
}
```

Python offsets count Unicode code points and use an exclusive end. An `ignore` range does not supply positive or negative loss.

The model is experimental. This corpus does not prove that unmarked text contains no PII, and it does not guarantee safe anonymization.
