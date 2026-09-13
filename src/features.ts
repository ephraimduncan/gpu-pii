const LETTER_OR_MARK = /^[\p{L}\p{M}]$/u;
const FNV_OFFSET = 2_166_136_261;
const FNV_PRIME = 16_777_619;
const HASH_ROWS = 8_192;
const SHAPE_OFFSET = 8_192;
const FIRST_OFFSET = 8_208;
const LAST_OFFSET = 8_464;
const LENGTH_OFFSET = 8_720;
const KIND_OFFSET = 8_736;

/** PII categories returned by the detector. */
export const LABELS = [
  "PERSON",
  "EMAIL",
  "PHONE",
  "ADDRESS",
  "DATE_OF_BIRTH",
  "US_SSN",
  "PAYMENT_CARD",
  "IP_ADDRESS",
] as const;

/** A supported PII category. */
export type Label = (typeof LABELS)[number];

/** An exclusive UTF-16 range in the input string. */
export type TokenRange = {
  readonly start: number;
  readonly end: number;
};

/** A detected PII span with exclusive UTF-16 offsets. */
export type Span = TokenRange & {
  readonly label: Label;
};

/** Mechanical token features and their exact source ranges. */
export type PreparedText = {
  /** Six model feature IDs per token. */
  readonly features: Uint32Array<ArrayBuffer>;
  /** Token ranges in the original string, with no gaps. */
  readonly ranges: ReadonlyArray<TokenRange>;
};

type Kind = 0 | 1 | 2 | 3 | 4;

/**
 * Split text mechanically and emit the model's six sparse feature IDs.
 * Ranges use JavaScript UTF-16 offsets and preserve every input code unit.
 */
export function prepare(text: string): PreparedText {
  const values: number[] = [];
  const ranges: TokenRange[] = [];
  let start = 0;

  while (start < text.length) {
    const first = text.codePointAt(start);
    if (first === undefined) throw new RangeError("Code point offset is outside the string");
    const kind = pointKind(first);
    let end = start + (first > 0xffff ? 2 : 1);
    let last = first;
    let length = 1;

    if (kind === 3 && first === 13 && text.charCodeAt(end) === 10) {
      end += 1;
      last = 10;
      length = 2;
    } else if (kind < 3) {
      while (end < text.length) {
        const next = text.codePointAt(end);
        if (next === undefined || pointKind(next) !== kind) break;
        end += next > 0xffff ? 2 : 1;
        last = next;
        length += 1;
      }
    }

    values.push(
      hash(text, start, end),
      SHAPE_OFFSET + shape(text, start, end, kind),
      FIRST_OFFSET + Math.min(first, 255),
      LAST_OFFSET + Math.min(last, 255),
      LENGTH_OFFSET + Math.min(length, 15),
      KIND_OFFSET + kind,
    );
    ranges.push({ start, end });
    start = end;
  }

  return { features: new Uint32Array(values), ranges };
}

/** Select the highest-scoring BIO path; I labels require a matching B or I predecessor. */
export function viterbi(logits: Float32Array): Uint32Array<ArrayBuffer> {
  const classes = LABELS.length * 2 + 1;
  if (logits.length % classes !== 0) throw new RangeError("Incomplete BIO logits");
  const count = logits.length / classes;
  const history = new Uint8Array(logits.length);
  const labels = new Uint32Array(count);
  let scores = new Float64Array(classes).fill(Number.NEGATIVE_INFINITY);
  let next = new Float64Array(classes);
  scores[0] = 0;
  let best = 0;
  for (let token = 0; token < count; token += 1) {
    let nextBest = 0;
    let maximum = Number.NEGATIVE_INFINITY;
    for (let label = 0; label < classes; label += 1) {
      let previous = best;
      if (label > 0 && label % 2 === 0) {
        previous = (scores[label - 1] ?? Number.NEGATIVE_INFINITY) >= (scores[label] ?? Number.NEGATIVE_INFINITY) ? label - 1 : label;
      }
      const offset = token * classes + label;
      const value = (logits[offset] ?? Number.NEGATIVE_INFINITY) + (scores[previous] ?? Number.NEGATIVE_INFINITY);
      history[offset] = previous;
      next[label] = value;
      if (value > maximum) {
        maximum = value;
        nextBest = label;
      }
    }
    [scores, next] = [next, scores];
    best = nextBest;
  }
  for (let token = count - 1; token >= 0; token -= 1) {
    labels[token] = best;
    best = history[token * classes + best] ?? 0;
  }
  return labels;
}

/**
 * Decode BIO token labels into original-text spans.
 * An orphan I label starts a span, and a B label always starts a new span.
 */
export function decode(ranges: ReadonlyArray<TokenRange>, labels: ArrayLike<number>): Span[] {
  if (ranges.length !== labels.length) {
    throw new RangeError("BIO label count must match the token range count");
  }

  const spans: Span[] = [];
  let start = 0;
  let end = 0;
  let category = -1;

  const close = (): void => {
    const label = LABELS[category];
    if (label !== undefined) spans.push({ start, end, label });
    category = -1;
  };

  for (let index = 0; index < labels.length; index += 1) {
    const value = labels[index] ?? 0;
    if (value < 1 || value > LABELS.length * 2) {
      if (category >= 0) close();
      continue;
    }

    const nextCategory = Math.floor((value - 1) / 2);
    const begins = value % 2 === 1;
    const range = ranges[index];
    if (range === undefined) throw new Error("Token range disappeared during BIO decoding");

    if (begins || nextCategory !== category || end !== range.start) {
      if (category >= 0) close();
      start = range.start;
      category = nextCategory;
    }
    end = range.end;
  }

  if (category >= 0) close();
  return spans;
}

function pointKind(point: number): Kind {
  if (point >= 48 && point <= 57) return 1;
  if (point === 32 || point === 9) return 2;
  if (point === 13 || point === 10) return 3;
  if (LETTER_OR_MARK.test(String.fromCodePoint(point))) return 0;
  return 4;
}

function hash(text: string, start: number, end: number): number {
  let value = FNV_OFFSET;
  for (let offset = start; offset < end;) {
    let point = text.codePointAt(offset);
    if (point === undefined) throw new RangeError("Code point offset is outside the string");
    offset += point > 0xffff ? 2 : 1;
    if (point >= 65 && point <= 90) point += 32;
    else if (point >= 48 && point <= 57) point = 48;
    value = Math.imul(value ^ point, FNV_PRIME) >>> 0;
  }
  return value % HASH_ROWS;
}

function shape(text: string, start: number, end: number, kind: Kind): number {
  if (kind === 1) return 4;
  if (kind === 2) return 5;
  if (kind === 3) return 6;
  if (kind !== 0) return 7;

  let count = 0;
  let allLower = true;
  let allUpper = true;
  let firstUpper = false;
  let restLower = true;
  for (let offset = start; offset < end;) {
    const point = text.codePointAt(offset);
    if (point === undefined) throw new RangeError("Code point offset is outside the string");
    offset += point > 0xffff ? 2 : 1;
    const upper = point >= 65 && point <= 90;
    const lower = point >= 97 && point <= 122;
    if (!upper && !lower) continue;
    if (count === 0) firstUpper = upper;
    else if (upper) restLower = false;
    allLower &&= lower;
    allUpper &&= upper;
    count += 1;
  }
  if (count === 0) return 3;
  if (allLower) return 0;
  if (allUpper) return 1;
  if (firstUpper && restLower) return 2;
  return 3;
}
