const LETTER_OR_MARK = /^[\p{L}\p{M}]$/u;
const UNICODE_UPPER = /^\p{Lu}$/u;
const UNICODE_LOWER = /^\p{Ll}$/u;

const FNV_OFFSET = 2_166_136_261;
const FNV_SALT = (2_166_136_261 ^ 0x9e3779b9) >>> 0;
const FNV_PRIME = 16_777_619;

const FEATURE_COUNT = 8;
const CLASS_COUNT = 17;
const HASH1_MASK = 4_095;
const HASH2_OFFSET = 4_096;
const HASH2_MASK = 2_047;
const PREFIX_OFFSET = 6_144;
const SUFFIX_OFFSET = 6_656;
const AFFIX_MASK = 511;
const FIRST_OFFSET = 7_168;
const LAST_OFFSET = 7_424;
const SHAPE_OFFSET = 7_680;
const KIND_LEN_OFFSET = 7_712;

// 0=letter, 1=digit, 2=space/tab, 3=newline, 4=other
const ASCII_KIND = new Uint8Array(128).fill(4);
for (let c = 65; c <= 90; c += 1) ASCII_KIND[c] = 0;
for (let c = 97; c <= 122; c += 1) ASCII_KIND[c] = 0;
for (let c = 48; c <= 57; c += 1) ASCII_KIND[c] = 1;
ASCII_KIND[32] = 2;
ASCII_KIND[9] = 2;
ASCII_KIND[10] = 3;
ASCII_KIND[13] = 3;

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

/** Pre-transposed linear-chain CRF parameters for fast BIO decoding. */
export type CrfParams = {
  readonly start: Float32Array;
  /** Row-major `[prev, curr]` transitions. */
  readonly trans: Float32Array;
  /** Column-major `[curr, prev]` transitions for contiguous Viterbi loops. */
  readonly transT: Float32Array;
  readonly end: Float32Array;
  /** Exact O-dominance margin: max_{c in {0, B}, p != 0} (trans[p->c] - trans[0->c]). */
  readonly oMargin: number;
};

/** Mechanical token features and their exact UTF-16 source ranges. */
export type PreparedText = {
  /** Eight model feature IDs per token. */
  readonly features: Uint32Array<ArrayBuffer>;
  /** Inclusive start UTF-16 offsets per token. */
  readonly starts: Uint32Array<ArrayBuffer>;
  /** Exclusive end UTF-16 offsets per token. */
  readonly ends: Uint32Array<ArrayBuffer>;
  /** Number of tokens. */
  readonly count: number;
};

/** Build a CrfParams bundle with pre-transposed transition weights and exact O-dominance margin. */
export function makeCrfParams(start: Float32Array, trans: Float32Array, end: Float32Array): CrfParams {
  const transT = new Float32Array(CLASS_COUNT * CLASS_COUNT);
  for (let p = 0; p < CLASS_COUNT; p += 1) {
    for (let c = 0; c < CLASS_COUNT; c += 1) {
      transT[c * CLASS_COUNT + p] = trans[p * CLASS_COUNT + c]!;
    }
  }
  let oMargin = Number.NEGATIVE_INFINITY;
  for (let k = 0; k < 9; k += 1) {
    const c = k === 0 ? 0 : k * 2 - 1;
    const off = c * CLASS_COUNT;
    const t0c = transT[off]!;
    for (let p = 1; p < CLASS_COUNT; p += 1) {
      const diff = transT[off + p]! - t0c;
      if (diff > oMargin) oMargin = diff;
    }
  }
  return { start, trans, transT, end, oMargin };
}

/**
 * Split text mechanically in a single allocation-free pass and emit eight feature IDs per token.
 * Ranges use JavaScript UTF-16 offsets and preserve every input code unit.
 */
export function prepare(text: string): PreparedText {
  const n = text.length;
  if (n === 0) {
    return {
      features: new Uint32Array(0),
      starts: new Uint32Array(0),
      ends: new Uint32Array(0),
      count: 0,
    };
  }

  let cap = Math.min(n, Math.max(64, (n >> 1) + 32));
  let features = new Uint32Array(cap * FEATURE_COUNT);
  let starts = new Uint32Array(cap);
  let ends = new Uint32Array(cap);
  let count = 0;

  let pos = 0;
  while (pos < n) {
    const start = pos;
    const cu0 = text.charCodeAt(pos);
    let cp0: number;
    let kind: number;
    if (cu0 < 128) {
      cp0 = cu0;
      kind = ASCII_KIND[cu0]!;
      pos += 1;
    } else if (cu0 < 0xd800 || cu0 > 0xdbff) {
      cp0 = cu0;
      kind = LETTER_OR_MARK.test(text[pos]!) ? 0 : 4;
      pos += 1;
    } else {
      cp0 = text.codePointAt(pos)!;
      const step0 = cp0 > 0xffff ? 2 : 1;
      kind = LETTER_OR_MARK.test(String.fromCodePoint(cp0)) ? 0 : 4;
      pos += step0;
    }

    let lastCp = cp0;
    let tokLen = 1;
    let low = (cp0 >= 65 && cp0 <= 90) || (cp0 >= 192 && cp0 <= 214) || (cp0 >= 216 && cp0 <= 222) ? cp0 + 32 : cp0;
    let folded = low >= 48 && low <= 57 ? 48 : low;
    let h1 = Math.imul(FNV_OFFSET ^ folded, FNV_PRIME) >>> 0;
    let h2 = Math.imul(FNV_SALT ^ folded, FNV_PRIME) >>> 0;
    let hp = Math.imul(FNV_OFFSET ^ low, FNV_PRIME) >>> 0;
    let s0 = 0;
    let s1 = 0;
    let s2 = low;

    let caseCount = 0;
    let allLower = true;
    let allUpper = true;
    let firstUpper = false;
    let restLower = true;
    let hasNonAscii = false;
    let allHex = true;
    let numVal = 0;

    if (kind === 0) {
      if (cp0 < 128) {
        const up = cp0 >= 65 && cp0 <= 90;
        const lo = cp0 >= 97 && cp0 <= 122;
        if (!((cp0 >= 65 && cp0 <= 70) || (cp0 >= 97 && cp0 <= 102))) allHex = false;
        if (up || lo) {
          firstUpper = up;
          allLower = lo;
          allUpper = up;
          caseCount = 1;
        }
      } else {
        hasNonAscii = true;
        allHex = false;
        const ch = cp0 > 0xffff ? String.fromCodePoint(cp0) : text[start]!;
        const up = UNICODE_UPPER.test(ch);
        const lo = !up && UNICODE_LOWER.test(ch);
        if (up || lo) {
          firstUpper = up;
          allLower = lo;
          allUpper = up;
          caseCount = 1;
        }
      }

      while (pos < n) {
        const cu = text.charCodeAt(pos);
        let cp: number;
        if (cu < 128) {
          if (ASCII_KIND[cu] !== 0) break;
          cp = cu;
          pos += 1;
          low = cp <= 90 ? cp + 32 : cp;
          const up = cp <= 90;
          if (allHex && !((cp >= 65 && cp <= 70) || (cp >= 97 && cp <= 102))) allHex = false;
          if (caseCount === 0) firstUpper = up;
          else if (up) restLower = false;
          if (up) allLower = false;
          else allUpper = false;
          caseCount += 1;
        } else {
          let step: number;
          if (cu < 0xd800 || cu > 0xdbff) {
            cp = cu;
            step = 1;
          } else {
            cp = text.codePointAt(pos)!;
            step = cp > 0xffff ? 2 : 1;
          }
          const ch = step === 1 ? text[pos]! : String.fromCodePoint(cp);
          if (!LETTER_OR_MARK.test(ch)) break;
          pos += step;
          low = (cp >= 192 && cp <= 214) || (cp >= 216 && cp <= 222) ? cp + 32 : cp;
          hasNonAscii = true;
          allHex = false;
          const up = UNICODE_UPPER.test(ch);
          const lo = !up && UNICODE_LOWER.test(ch);
          if (up || lo) {
            if (caseCount === 0) firstUpper = up;
            else if (up) restLower = false;
            if (!lo) allLower = false;
            if (!up) allUpper = false;
            caseCount += 1;
          }
        }
        lastCp = cp;
        h1 = Math.imul(h1 ^ low, FNV_PRIME) >>> 0;
        h2 = Math.imul(h2 ^ low, FNV_PRIME) >>> 0;
        if (tokLen < 3) hp = Math.imul(hp ^ low, FNV_PRIME) >>> 0;
        s0 = s1;
        s1 = s2;
        s2 = low;
        tokLen += 1;
      }
    } else if (kind === 1) {
      numVal = cp0 - 48;
      while (pos < n) {
        const cu = text.charCodeAt(pos);
        if (cu < 48 || cu > 57) break;
        pos += 1;
        lastCp = cu;
        h1 = Math.imul(h1 ^ 48, FNV_PRIME) >>> 0;
        h2 = Math.imul(h2 ^ 48, FNV_PRIME) >>> 0;
        if (tokLen < 3) hp = Math.imul(hp ^ cu, FNV_PRIME) >>> 0;
        if (tokLen < 5) numVal = numVal * 10 + (cu - 48);
        s0 = s1;
        s1 = s2;
        s2 = cu;
        tokLen += 1;
      }
    } else if (kind === 2) {
      while (pos < n) {
        const cu = text.charCodeAt(pos);
        if (cu !== 32 && cu !== 9) break;
        pos += 1;
        lastCp = cu;
        h1 = Math.imul(h1 ^ cu, FNV_PRIME) >>> 0;
        h2 = Math.imul(h2 ^ cu, FNV_PRIME) >>> 0;
        if (tokLen < 3) hp = Math.imul(hp ^ cu, FNV_PRIME) >>> 0;
        s0 = s1;
        s1 = s2;
        s2 = cu;
        tokLen += 1;
      }
    } else if (kind === 3 && cp0 === 13 && pos < n && text.charCodeAt(pos) === 10) {
      pos += 1;
      lastCp = 10;
      h1 = Math.imul(h1 ^ 10, FNV_PRIME) >>> 0;
      h2 = Math.imul(h2 ^ 10, FNV_PRIME) >>> 0;
      hp = Math.imul(hp ^ 10, FNV_PRIME) >>> 0;
      s1 = s2;
      s2 = 10;
      tokLen = 2;
    }

    let hs = FNV_OFFSET;
    if (tokLen >= 3) {
      hs = Math.imul(hs ^ s0, FNV_PRIME) >>> 0;
      hs = Math.imul(hs ^ s1, FNV_PRIME) >>> 0;
      hs = Math.imul(hs ^ s2, FNV_PRIME) >>> 0;
    } else if (tokLen === 2) {
      hs = Math.imul(hs ^ s1, FNV_PRIME) >>> 0;
      hs = Math.imul(hs ^ s2, FNV_PRIME) >>> 0;
    } else {
      hs = Math.imul(hs ^ s2, FNV_PRIME) >>> 0;
    }

    let shapeCls: number;
    if (kind === 0) {
      const base = caseCount === 0 ? 3 : allLower ? 0 : allUpper ? 1 : firstUpper && restLower ? 2 : 3;
      shapeCls = hasNonAscii ? 8 + base : allHex && tokLen <= 4 ? 4 + base : base;
    } else if (kind === 1) {
      if (tokLen <= 2) shapeCls = numVal <= 12 ? 12 : numVal <= 31 ? 13 : 14;
      else if (tokLen === 3) shapeCls = numVal <= 255 ? 15 : 16;
      else if (tokLen === 4) shapeCls = numVal >= 1900 && numVal <= 2022 ? 17 : numVal >= 2023 && numVal <= 2099 ? 18 : 19;
      else if (tokLen === 5) shapeCls = 20;
      else if (tokLen <= 8) shapeCls = 21;
      else if (tokLen === 9) shapeCls = 22;
      else if (tokLen <= 14) shapeCls = 23;
      else if (tokLen <= 16) shapeCls = 24;
      else shapeCls = 25;
    } else if (kind === 2) {
      shapeCls = 26;
    } else if (kind === 3) {
      shapeCls = 27;
    } else {
      shapeCls = 28;
    }

    if (count === cap) {
      const nextCap = Math.min(n, cap * 2);
      const nextFeatures = new Uint32Array(nextCap * FEATURE_COUNT);
      nextFeatures.set(features);
      features = nextFeatures;
      const nextStarts = new Uint32Array(nextCap);
      nextStarts.set(starts);
      starts = nextStarts;
      const nextEnds = new Uint32Array(nextCap);
      nextEnds.set(ends);
      ends = nextEnds;
      cap = nextCap;
    }

    const base = count * FEATURE_COUNT;
    features[base] = h1 & HASH1_MASK;
    features[base + 1] = HASH2_OFFSET + (h2 & HASH2_MASK);
    features[base + 2] = PREFIX_OFFSET + (hp & AFFIX_MASK);
    features[base + 3] = SUFFIX_OFFSET + (hs & AFFIX_MASK);
    features[base + 4] = FIRST_OFFSET + (cp0 < 255 ? cp0 : 255);
    features[base + 5] = LAST_OFFSET + (lastCp < 255 ? lastCp : 255);
    features[base + 6] = SHAPE_OFFSET + shapeCls;
    features[base + 7] = KIND_LEN_OFFSET + kind * 16 + (tokLen < 15 ? tokLen : 15);
    starts[count] = start;
    ends[count] = pos;
    count += 1;
  }

  return {
    features: count === cap ? features : features.subarray(0, count * FEATURE_COUNT),
    starts: count === cap ? starts : starts.subarray(0, count),
    ends: count === cap ? ends : ends.subarray(0, count),
    count,
  };
}

/** Select the highest-scoring valid BIO path using exact O-dominance pruned CRF Viterbi. */
export function viterbi(
  logits: Float32Array,
  crf?: CrfParams,
  historyScratch?: Uint8Array,
): Uint32Array<ArrayBuffer> {
  if (logits.length % CLASS_COUNT !== 0) throw new RangeError("Incomplete BIO logits");
  const count = logits.length / CLASS_COUNT;
  if (count === 0) return new Uint32Array(0);

  const history = historyScratch !== undefined && historyScratch.length >= logits.length
    ? historyScratch
    : new Uint8Array(logits.length);
  const labels = new Uint32Array(count);

  if (crf === undefined) {
    let scores = new Float32Array(CLASS_COUNT);
    let next = new Float32Array(CLASS_COUNT);
    for (let c = 0; c < CLASS_COUNT; c += 1) {
      scores[c] = c > 0 && (c & 1) === 0 ? -1e30 : logits[c]!;
    }
    for (let token = 1; token < count; token += 1) {
      let bestPrev = 0;
      let bestScore = scores[0]!;
      for (let p = 1; p < CLASS_COUNT; p += 1) {
        const s = scores[p]!;
        if (s > bestScore) {
          bestScore = s;
          bestPrev = p;
        }
      }
      const row = token * CLASS_COUNT;
      for (let c = 0; c < CLASS_COUNT; c += 1) {
        if (c > 0 && (c & 1) === 0) {
          const sb = scores[c - 1]!;
          const si = scores[c]!;
          history[row + c] = sb >= si ? c - 1 : c;
          next[c] = logits[row + c]! + (sb >= si ? sb : si);
        } else {
          history[row + c] = bestPrev;
          next[c] = logits[row + c]! + bestScore;
        }
      }
      const tmp = scores;
      scores = next;
      next = tmp;
    }
    let best = 0;
    let bestVal = scores[0]!;
    for (let c = 1; c < CLASS_COUNT; c += 1) {
      const s = scores[c]!;
      if (s > bestVal) {
        bestVal = s;
        best = c;
      }
    }
    for (let token = count - 1; token >= 0; token -= 1) {
      labels[token] = best;
      best = token > 0 ? history[token * CLASS_COUNT + best]! : 0;
    }
    return labels;
  }

  const { start, transT, end, oMargin } = crf;
  // Hold the 17 DP state scores in scalar locals so V8 keeps them in FP registers.
  let s0 = start[0]! + logits[0]!;
  let s1 = start[1]! + logits[1]!;
  let s2 = -1e30;
  let s3 = start[3]! + logits[3]!;
  let s4 = -1e30;
  let s5 = start[5]! + logits[5]!;
  let s6 = -1e30;
  let s7 = start[7]! + logits[7]!;
  let s8 = -1e30;
  let s9 = start[9]! + logits[9]!;
  let s10 = -1e30;
  let s11 = start[11]! + logits[11]!;
  let s12 = -1e30;
  let s13 = start[13]! + logits[13]!;
  let s14 = -1e30;
  let s15 = start[15]! + logits[15]!;
  let s16 = -1e30;

  const t0_0 = transT[0]!, t0_1 = transT[17]!, t0_3 = transT[51]!, t0_5 = transT[85]!, t0_7 = transT[119]!;
  const t0_9 = transT[153]!, t0_11 = transT[187]!, t0_13 = transT[221]!, t0_15 = transT[255]!;

  // Pre-extract the 16 valid I-transition weights (B->I and I->I for 8 classes).
  const t1_2 = transT[2 * 17 + 1]!, t2_2 = transT[2 * 17 + 2]!;
  const t3_4 = transT[4 * 17 + 3]!, t4_4 = transT[4 * 17 + 4]!;
  const t5_6 = transT[6 * 17 + 5]!, t6_6 = transT[6 * 17 + 6]!;
  const t7_8 = transT[8 * 17 + 7]!, t8_8 = transT[8 * 17 + 8]!;
  const t9_10 = transT[10 * 17 + 9]!, t10_10 = transT[10 * 17 + 10]!;
  const t11_12 = transT[12 * 17 + 11]!, t12_12 = transT[12 * 17 + 12]!;
  const t13_14 = transT[14 * 17 + 13]!, t14_14 = transT[14 * 17 + 14]!;
  const t15_16 = transT[16 * 17 + 15]!, t16_16 = transT[16 * 17 + 16]!;

  let bestP = 0;
  let bestS = 0;
  let v = 0;

  for (let token = 1; token < count; token += 1) {
    const row = token * 17;

    let sb = s1 + t1_2, si = s2 + t2_2;
    const n2 = logits[row + 2]! + (sb >= si ? ((history[row + 2] = 1), sb) : ((history[row + 2] = 2), si));
    sb = s3 + t3_4; si = s4 + t4_4;
    const n4 = logits[row + 4]! + (sb >= si ? ((history[row + 4] = 3), sb) : ((history[row + 4] = 4), si));
    sb = s5 + t5_6; si = s6 + t6_6;
    const n6 = logits[row + 6]! + (sb >= si ? ((history[row + 6] = 5), sb) : ((history[row + 6] = 6), si));
    sb = s7 + t7_8; si = s8 + t8_8;
    const n8 = logits[row + 8]! + (sb >= si ? ((history[row + 8] = 7), sb) : ((history[row + 8] = 8), si));
    sb = s9 + t9_10; si = s10 + t10_10;
    const n10 = logits[row + 10]! + (sb >= si ? ((history[row + 10] = 9), sb) : ((history[row + 10] = 10), si));
    sb = s11 + t11_12; si = s12 + t12_12;
    const n12 = logits[row + 12]! + (sb >= si ? ((history[row + 12] = 11), sb) : ((history[row + 12] = 12), si));
    sb = s13 + t13_14; si = s14 + t14_14;
    const n14 = logits[row + 14]! + (sb >= si ? ((history[row + 14] = 13), sb) : ((history[row + 14] = 14), si));
    sb = s15 + t15_16; si = s16 + t16_16;
    const n16 = logits[row + 16]! + (sb >= si ? ((history[row + 16] = 15), sb) : ((history[row + 16] = 16), si));

    const maxOther = Math.max(s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16);
    if (s0 > maxOther + oMargin) {
      // Exact theorem: when O beats every other state by more than oMargin, p=0 strictly maximizes all O/B transitions.
      history[row] = 0; history[row + 1] = 0; history[row + 3] = 0; history[row + 5] = 0;
      history[row + 7] = 0; history[row + 9] = 0; history[row + 11] = 0; history[row + 13] = 0; history[row + 15] = 0;
      const n0 = logits[row]! + s0 + t0_0;
      const n1 = logits[row + 1]! + s0 + t0_1;
      const n3 = logits[row + 3]! + s0 + t0_3;
      const n5 = logits[row + 5]! + s0 + t0_5;
      const n7 = logits[row + 7]! + s0 + t0_7;
      const n9 = logits[row + 9]! + s0 + t0_9;
      const n11 = logits[row + 11]! + s0 + t0_11;
      const n13 = logits[row + 13]! + s0 + t0_13;
      const n15 = logits[row + 15]! + s0 + t0_15;
      s0 = n0; s1 = n1; s2 = n2; s3 = n3; s4 = n4; s5 = n5; s6 = n6; s7 = n7; s8 = n8;
      s9 = n9; s10 = n10; s11 = n11; s12 = n12; s13 = n13; s14 = n14; s15 = n15; s16 = n16;
      continue;
    }

    // O + 8 B-* states (contiguous row lookup in transT, unrolled across s0..s16)
    let n0 = 0, n1 = 0, n3 = 0, n5 = 0, n7 = 0, n9 = 0, n11 = 0, n13 = 0, n15 = 0;
    for (let k = 0; k < 9; k += 1) {
      const c = k === 0 ? 0 : k * 2 - 1;
      const off = c * 17;
      bestS = s0 + transT[off]!; bestP = 0;
      v = s1 + transT[off + 1]!; if (v > bestS) { bestS = v; bestP = 1; }
      v = s2 + transT[off + 2]!; if (v > bestS) { bestS = v; bestP = 2; }
      v = s3 + transT[off + 3]!; if (v > bestS) { bestS = v; bestP = 3; }
      v = s4 + transT[off + 4]!; if (v > bestS) { bestS = v; bestP = 4; }
      v = s5 + transT[off + 5]!; if (v > bestS) { bestS = v; bestP = 5; }
      v = s6 + transT[off + 6]!; if (v > bestS) { bestS = v; bestP = 6; }
      v = s7 + transT[off + 7]!; if (v > bestS) { bestS = v; bestP = 7; }
      v = s8 + transT[off + 8]!; if (v > bestS) { bestS = v; bestP = 8; }
      v = s9 + transT[off + 9]!; if (v > bestS) { bestS = v; bestP = 9; }
      v = s10 + transT[off + 10]!; if (v > bestS) { bestS = v; bestP = 10; }
      v = s11 + transT[off + 11]!; if (v > bestS) { bestS = v; bestP = 11; }
      v = s12 + transT[off + 12]!; if (v > bestS) { bestS = v; bestP = 12; }
      v = s13 + transT[off + 13]!; if (v > bestS) { bestS = v; bestP = 13; }
      v = s14 + transT[off + 14]!; if (v > bestS) { bestS = v; bestP = 14; }
      v = s15 + transT[off + 15]!; if (v > bestS) { bestS = v; bestP = 15; }
      v = s16 + transT[off + 16]!; if (v > bestS) { bestS = v; bestP = 16; }
      history[row + c] = bestP;
      const total = logits[row + c]! + bestS;
      if (k === 0) n0 = total;
      else if (k === 1) n1 = total;
      else if (k === 2) n3 = total;
      else if (k === 3) n5 = total;
      else if (k === 4) n7 = total;
      else if (k === 5) n9 = total;
      else if (k === 6) n11 = total;
      else if (k === 7) n13 = total;
      else n15 = total;
    }

    s0 = n0; s1 = n1; s2 = n2; s3 = n3; s4 = n4; s5 = n5; s6 = n6; s7 = n7; s8 = n8;
    s9 = n9; s10 = n10; s11 = n11; s12 = n12; s13 = n13; s14 = n14; s15 = n15; s16 = n16;
  }

  const finalScores = [s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16];
  let best = 0;
  let bestVal = finalScores[0]! + end[0]!;
  for (let c = 1; c < 17; c += 1) {
    const s = finalScores[c]! + end[c]!;
    if (s > bestVal) {
      bestVal = s;
      best = c;
    }
  }
  for (let token = count - 1; token >= 0; token -= 1) {
    labels[token] = best;
    best = token > 0 ? history[token * 17 + best]! : 0;
  }
  return labels;
}

/** Decode BIO token labels into original-text spans using flat start/end arrays. */
export function decode(starts: Uint32Array, ends: Uint32Array, labels: ArrayLike<number>): Span[] {
  const count = labels.length;
  if (starts.length !== count || ends.length !== count) {
    throw new RangeError("BIO label count must match the token range count");
  }

  const spans: Span[] = [];
  let spanStart = 0;
  let spanEnd = 0;
  let category = -1;

  for (let i = 0; i < count; i += 1) {
    const value = labels[i]!;
    if (value < 1 || value > LABELS.length * 2) {
      if (category >= 0) {
        spans.push({ start: spanStart, end: spanEnd, label: LABELS[category]! });
        category = -1;
      }
      continue;
    }

    const nextCat = (value - 1) >> 1;
    const begins = (value & 1) === 1;
    const s = starts[i]!;
    const e = ends[i]!;

    if (begins || nextCat !== category || spanEnd !== s) {
      if (category >= 0) {
        spans.push({ start: spanStart, end: spanEnd, label: LABELS[category]! });
      }
      spanStart = s;
      category = nextCat;
    }
    spanEnd = e;
  }

  if (category >= 0) {
    spans.push({ start: spanStart, end: spanEnd, label: LABELS[category]! });
  }
  return spans;
}
