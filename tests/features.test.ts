import { describe, expect, test } from "bun:test";

import { decode, prepare } from "../src/features";

describe("prepare", () => {
  test("keeps Unicode code points and CRLF in their mechanical token groups", () => {
    const text = "Éva😀\r\ne\u0301\t9";
    const prepared = prepare(text);

    expect(prepared.ranges.map(({ start, end }) => text.slice(start, end))).toEqual([
      "Éva",
      "😀",
      "\r\n",
      "e\u0301",
      "\t",
      "9",
    ]);
    expect(Array.from(prepared.features.filter((_, index) => index % 6 === 5))).toEqual([
      8_736,
      8_740,
      8_739,
      8_736,
      8_738,
      8_737,
    ]);
  });

  test("ranges cover the original UTF-16 string without gaps", () => {
    const text = "A 12\r\n🧑🏽‍💻!";
    const { ranges } = prepare(text);

    expect(ranges[0]?.start).toBe(0);
    expect(ranges.at(-1)?.end).toBe(text.length);
    expect(ranges.map(({ start, end }) => text.slice(start, end)).join("")).toBe(text);
    expect(ranges.every((range, index) => index === 0 || ranges[index - 1]?.end === range.start)).toBe(true);
  });

  test("uses the fixed normalized FNV-1a feature", () => {
    const alice = prepare("Alice 99").features;
    const normalized = prepare("ALICE 12").features;

    expect(alice[0]).toBe(5_095);
    expect(alice[12]).toBe(4_685);
    expect(normalized[0]).toBe(5_095);
    expect(normalized[12]).toBe(4_685);
  });
});

describe("decode", () => {
  test("keeps adjacent entities separate when a B label follows an I label", () => {
    const ranges = [
      { start: 0, end: 3 },
      { start: 3, end: 4 },
      { start: 4, end: 7 },
    ];

    expect(decode(ranges, new Uint32Array([1, 2, 3]))).toEqual([
      { start: 0, end: 4, label: "PERSON" },
      { start: 4, end: 7, label: "EMAIL" },
    ]);
  });

  test("joins an entity whose I labels cross an inference split", () => {
    const ranges = [
      { start: 448, end: 449 },
      { start: 449, end: 450 },
      { start: 450, end: 451 },
      { start: 451, end: 452 },
    ];
    const firstCore = [0, 7];
    const secondCore = [8, 0];

    expect(decode(ranges, new Uint32Array([...firstCore, ...secondCore]))).toEqual([
      { start: 449, end: 451, label: "ADDRESS" },
    ]);
  });
});
