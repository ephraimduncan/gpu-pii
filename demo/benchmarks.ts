import type { BenchmarkReply } from "./benchmark-worker";

type Score = {
  readonly gold: number;
  readonly fp: number;
  readonly fn: number;
  readonly precision: number;
  readonly recall: number;
  readonly f1: number;
};

type BenchmarkSet = {
  readonly label: string;
  readonly source: string;
  readonly sourceUrl: string;
  readonly documents: number;
  readonly negativeDocuments: number;
  readonly negativeDocumentsWithFalsePositives: number;
  readonly ignoredPredictions: number;
  readonly total: Score;
  readonly categories: ReadonlyArray<Score & { readonly label: string }>;
};

type BenchmarkData = {
  readonly measuredAt: string;
  readonly model: {
    readonly sha256: string;
    readonly weightsBytes: number;
    readonly parameters?: number;
    readonly precision: string;
    readonly checkpointEpoch: number;
  };
  readonly methodology: {
    readonly task: string;
    readonly sampling: string;
    readonly evaluation: string;
    readonly records: string;
    readonly limits: ReadonlyArray<string>;
  };
  readonly sets: ReadonlyArray<BenchmarkSet>;
};

type LoadResult =
  | { readonly ok: true; readonly value: BenchmarkData }
  | { readonly ok: false; readonly message: string };

type TimingRow = {
  readonly name: string;
  readonly value: number | null;
  readonly detail: string;
  readonly featured?: boolean;
};

const TIMING_LENGTHS = [128, 1_024, 8_192, 32_768] as const;

const percent = new Intl.NumberFormat(undefined, { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const integer = new Intl.NumberFormat();

function formatMs(value: number): string {
  return value < 10 ? `${value.toFixed(2)} ms` : `${value.toFixed(1)} ms`;
}

function formatThroughput(codeUnits: number, milliseconds: number): string {
  if (milliseconds <= 0) return "";
  const charsPerSec = codeUnits / (milliseconds / 1_000);
  if (charsPerSec >= 1_000_000) return `${(charsPerSec / 1_000_000).toFixed(1)}M/s`;
  return `${Math.round(charsPerSec / 1_000)}K/s`;
}

/** Populate the dataset tabs, exact-entity table, live device timing chart, and method notes. */
export async function mountBenchmarks(
  table: HTMLTableElement,
  tabs: HTMLElement,
  notes: HTMLElement,
  charts: HTMLElement,
): Promise<void> {
  const loaded = await loadData();
  if (!loaded.ok) {
    table.replaceChildren(caption(loaded.message));
    charts.replaceChildren(note(loaded.message, "alert"));
    return;
  }
  const data = loaded.value;
  let selected = 0;

  const buttons = data.sets.map((set, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.role = "tab";
    button.className = "dataset-tab";
    button.setAttribute("aria-selected", String(index === selected));
    button.tabIndex = index === selected ? 0 : -1;

    const score = document.createElement("span");
    score.textContent = percent.format(set.total.f1);
    button.append(`${shortSetLabel(set.label)} `, score);

    button.onclick = () => select(index);
    button.onkeydown = (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") return;
      event.preventDefault();
      const next =
        event.key === "Home" ? 0
          : event.key === "End" ? data.sets.length - 1
            : (index + (event.key === "ArrowRight" ? 1 : -1) + data.sets.length) % data.sets.length;
      select(next);
      buttons[next]?.focus();
    };
    return button;
  });

  function select(index: number): void {
    const set = data.sets[index];
    if (!set) return;
    selected = index;
    for (const [i, button] of buttons.entries()) {
      const active = i === index;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
    }
    scoreTable(table, set, data);
  }

  tabs.replaceChildren(...buttons);
  select(0);
  charts.replaceChildren(timingChart());
  renderMethodNotes(notes, data.methodology);
}

function shortSetLabel(label: string): string {
  if (label.includes("Nemotron")) return "Nemotron-PII";
  if (label.includes("generated")) return "Generated";
  if (label.includes("challenge")) return "Challenges";
  return label;
}

function scoreTable(table: HTMLTableElement, set: BenchmarkSet, data: BenchmarkData): void {
  const head = document.createElement("thead");
  head.append(headerRow(["category", "found", "correct", "F1", "missed", "false alarms", "entities"]));

  const body = document.createElement("tbody");
  for (const score of set.categories) {
    body.append(scoreRow(score.label.toLowerCase(), score));
  }

  const foot = document.createElement("tfoot");
  foot.append(scoreRow("all categories", set.total));

  const source = document.createElement("a");
  source.href = set.sourceUrl;
  source.textContent = set.source;
  const ignoredNote = set.ignoredPredictions > 0
    ? ` · ${integer.format(set.ignoredPredictions)} predictions in ignored annotation regions were not scored`
    : "";
  foot.append(wideRow("source", [
    source,
    ` · ${integer.format(set.documents)} synthetic documents · ${integer.format(set.negativeDocumentsWithFalsePositives)} of ${integer.format(set.negativeDocuments)} entity-free documents had a false positive${ignoredNote}`,
  ]));

  const hash = document.createElement("code");
  hash.textContent = data.model.sha256;
  const params = data.model.parameters ?? Math.floor(data.model.weightsBytes / 4);
  const sizeText = data.model.weightsBytes < 1_000_000
    ? `${(data.model.weightsBytes / 1_000).toFixed(0)} KB`
    : `${(data.model.weightsBytes / 1_000_000).toFixed(2)} MB`;
  foot.append(wideRow("model", [
    `${integer.format(params)} ${data.model.precision} parameters · ${sizeText} · epoch ${data.model.checkpointEpoch} · measured ${data.measuredAt} · sha256 `,
    hash,
  ]));

  table.replaceChildren(caption(`Exact-entity scores on ${integer.format(set.documents)} ${sentenceCase(set.label)} documents`), head, body, foot);
}

function headerRow(values: ReadonlyArray<string>): HTMLTableRowElement {
  const tr = document.createElement("tr");
  for (const value of values) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = value;
    tr.append(th);
  }
  return tr;
}

function scoreRow(label: string, score: Score): HTMLTableRowElement {
  const tr = document.createElement("tr");
  const th = document.createElement("th");
  th.scope = "row";
  th.textContent = label;
  tr.append(th);

  const cells: Array<string | HTMLElement> = [
    percent.format(score.recall),
    percent.format(score.precision),
    f1Cell(score.f1),
    integer.format(score.fn),
    integer.format(score.fp),
    integer.format(score.gold),
  ];
  for (const content of cells) {
    const td = document.createElement("td");
    td.append(content);
    tr.append(td);
  }
  return tr;
}

function f1Cell(value: number): HTMLElement {
  const wrap = document.createElement("span");
  wrap.className = "f1-cell";
  const track = document.createElement("span");
  track.className = "f1-track";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.className = "f1-fill";
  fill.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`;
  track.append(fill);
  wrap.append(track, percent.format(value));
  return wrap;
}

function renderMethodNotes(container: HTMLElement, method: BenchmarkData["methodology"]): void {
  const methodCol = document.createElement("div");
  const methodTitle = document.createElement("h3");
  methodTitle.textContent = "Methodology";
  const p1 = document.createElement("p");
  p1.textContent = `${method.task} ${method.sampling}`;
  const p2 = document.createElement("p");
  p2.textContent = `${method.evaluation} ${method.records}`;
  methodCol.append(methodTitle, p1, p2);

  const limitsCol = document.createElement("div");
  const limitsTitle = document.createElement("h3");
  limitsTitle.textContent = "Limits";
  const list = document.createElement("ul");
  list.className = "method-list";
  for (const text of method.limits) {
    const li = document.createElement("li");
    li.textContent = text;
    list.append(li);
  }
  limitsCol.append(limitsTitle, list);
  container.replaceChildren(methodCol, limitsCol);
}

/** Lower the leading capital of a data label so it reads inside a sentence; later capitals such as "PII" stay. */
function sentenceCase(label: string): string {
  return label.charAt(0).toLowerCase() + label.slice(1);
}

function timingChart(): HTMLElement {
  const figure = document.createElement("figure");
  figure.className = "bar-chart";

  const head = document.createElement("figcaption");
  const title = document.createElement("b");
  title.textContent = "Inference time on this device";
  const detail = document.createElement("span");
  detail.textContent = "median of 10 detect calls · lower is better";
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Run on this device";
  head.append(title, detail, button);
  figure.append(head);

  const idle: TimingRow[] = TIMING_LENGTHS.map((codeUnits) => ({
    name: `${integer.format(codeUnits)} UTF-16 units`,
    value: null,
    detail: "—",
  }));
  let body = timingBody(idle, null);
  const status = note("Loads the current model in a separate worker, warms up each length once, then times 10 complete detect calls at 128, 1,024, 8,192, and 32,768 UTF-16 units of fixed, non-sensitive text. Model download, setup, and warmup are excluded. There is no CPU baseline.");
  figure.append(body, status);

  let worker: Worker | undefined;
  button.onclick = () => {
    worker?.terminate();
    const current = new Worker(new URL("./benchmark-worker.ts", import.meta.url), { type: "module" });
    worker = current;
    button.disabled = true;
    status.textContent = "Starting the isolated benchmark worker…";
    current.onmessage = ({ data }: MessageEvent<BenchmarkReply>) => {
      if (data.kind === "progress") {
        status.textContent = data.message;
        return;
      }
      current.terminate();
      if (worker === current) worker = undefined;
      button.disabled = false;
      button.textContent = "Run again";
      if (data.kind === "error") {
        status.textContent = `Benchmark did not run: ${data.message}`;
        return;
      }
      const peak = Math.max(...data.timings.map(({ medianMilliseconds }) => medianMilliseconds), 0.1);
      const next = timingBody(
        data.timings.map((timing) => ({
          name: `${integer.format(timing.codeUnits)} UTF-16 units`,
          value: timing.medianMilliseconds,
          detail: `${formatMs(timing.medianMilliseconds)} · ${formatThroughput(timing.codeUnits, timing.medianMilliseconds)}`,
          featured: timing.codeUnits === 32_768,
        })),
        peak,
      );
      body.replaceWith(next);
      body = next;
      const p95Summary = data.timings.map((timing) => `${integer.format(timing.codeUnits)} units ${formatMs(timing.p95Milliseconds)}`).join(", ");
      status.textContent = `Loaded in ${formatMs(data.loadMilliseconds)} · ${data.adapter}. p95: ${p95Summary}. GPU resources released.`;
    };
    current.onerror = () => {
      current.terminate();
      if (worker === current) worker = undefined;
      button.disabled = false;
      status.textContent = "The benchmark worker stopped. No timing result was recorded.";
    };
    current.postMessage({ kind: "run", modelUrl: new URL("./model.json", location.href).href });
  };
  window.addEventListener("pagehide", () => worker?.terminate(), { once: true });
  return figure;
}

function timingBody(rows: ReadonlyArray<TimingRow>, max: number | null): HTMLElement {
  const list = document.createElement("div");
  list.className = "bar-rows";
  for (const row of rows) {
    const item = document.createElement("div");
    item.className = row.featured ? "bar-row bar-row-featured" : "bar-row";
    const name = document.createElement("span");
    name.className = "bar-name";
    name.textContent = row.name;
    const meter = document.createElement("span");
    meter.className = "bar-meter";
    meter.setAttribute("role", "img");
    meter.setAttribute("aria-label", row.value === null ? "not measured" : row.detail);
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    if (row.value !== null && max !== null) fill.style.width = `${Math.max(2, (row.value / max) * 100)}%`;
    meter.append(fill);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = row.detail;
    item.append(name, meter, value);
    list.append(item);
  }
  return list;
}

function note(content: string | ReadonlyArray<string | HTMLElement>, role?: string): HTMLParagraphElement {
  const paragraph = document.createElement("p");
  paragraph.className = "bar-chart-note";
  if (role) paragraph.setAttribute("role", role);
  paragraph.append(...(typeof content === "string" ? [content] : content));
  return paragraph;
}

function caption(text: string): HTMLTableCaptionElement {
  const element = document.createElement("caption");
  element.textContent = text;
  return element;
}

function wideRow(label: string, content: ReadonlyArray<string | HTMLElement>): HTMLTableRowElement {
  const tr = document.createElement("tr");
  const head = document.createElement("th");
  head.scope = "row";
  head.textContent = label;
  const cell = document.createElement("td");
  cell.colSpan = 6;
  cell.append(...content);
  tr.append(head, cell);
  return tr;
}

async function loadData(): Promise<LoadResult> {
  let response: Response;
  try {
    response = await fetch(new URL("./benchmark.json", location.href));
  } catch {
    return { ok: false, message: "Benchmark data could not be downloaded. Reload the page to try again." };
  }
  if (!response.ok) return { ok: false, message: `Benchmark data could not be downloaded (HTTP ${response.status}).` };

  let value: unknown;
  try {
    value = await response.json();
  } catch {
    return { ok: false, message: "Benchmark data is not valid JSON." };
  }
  const data = parseData(value);
  return data === null
    ? { ok: false, message: "Benchmark data does not match the expected format." }
    : { ok: true, value: data };
}

function parseData(value: unknown): BenchmarkData | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const measuredAt = Reflect.get(value, "measuredAt");
  const model = parseModel(Reflect.get(value, "model"));
  const methodology = parseMethod(Reflect.get(value, "methodology"));
  const rawSets = Reflect.get(value, "sets");
  if (typeof measuredAt !== "string" || model === null || methodology === null || !Array.isArray(rawSets)) return null;
  const sets: BenchmarkSet[] = [];
  for (const item of rawSets) {
    const set = parseSet(item);
    if (set === null) return null;
    sets.push(set);
  }
  return { measuredAt, model, methodology, sets };
}

function parseModel(value: unknown): BenchmarkData["model"] | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const sha256 = Reflect.get(value, "sha256");
  const weightsBytes = Reflect.get(value, "weightsBytes");
  const parameters = Reflect.get(value, "parameters");
  const precision = Reflect.get(value, "precision");
  const checkpointEpoch = Reflect.get(value, "checkpointEpoch");
  const validParams = parameters === undefined || finite(parameters);
  return typeof sha256 === "string" && /^[0-9a-f]{64}$/.test(sha256)
    && finite(weightsBytes) && validParams && typeof precision === "string" && finite(checkpointEpoch)
    ? { sha256, weightsBytes, ...(parameters !== undefined ? { parameters } : {}), precision, checkpointEpoch }
    : null;
}

function parseMethod(value: unknown): BenchmarkData["methodology"] | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const task = Reflect.get(value, "task");
  const sampling = Reflect.get(value, "sampling");
  const evaluation = Reflect.get(value, "evaluation");
  const records = Reflect.get(value, "records");
  const limits = Reflect.get(value, "limits");
  return typeof task === "string" && typeof sampling === "string" && typeof evaluation === "string"
    && typeof records === "string" && strings(limits)
    ? { task, sampling, evaluation, records, limits }
    : null;
}

function parseSet(value: unknown): BenchmarkSet | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const label = Reflect.get(value, "label");
  const source = Reflect.get(value, "source");
  const sourceUrl = Reflect.get(value, "sourceUrl");
  const documents = Reflect.get(value, "documents");
  const negativeDocuments = Reflect.get(value, "negativeDocuments");
  const negativeDocumentsWithFalsePositives = Reflect.get(value, "negativeDocumentsWithFalsePositives");
  const ignoredPredictions = Reflect.get(value, "ignoredPredictions");
  const total = parseScore(Reflect.get(value, "total"));
  const rawCategories = Reflect.get(value, "categories");
  if (
    typeof label !== "string" || typeof source !== "string" || typeof sourceUrl !== "string"
    || !finite(documents) || !finite(negativeDocuments) || !finite(negativeDocumentsWithFalsePositives)
    || !finite(ignoredPredictions) || total === null || !Array.isArray(rawCategories)
  ) return null;
  const categories: Array<Score & { readonly label: string }> = [];
  for (const item of rawCategories) {
    if (typeof item !== "object" || item === null || Array.isArray(item)) return null;
    const category = Reflect.get(item, "label");
    const score = parseScore(item);
    if (typeof category !== "string" || score === null) return null;
    categories.push({ label: category, ...score });
  }
  return { label, source, sourceUrl, documents, negativeDocuments, negativeDocumentsWithFalsePositives, ignoredPredictions, total, categories };
}

function parseScore(value: unknown): Score | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const gold = Reflect.get(value, "gold");
  const fp = Reflect.get(value, "fp");
  const fn = Reflect.get(value, "fn");
  const precision = Reflect.get(value, "precision");
  const recall = Reflect.get(value, "recall");
  const f1 = Reflect.get(value, "f1");
  return finite(gold) && finite(fp) && finite(fn) && finite(precision) && finite(recall) && finite(f1)
    ? { gold, fp, fn, precision, recall, f1 }
    : null;
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}
