import "./style.css";
import { LABELS } from "../src/features";
import type { Label, Span } from "../src/index";
import { examples } from "./examples";
import { mountBenchmarks } from "./benchmarks";
import type { Reply } from "./worker";

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing demo element: #${id}`);
  return element as T;
}

const input = byId<HTMLTextAreaElement>("input");
const highlight = byId<HTMLPreElement>("highlight");
const redacted = byId<HTMLPreElement>("redacted");
const files = byId("files");
const name = byId("doc-name");
const meta = byId("doc-meta");
const note = byId("doc-note");
const timing = byId("doc-timing");
const categories = byId("categories");
const spansList = byId("spans");
const error = byId("error");
const inspectBtn = byId<HTMLButtonElement>("mode-inspect");
const redactBtn = byId<HTMLButtonElement>("mode-redact");
const copyRedactedBtn = byId<HTMLButtonElement>("copy-redacted");
const copyApiBtn = byId<HTMLButtonElement>("copy-api");
const apiCode = byId("api-code");
const table = byId<HTMLTableElement>("score-table");
const datasetTabs = byId("dataset-tabs");
const scoreNotes = byId("score-notes");
const charts = byId("charts");

void mountBenchmarks(table, datasetTabs, scoreNotes, charts);

let mode: "inspect" | "redact" = "inspect";
let activeCategory: Label | null = null;
let activeSpan: number | null = null;
let latest: { text: string; spans: Span[] } = { text: "", spans: [] };

const counters = LABELS.map((label) => {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "category-filter";
  button.dataset.count = "0";
  button.disabled = true;
  button.setAttribute("aria-pressed", "false");
  const text = document.createElement("span");
  text.textContent = label.replaceAll("_", " ").toLowerCase();
  const count = document.createElement("b");
  count.textContent = "0";
  button.append(text, count);
  button.onclick = () => {
    activeCategory = activeCategory === label ? null : label;
    activeSpan = null;
    syncCategoryButtons();
    renderResult();
  };
  item.append(button);
  categories.append(item);
  return { label, button, count };
});

const emptySpans = (text: string): void => {
  const item = document.createElement("li");
  item.className = "empty-state";
  item.textContent = text;
  spansList.replaceChildren(item);
};
emptySpans("Loading the model…");

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
let revision = 0;
let ready = false;
let busy = false;
worker.postMessage({ kind: "load", url: new URL("./model.json", location.href).href });

worker.onmessage = ({ data }: MessageEvent<Reply>) => {
  if (data.kind === "error") {
    busy = false;
    error.textContent = data.message;
    meta.textContent = "unavailable";
    copyRedactedBtn.disabled = true;
    emptySpans("Inference unavailable.");
    return;
  }
  if (data.kind === "ready") {
    ready = true;
    meta.textContent = "model ready";
    detect();
    return;
  }
  busy = false;
  if (data.id !== revision) {
    detect();
    return;
  }
  latest = { text: data.text, spans: data.spans };
  activeSpan = null;

  for (const counter of counters) {
    const count = data.spans.filter((span) => span.label === counter.label).length;
    counter.button.dataset.count = String(count);
    counter.button.disabled = count === 0;
    counter.count.textContent = String(count);
  }
  if (activeCategory && !data.spans.some((span) => span.label === activeCategory)) {
    activeCategory = null;
  }
  syncCategoryButtons();
  renderResult();

  const count = data.spans.length;
  copyRedactedBtn.disabled = count === 0;
  meta.textContent = count === 0 ? "no entities" : `${count} ${count === 1 ? "entity" : "entities"}`;
  timing.textContent = `${data.milliseconds.toFixed(1)} ms on device`;
};

worker.onerror = () => {
  ready = false;
  error.textContent = "The inference worker stopped. Reload the page to try again.";
  meta.textContent = "unavailable";
  copyRedactedBtn.disabled = true;
};

function syncCategoryButtons(): void {
  for (const counter of counters) {
    counter.button.setAttribute("aria-pressed", String(activeCategory === counter.label));
  }
}

function syncMarkEmphasis(): void {
  const surface = mode === "inspect" ? highlight : redacted;
  for (const mark of surface.querySelectorAll<HTMLElement>("mark[data-index]")) {
    const index = Number(mark.dataset.index);
    const label = mark.dataset.label as Label;
    const categoryHidden = activeCategory !== null && label !== activeCategory;
    const isFocused = activeSpan !== null && index === activeSpan;
    const isDimmed = categoryHidden || (activeSpan !== null && !isFocused);
    mark.classList.toggle("is-active", isFocused);
    mark.classList.toggle("is-dimmed", isDimmed);
  }
}

function renderResult(): void {
  const { text, spans } = latest;
  highlight.replaceChildren();
  redacted.replaceChildren();
  spansList.replaceChildren();

  let cursor = 0;
  let shownCount = 0;

  for (const [index, span] of spans.entries()) {
    const value = text.slice(span.start, span.end);
    const labelText = span.label.replaceAll("_", " ").toLowerCase();
    const prefix = text.slice(cursor, span.start);

    highlight.append(prefix);
    const mark = document.createElement("mark");
    mark.className = "pii";
    mark.dataset.index = String(index);
    mark.dataset.label = span.label;
    mark.title = labelText;
    mark.textContent = value;
    highlight.append(mark);

    redacted.append(prefix);
    const token = document.createElement("mark");
    token.className = "redacted-token";
    token.dataset.index = String(index);
    token.dataset.label = span.label;
    token.textContent = `[${span.label}]`;
    redacted.append(token);

    cursor = span.end;

    if (activeCategory !== null && span.label !== activeCategory) continue;
    shownCount += 1;

    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const category = document.createElement("span");
    category.textContent = labelText;
    const content = document.createElement("span");
    content.textContent = value;
    const offsets = document.createElement("span");
    offsets.textContent = `${span.start}–${span.end}`;
    button.append(category, content, offsets);

    const focusMark = () => {
      activeSpan = index;
      syncMarkEmphasis();
    };
    const clearMark = () => {
      if (activeSpan === index) {
        activeSpan = null;
        syncMarkEmphasis();
      }
    };
    button.onmouseenter = focusMark;
    button.onfocus = focusMark;
    button.onmouseleave = clearMark;
    button.onblur = clearMark;
    button.onclick = () => {
      activeSpan = index;
      syncMarkEmphasis();
      const target = (mode === "inspect" ? highlight : redacted).querySelector<HTMLElement>(`mark[data-index="${index}"]`);
      target?.scrollIntoView({ block: "nearest" });
      if (mode === "inspect") {
        input.scrollTop = highlight.scrollTop;
        input.focus({ preventScroll: true });
        input.setSelectionRange(span.start, span.end);
      }
    };
    item.append(button);
    spansList.append(item);
  }

  const tail = `${text.slice(cursor)}\n`;
  highlight.append(tail);
  redacted.append(tail);
  highlight.scrollTop = input.scrollTop;
  highlight.scrollLeft = input.scrollLeft;

  if (spans.length === 0) {
    emptySpans("No entities found. The model can miss sensitive text.");
  } else if (shownCount === 0) {
    emptySpans("No entities in this category.");
  }
  syncMarkEmphasis();
}

function buildRedactedText(text: string, spans: ReadonlyArray<Span>): string {
  let out = "";
  let cursor = 0;
  for (const span of spans) {
    out += text.slice(cursor, span.start);
    out += `[${span.label}]`;
    cursor = span.end;
  }
  return out + text.slice(cursor);
}

function setMode(next: "inspect" | "redact"): void {
  mode = next;
  const inspecting = next === "inspect";
  inspectBtn.setAttribute("aria-pressed", String(inspecting));
  redactBtn.setAttribute("aria-pressed", String(!inspecting));
  input.hidden = !inspecting;
  highlight.hidden = !inspecting;
  redacted.hidden = inspecting;
  if (inspecting) {
    highlight.scrollTop = input.scrollTop;
    highlight.scrollLeft = input.scrollLeft;
  } else {
    redacted.scrollTop = input.scrollTop;
  }
  syncMarkEmphasis();
}

inspectBtn.onclick = () => setMode("inspect");
redactBtn.onclick = () => setMode("redact");

function wireCopy(button: HTMLButtonElement, getText: () => string, idleLabel: string): void {
  let resetTimer: number | undefined;
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(getText());
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    window.clearTimeout(resetTimer);
    resetTimer = window.setTimeout(() => {
      button.textContent = idleLabel;
    }, 1500);
  };
}

wireCopy(copyRedactedBtn, () => buildRedactedText(latest.text, latest.spans), "Copy redacted");
wireCopy(copyApiBtn, () => apiCode.textContent?.trim() ?? "", "Copy");

const detect = (): void => {
  if (!ready || busy) return;
  busy = true;
  worker.postMessage({ kind: "detect", id: revision, text: input.value });
};

const refresh = (): void => {
  revision += 1;
  highlight.textContent = `${input.value}\n`;
  highlight.scrollTop = input.scrollTop;
  highlight.scrollLeft = input.scrollLeft;
  detect();
};

input.oninput = () => {
  for (const button of files.querySelectorAll("button")) button.setAttribute("aria-pressed", "false");
  name.textContent = "your-text.txt";
  note.textContent = "Edited in this browser. The text is not sent or saved.";
  refresh();
};
input.onscroll = () => {
  highlight.scrollTop = input.scrollTop;
  highlight.scrollLeft = input.scrollLeft;
};

for (const example of examples) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "file-row";
  button.setAttribute("aria-pressed", "false");
  button.textContent = example.id;
  button.onclick = () => {
    for (const other of files.querySelectorAll("button")) other.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-pressed", "true");
    activeCategory = null;
    activeSpan = null;
    syncCategoryButtons();
    input.value = example.text;
    input.scrollTop = 0;
    redacted.scrollTop = 0;
    name.textContent = example.id;
    note.textContent = example.note;
    refresh();
  };
  files.append(button);
}

files.querySelector("button")?.click();
window.addEventListener("pagehide", () => worker.terminate());
