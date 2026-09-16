import "./style.css";
import { LABELS } from "../src/features";
import { examples } from "./examples";
import { mountBenchmarks } from "./benchmarks";
import type { Reply } from "./worker";

const input = document.querySelector("textarea");
const highlight = document.querySelector<HTMLPreElement>("#highlight");
const files = document.querySelector<HTMLElement>("#files");
const name = document.querySelector<HTMLElement>("#doc-name");
const meta = document.querySelector<HTMLElement>("#doc-meta");
const note = document.querySelector<HTMLElement>("#doc-note");
const timing = document.querySelector<HTMLElement>("#doc-timing");
const categories = document.querySelector<HTMLElement>("#categories");
const spans = document.querySelector<HTMLElement>("#spans");
const error = document.querySelector<HTMLElement>("#error");
const table = document.querySelector("table");
const scoreNotes = document.querySelector<HTMLElement>("#score-notes");
const charts = document.querySelector<HTMLElement>("#charts");
if (!input || !highlight || !files || !name || !meta || !note || !timing || !categories || !spans || !error || !table || !scoreNotes || !charts) throw new Error("Missing demo elements");

void mountBenchmarks(table, scoreNotes, charts);

const counters = LABELS.map((label) => {
  const item = document.createElement("li");
  item.dataset.count = "0";
  const text = document.createElement("span");
  text.textContent = label.replaceAll("_", " ").toLowerCase();
  const count = document.createElement("b");
  count.textContent = "0";
  item.append(text, count);
  categories.append(item);
  return { label, item, count };
});
const emptySpans = (text: string): void => {
  const item = document.createElement("li");
  item.textContent = text;
  spans.replaceChildren(item);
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
  highlight.replaceChildren();
  spans.replaceChildren();
  let cursor = 0;
  for (const span of data.spans) {
    const value = data.text.slice(span.start, span.end);
    const label = span.label.replaceAll("_", " ").toLowerCase();
    highlight.append(data.text.slice(cursor, span.start));
    const mark = document.createElement("mark");
    mark.className = "pii";
    mark.title = label;
    mark.textContent = value;
    highlight.append(mark);
    cursor = span.end;

    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const category = document.createElement("span");
    category.textContent = label;
    const content = document.createElement("span");
    content.textContent = value;
    const offsets = document.createElement("span");
    offsets.textContent = `${span.start}–${span.end}`;
    button.append(category, content, offsets);
    button.onclick = () => {
      input.focus();
      input.setSelectionRange(span.start, span.end);
    };
    item.append(button);
    spans.append(item);
  }
  highlight.append(`${data.text.slice(cursor)}\n`);
  for (const counter of counters) {
    const count = data.spans.filter((span) => span.label === counter.label).length;
    counter.item.dataset.count = String(count);
    counter.count.textContent = String(count);
  }
  const count = data.spans.length;
  if (count === 0) emptySpans("No entities found. The model can miss sensitive text.");
  meta.textContent = count === 0 ? "no entities" : `${count} ${count === 1 ? "entity" : "entities"}`;
  timing.textContent = `${data.milliseconds.toFixed(1)} ms on device`;
};
worker.onerror = () => {
  ready = false;
  error.textContent = "The inference worker stopped. Reload the page to try again.";
  meta.textContent = "unavailable";
};

const detect = (): void => {
  if (!ready || busy) return;
  busy = true;
  worker.postMessage({ kind: "detect", id: revision, text: input.value });
};

const refresh = (): void => {
  revision += 1;
  highlight.textContent = `${input.value}\n`;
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
    input.value = example.text;
    input.scrollTop = 0;
    name.textContent = example.id;
    note.textContent = example.note;
    refresh();
  };
  files.append(button);
}
files.querySelector("button")?.click();
window.addEventListener("pagehide", () => worker.terminate());
