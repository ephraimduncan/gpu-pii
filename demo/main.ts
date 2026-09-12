import "./style.css";
import type { Reply } from "./worker";

const input = document.querySelector("textarea");
const detect = document.querySelector<HTMLButtonElement>("#detect");
const sample = document.querySelector<HTMLButtonElement>("#sample");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
const spans = document.querySelector("#spans");
const runtime = document.querySelector("#runtime");
if (!input || !detect || !sample || !status || !error || !result || !spans || !runtime) throw new Error("Missing demo elements");

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
let revision = 0;
let busy = true;
worker.postMessage({ kind: "load", url: new URL("./model.json", location.href).href });

worker.onmessage = ({ data }: MessageEvent<Reply>) => {
  busy = false;
  detect.disabled = false;
  if (data.kind === "error") {
    error.textContent = data.message;
    status.textContent = "Inference did not complete. There are no valid results.";
    result.replaceChildren();
    spans.replaceChildren();
    return;
  }
  if (data.kind === "ready") {
    runtime.textContent = "WebGPU · FP32 · on device";
    status.textContent = "Model ready. Enter text or load the example.";
    return;
  }
  if (data.id !== revision) {
    status.textContent = "Text changed. Select Detect PII for new results.";
    return;
  }
  result.replaceChildren();
  spans.replaceChildren();
  let cursor = 0;
  for (const span of data.spans) {
    result.append(document.createTextNode(data.text.slice(cursor, span.start)));
    const mark = document.createElement("mark");
    mark.textContent = data.text.slice(span.start, span.end);
    mark.title = span.label;
    result.append(mark);
    const item = document.createElement("li");
    const category = document.createElement("strong");
    category.textContent = span.label.replaceAll("_", " ");
    const value = document.createElement("bdi");
    value.textContent = data.text.slice(span.start, span.end);
    item.append(category, document.createTextNode(" · "), value, document.createTextNode(` [${span.start}, ${span.end})`));
    spans.append(item);
    cursor = span.end;
  }
  result.append(document.createTextNode(data.text.slice(cursor)));
  const count = data.spans.length;
  status.textContent = count ? `${count} ${count === 1 ? "span" : "spans"} detected in ${data.milliseconds.toFixed(1)} ms.` : "No PII detected. The model can miss sensitive information.";
};
worker.onerror = () => {
  busy = false;
  detect.disabled = true;
  error.textContent = "The inference worker stopped. Reload the page to try again.";
  status.textContent = "Inference unavailable. There are no valid results.";
  result.replaceChildren();
  spans.replaceChildren();
};
detect.onclick = () => {
  if (busy) return;
  busy = true;
  detect.disabled = true;
  error.textContent = "";
  status.textContent = "The model is inspecting the text…";
  result.replaceChildren();
  spans.replaceChildren();
  worker.postMessage({ kind: "detect", id: ++revision, text: input.value });
};
input.oninput = () => {
  revision++;
  result.textContent = "Text changed. Select Detect PII for new results.";
  spans.replaceChildren();
};
sample.onclick = () => {
  input.value = "Please contact Maya Chen at maya.chen@example.com or +1 (415) 555-0134 ext. 82.\nDate of birth: 1991-04-03.\nMail to 42 Maple Street, Apt 3, Boston, MA 02110.\nSSN: 123-45-6789. Card: 4111 1111 1111 1111.\nClient IP: 2001:db8::1.\nThe meeting is on 2026-10-12. The total is $42.75.";
  input.dispatchEvent(new Event("input"));
  input.focus();
};
window.addEventListener("pagehide", () => worker.terminate());
