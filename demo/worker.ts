import { createDetector } from "../src/index";
import type { Detector, Span } from "../src/index";

/** Messages contain local input only and never leave this worker's device. */
export type Reply =
  | { kind: "ready" }
  | { kind: "result"; id: number; text: string; spans: Span[]; milliseconds: number }
  | { kind: "error"; message: string };

let detector: Detector | undefined;
const send = (reply: Reply) => postMessage(reply);

self.onmessage = async ({ data }: MessageEvent<unknown>) => {
  if (typeof data !== "object" || data === null || !("kind" in data)) return;
  if (data.kind === "load" && "url" in data && typeof data.url === "string") {
    const loaded = await createDetector({ modelUrl: data.url });
    if (!loaded.ok) {
      send({ kind: "error", message: loaded.error.message });
      return;
    }
    detector?.dispose();
    detector = loaded.value;
    send({ kind: "ready" });
  }
  if (data.kind === "detect" && "text" in data && typeof data.text === "string" && "id" in data && typeof data.id === "number") {
    if (!detector) {
      send({ kind: "error", message: "The model is not ready. Reload the page to try again." });
      return;
    }
    const start = performance.now();
    const result = await detector.detect(data.text);
    if (!result.ok) send({ kind: "error", message: result.error.message });
    else send({ kind: "result", id: data.id, text: data.text, spans: result.value, milliseconds: performance.now() - start });
  }
};
