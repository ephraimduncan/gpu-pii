import { expect, test } from "bun:test";
import { createDetector } from "../src/index";

test("an environment without WebGPU returns an error, not an empty prediction", async () => {
  const result = await createDetector({ modelUrl: "http://127.0.0.1:1/model.json" });
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.error.code).toBe("WEBGPU_UNAVAILABLE");
});
