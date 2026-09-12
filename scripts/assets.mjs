import { readFile, readdir, mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { gzipSync, brotliCompressSync } from "node:zlib";

const root = process.argv[2] ?? "dist";
const model = await readFile(join(root, "model.bin"));
const manifest = await readFile(join(root, "model.json"));
for (const kind of ["corrupt", "truncated"]) {
  await mkdir(join(root, kind), { recursive: true });
  await writeFile(join(root, kind, "model.json"), manifest);
  const bytes = kind === "truncated" ? model.subarray(0, model.length - 4) : Buffer.from(model);
  if (kind === "corrupt") bytes[100] ^= 1;
  await writeFile(join(root, kind, "model.bin"), bytes);
}
const assets = await readdir(join(root, "assets"));
const runtime = ["index.html", "model.json", "model.bin", ...assets.filter(name => !name.startsWith("browser-")).map(name => `assets/${name}`)];
const rows = [];
for (const path of [...runtime, "lib/gpu-pii.js"]) {
  const bytes = await readFile(join(root, path));
  rows.push({ path, bytes: bytes.length, gzipBytes: gzipSync(bytes).length, brotliBytes: brotliCompressSync(bytes).length });
}
const total = rows.filter(row => row.path !== "lib/gpu-pii.js").reduce((sum, row) => ({ bytes: sum.bytes + row.bytes, gzipBytes: sum.gzipBytes + row.gzipBytes, brotliBytes: sum.brotliBytes + row.brotliBytes }), { bytes: 0, gzipBytes: 0, brotliBytes: 0 });
await mkdir("reports", { recursive: true });
await writeFile("reports/assets.json", JSON.stringify({ runtime: rows, demoTotal: total, compression: "gzip/Brotli are offline measurements. Actual transfers depend on server compression and caching. Verification pages and fixtures are not demo downloads." }, null, 2) + "\n");
console.log(JSON.stringify({ demoTotal: total, libraryBytes: rows.at(-1).bytes }));
