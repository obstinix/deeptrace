import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const folder = process.argv[2] ?? "dist/models";
const manifest = JSON.parse(await readFile(join(folder, "manifest.json"), "utf-8"));
for (const { file, bytes, sha256 } of [manifest, manifest.finder]) {
  const data = await readFile(join(folder, file));
  const found = createHash("sha256").update(data).digest("hex");
  if (data.length !== bytes || found !== sha256) {
    console.error(`${file} is ${data.length} bytes with SHA-256 ${found}, but the manifest says ${bytes} and ${sha256}`);
    process.exit(1);
  }
  console.log(`${file}: ${data.length} bytes, hash matches`);
}
