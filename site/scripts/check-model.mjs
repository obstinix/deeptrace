// The deployed model must be exactly the file that the manifest describes.
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const folder = process.argv[2] ?? "dist/models";
const manifest = JSON.parse(await readFile(join(folder, "manifest.json"), "utf-8"));
const data = await readFile(join(folder, manifest.file));
const sha256 = createHash("sha256").update(data).digest("hex");
if (data.length !== manifest.bytes || sha256 !== manifest.sha256) {
  console.error(`${manifest.file} is ${data.length} bytes with SHA-256 ${sha256}, but the manifest says ${manifest.bytes} and ${manifest.sha256}`);
  process.exit(1);
}
console.log(`${manifest.file}: ${data.length} bytes, hash matches`);
