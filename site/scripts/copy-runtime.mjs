// Puts the files that are fetched at run time into public/runtime: the face detector model from the
// Python package and the MediaPipe runtime from npm. Nothing is loaded from another server.
import { copyFile, mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const site = join(dirname(fileURLToPath(import.meta.url)), "..");
const target = join(site, "public", "runtime");
const mediapipe = join(site, "node_modules", "@mediapipe", "tasks-vision", "wasm");
await mkdir(target, { recursive: true });
await Promise.all([
  [join(mediapipe, "vision_wasm_module_internal.js"), "vision_wasm_module_internal.js"],
  [join(mediapipe, "vision_wasm_module_internal.wasm"), "vision_wasm_module_internal.wasm"],
  [join(site, "..", "src", "deepfake_recognition", "assets", "blaze_face_short_range.tflite"), "blaze_face_short_range.tflite"],
].map(([from, name]) => copyFile(from, join(target, name))));
