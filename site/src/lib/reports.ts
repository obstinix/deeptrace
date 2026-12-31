// Reads the evaluation reports at build time. Nothing on the results page is typed by hand.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

// The build runs in site/, and so do the tests
const root = join(process.cwd(), "..", "reports");
export function report<T = any>(...path: string[]): T | null {
  const file = join(root, ...path);
  return existsSync(file) ? (JSON.parse(readFileSync(file, "utf-8")) as T) : null;
}
export const models = (): string[] =>
  existsSync(root) ? readdirSync(root, { withFileTypes: true }).filter((d) => d.isDirectory() && d.name !== "data").map((d) => d.name) : [];

export const percent = (x: number | null | undefined, digits = 1): string => (x == null ? "not measured yet" : `${(x * 100).toFixed(digits)}%`);
