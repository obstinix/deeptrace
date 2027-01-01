import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

const root = join(process.cwd(), "..", "reports");

export function report<T = any>(...path: string[]): T | null {
  const file = join(root, ...path);
  return existsSync(file) ? (JSON.parse(readFileSync(file, "utf-8")) as T) : null;
}

export const percent = (x: number | null | undefined, digits = 1): string => (x == null ? "not measured yet" : `${(x * 100).toFixed(digits)}%`);
export const range = ([low, high]: number[], digits = 1): string => `${(low * 100).toFixed(digits)} to ${(high * 100).toFixed(digits)}%`;
export const count = (x: number): string => x.toLocaleString("en");
