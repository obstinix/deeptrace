import recorded from "../data/responses.json" with { type: "json" };
import spec from "../data/openapi.json" with { type: "json" };

type Schema = Record<string, any>;
export interface Field { name: string; type: string; required: boolean; default?: string; limits: string[]; description: string; choices?: string[]; children?: Field[] }
export interface Case { name: string; status: number; duration_ms: number; headers: Record<string, string>; body: unknown }
export interface Operation {
  id: string;
  method: "GET" | "POST" | "DELETE";
  path: string;
  group: string;
  title: string;
  description: string;
  access: string;
  path_parameters: Field[];
  query: Field[];
  body: { kind: "file" | "json"; fields: Field[] } | null;
  response: Field[];
  errors: { code: string; status: number; meaning: string }[];
  cases: Case[];
}

const schemas = spec.components.schemas as Record<string, Schema>;
const catalogue = spec["x-error-codes"] as Record<string, { status: number; meaning: string }>;
const cases = recorded.cases as unknown as Record<string, Case[]>;

export const GROUPS = [
  { name: "Examine", slug: "examine", text: "Score the faces in a photo or a video." },
  { name: "Video jobs", slug: "video-jobs", text: "Follow and cancel videos that a worker examines in the background." },
  { name: "Explain", slug: "explain", text: "Ask why a face got its score, with LIME or SHAP." },
  { name: "Webhooks", slug: "webhooks", text: "Let the server call you when a job ends." },
  { name: "Models", slug: "models", text: "See, load and refresh the models." },
  { name: "Keys", slug: "keys", text: "Create and revoke keys, and see how they are used." },
  { name: "System", slug: "system", text: "Check whether the server is ready." },
];
export const TIERS = Object.values(spec["x-tiers"]);
export const ERRORS = Object.entries(catalogue).map(([code, entry]) => ({ code, ...entry }));
export const VERSION = spec.info.version;

const resolve = (schema: Schema): Schema => (schema.$ref ? { ...schemas[schema.$ref.split("/").pop()!], ...schema, $ref: undefined } : schema);

function typeOf(raw: Schema): string {
  const schema = resolve(raw);
  const options = schema.anyOf ?? schema.oneOf;
  if (options) return options.map(typeOf).join(" or ");
  if (schema.type === "array") return `list of ${typeOf(schema.items ?? {})}`;
  if (schema.format === "binary" || schema.contentMediaType) return "file";
  if (schema.type === "object") return "object";
  if (schema.enum && !schema.type) return "text";
  return ({ string: "text", integer: "whole number", number: "number", boolean: "true or false", null: "null" } as Record<string, string>)[schema.type] ?? "any";
}

function choicesOf(raw: Schema): string[] | undefined {
  const schema = resolve(raw);
  const found = schema.enum ?? (schema.const !== undefined ? [schema.const] : undefined) ?? (schema.items ? choicesOf(schema.items) : undefined)
    ?? (schema.anyOf ?? []).flatMap((option: Schema) => choicesOf(option) ?? []);
  return found?.length ? found.map(String) : undefined;
}

function limitsOf(raw: Schema): string[] {
  const s = resolve(raw);
  return [
    s.minimum !== undefined && `at least ${s.minimum}`, s.exclusiveMinimum !== undefined && `more than ${s.exclusiveMinimum}`, s.maximum !== undefined && `at most ${s.maximum}`,
    s.minLength && `at least ${s.minLength} character${s.minLength > 1 ? "s" : ""}`, s.maxLength && `at most ${s.maxLength} characters`, s.minItems && `at least ${s.minItems}`,
  ].filter((limit): limit is string => Boolean(limit));
}

function objectIn(raw: Schema): Schema | undefined {
  const schema = resolve(raw);
  if (schema.properties) return schema;
  if (schema.items) return objectIn(schema.items);
  if (typeof schema.additionalProperties === "object") return objectIn(schema.additionalProperties);
  for (const option of schema.anyOf ?? []) {
    const found = objectIn(option);
    if (found) return found;
  }
  return undefined;
}

function fields(raw: Schema | undefined, depth = 0): Field[] {
  const schema = raw && objectIn(raw);
  if (!schema) return [];
  return Object.entries(schema.properties as Record<string, Schema>).map(([name, property]) => {
    const full = resolve(property);
    const nested = depth < 3 ? fields(property, depth + 1) : [];
    return {
      name, type: typeOf(property), required: (schema.required ?? []).includes(name), limits: limitsOf(property), choices: choicesOf(property),
      description: property.description ?? "", ...(full.default !== undefined && full.default !== null ? { default: typeof full.default === "string" ? full.default || "empty" : JSON.stringify(full.default) } : {}),
      ...(nested.length ? { children: nested } : {}),
    };
  });
}

const parameter = (p: Schema): Field => ({
  name: p.name, type: typeOf(p.schema), required: Boolean(p.required), description: p.description ?? "", limits: limitsOf(p.schema), choices: choicesOf(p.schema),
  ...(p.schema.default !== undefined ? { default: String(p.schema.default) } : {}),
});

export const anchor = (method: string, path: string): string => `${method}${path.replace("/api", "")}`.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/-$/, "") || "get-root";

const ORDER = ["/api/predict/image", "/api/predict/group", "/api/predict/ensemble", "/api/compare", "/api/predict/video", "/api/predict/video/sync", "/api/predict/audio"];
const place = (path: string) => (ORDER.includes(path) ? ORDER.indexOf(path) : ORDER.length);

export const OPERATIONS: Operation[] = Object.entries(spec.paths as Record<string, Record<string, Schema>>)
  .flatMap(([path, methods]) => Object.entries(methods).map(([method, o]): Operation => {
    const content = o.requestBody?.content ?? {};
    const [kind, body] = Object.entries(content)[0] as [string, Schema] ?? [];
    const success = Object.entries(o.responses as Record<string, Schema>).find(([status]) => status.startsWith("2"))?.[1];
    const parameters = (o.parameters ?? []) as Schema[];
    return {
      id: anchor(method, path), method: method.toUpperCase() as Operation["method"], path, group: o.tags[0], title: o.summary, description: o.description ?? "", access: o["x-access"],
      path_parameters: parameters.filter((p) => p.in === "path").map(parameter), query: parameters.filter((p) => p.in === "query").map(parameter),
      body: body ? { kind: kind.startsWith("multipart") ? "file" : "json", fields: fields(body.schema).map((f) => (kind.startsWith("multipart") ? { ...f, type: "file", description: f.description || fileHint(path) } : f)) } : null,
      response: fields(success?.content?.["application/json"]?.schema),
      errors: (o["x-errors"] as string[]).map((code) => ({ code, ...catalogue[code] })),
      cases: cases[`${method.toUpperCase()} ${path}`] ?? [],
    };
  }))
  .sort((a, b) => place(a.path) - place(b.path) || a.path.localeCompare(b.path) || "GPD".indexOf(a.method[0]) - "GPD".indexOf(b.method[0]));

function fileHint(path: string): string {
  if (path.includes("video")) return "The video: MP4, MOV, WebM, MKV, AVI, FLV or M4V.";
  if (path.includes("audio")) return "The recording: MP3, WAV, FLAC, M4A, OGG, AAC, WMA or Opus.";
  return "The photo: JPEG, PNG or WebP.";
}

export const groupOf = (name: string) => GROUPS.find((group) => group.name === name)!;
export const needs = (access: string): string => ({ public: "No key needed", "any key": "Any key", "pro or admin": "A pro or admin key", admin: "An admin key" })[access] ?? access;
export const webhooks = recorded.webhooks as unknown as {
  events: Record<string, { headers: Record<string, string>; body: any }>;
  example: { secret: string; timestamp: string; body: string; signature: string };
};
