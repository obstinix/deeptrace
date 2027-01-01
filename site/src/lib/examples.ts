import type { Field, Operation } from "./api";

export type Language = "cURL" | "Python" | "JavaScript" | "Go";
export const LANGUAGES: Language[] = ["cURL", "Python", "JavaScript", "Go"];

const IDS: Record<string, string> = { job_id: "JOB_ID", webhook_id: "WEBHOOK_ID", key_id: "KEY_ID" };
const BODIES: Record<string, unknown> = {
  "/api/webhooks": { url: "https://example.com/hooks/deeptrace", events: ["job.completed", "job.failed"] },
  "/api/keys": { name: "my app", tier: "free" },
  "/api/model/load": { architecture: "vit_b16" },
  "/api/model/reload": { architecture: "efficientnet_b0" },
  "/api/model/calibrate": { architecture: "all" },
};
const QUERIES: Record<string, string> = {
  "/api/predict/image": "model=efficientnet_b0", "/api/predict/group": "strategy=majority", "/api/predict/video": "sample_every_n_sec=2",
  "/api/predict/video/sync": "sample_frames=8", "/api/explain": "method=lime", "/api/keys/me/usage": "days=7",
};

const fileFor = ({ path }: Operation): { name: string; type: string } =>
  path.includes("video") ? { name: "clip.mp4", type: "video/mp4" } : path.includes("audio") ? { name: "voice.wav", type: "audio/wav" } : { name: "photo.jpg", type: "image/jpeg" };

const target = (o: Operation) => {
  const path = o.path_parameters.reduce((text: string, field: Field) => text.replace(`{${field.name}}`, IDS[field.name] ?? "ID"), o.path);
  return QUERIES[o.path] && o.method !== "GET" || o.path === "/api/keys/me/usage" ? `${path}?${QUERIES[o.path]}` : path;
};
const indent = (text: string, by: string) => text.split("\n").join(`\n${by}`);

function curl(o: Operation): string {
  const lines = [`curl ${o.method === "GET" ? "" : `-X ${o.method} `}"$DEEPTRACE_URL${target(o)}"`];
  if (o.access !== "public") lines.push('-H "X-API-Key: $DEEPTRACE_KEY"');
  if (o.body?.kind === "file") lines.push(`-F "file=@${fileFor(o).name};type=${fileFor(o).type}"`);
  if (o.body?.kind === "json") lines.push('-H "Content-Type: application/json"', `-d '${JSON.stringify(BODIES[o.path])}'`);
  return lines.join(" \\\n  ");
}

function python(o: Operation): string {
  const file = o.body?.kind === "file" ? fileFor(o) : null;
  const options = [
    o.access !== "public" && 'headers={"X-API-Key": os.environ["DEEPTRACE_KEY"]},',
    file && `files={"file": ("${file.name}", file, "${file.type}")},`,
    o.body?.kind === "json" && `json=${JSON.stringify(BODIES[o.path]).replaceAll(":", ": ").replaceAll(",", ", ").replaceAll("https: //", "https://")},`,
    "timeout=120,",
  ].filter(Boolean);
  const call = `answer = requests.${o.method.toLowerCase()}(\n    os.environ["DEEPTRACE_URL"] + "${target(o)}",\n    ${options.join("\n    ")}\n)`;
  return `import os\n\nimport requests\n\n${file ? `with open("${file.name}", "rb") as file:\n    ${indent(call, "    ")}` : call}\nanswer.raise_for_status()\nprint(answer.json())`;
}

function javascript(o: Operation): string {
  const file = o.body?.kind === "file" ? fileFor(o) : null;
  const headers = [o.access !== "public" && '"X-API-Key": process.env.DEEPTRACE_KEY', o.body?.kind === "json" && '"Content-Type": "application/json"'].filter(Boolean);
  const options = [
    o.method !== "GET" && `method: "${o.method}",`, headers.length && `headers: { ${headers.join(", ")} },`, file && "body: form,",
    o.body?.kind === "json" && `body: JSON.stringify(${JSON.stringify(BODIES[o.path]).replaceAll(/"(\w+)":/g, " $1: ").replaceAll("{ ", "{ ").replaceAll("}", " }").replaceAll(",", ", ").replaceAll(/ {2,}/g, " ")}),`,
  ].filter(Boolean);
  const before = file ? `import { readFile } from "node:fs/promises";\n\nconst form = new FormData();\nform.append("file", new Blob([await readFile("${file.name}")], { type: "${file.type}" }), "${file.name}");\n\n` : "";
  const call = options.length ? `fetch(process.env.DEEPTRACE_URL + "${target(o)}", {\n  ${options.join("\n  ")}\n})` : `fetch(process.env.DEEPTRACE_URL + "${target(o)}")`;
  return `${before}const answer = await ${call};\nif (!answer.ok) throw new Error(await answer.text());\nconsole.log(await answer.json());`;
}

function go(o: Operation): string {
  const file = o.body?.kind === "file" ? fileFor(o) : null;
  const json = o.body?.kind === "json";
  const packages = ["fmt", "io", "net/http", "os", ...(file ? ["bytes", "mime/multipart", "net/textproto"] : []), ...(json ? ["strings"] : [])].sort();
  const check = "if err != nil {\n\t\tpanic(err)\n\t}";
  const body = file ? "&body" : json ? "strings.NewReader(`" + JSON.stringify(BODIES[o.path]) + "`)" : "nil";
  const lines = [
    ...(file ? [
      `photo, err := os.ReadFile("${file.name}")`, check, "var body bytes.Buffer", "form := multipart.NewWriter(&body)",
      `part, err := form.CreatePart(textproto.MIMEHeader{\n\t\t"Content-Disposition": {\`form-data; name="file"; filename="${file.name}"\`},\n\t\t"Content-Type":        {"${file.type}"},\n\t})`, check,
      "part.Write(photo)", "form.Close()",
    ] : []),
    `request, err := http.NewRequest("${o.method}", os.Getenv("DEEPTRACE_URL")+"${target(o)}", ${body})`, check,
    ...(o.access !== "public" ? ['request.Header.Set("X-API-Key", os.Getenv("DEEPTRACE_KEY"))'] : []),
    ...(file ? ['request.Header.Set("Content-Type", form.FormDataContentType())'] : []), ...(json ? ['request.Header.Set("Content-Type", "application/json")'] : []),
    "answer, err := http.DefaultClient.Do(request)", check, "defer answer.Body.Close()", "text, err := io.ReadAll(answer.Body)", check, "fmt.Println(answer.Status, string(text))",
  ];
  return `package main\n\nimport (\n${packages.map((name) => `\t"${name}"`).join("\n")}\n)\n\nfunc main() {\n\t${lines.join("\n\t")}\n}`;
}

const WRITERS: Record<Language, (o: Operation) => string> = { cURL: curl, Python: python, JavaScript: javascript, Go: go };
export const example = (o: Operation, language: Language): string => WRITERS[language](o);
