import { useEffect, useId, useState } from "react";
import type { Field, Operation } from "../../lib/api";
import "./console.css";

type Shown = Pick<Operation, "id" | "method" | "path" | "access" | "body" | "query" | "path_parameters">;
interface Answer { status: number; text: string; ms: number; headers: [string, string][] }

const memory = { url: "http://localhost:8000", key: "" };
const listeners = new Set<() => void>();
const SHOWN_HEADERS = /^(content-type|retry-after|x-)/;

function advice(url: string): string[] {
  const local = /^https?:\/\/(localhost|127\.|\[::1\])/.test(url);
  const tips = [`The server does not allow this page yet. Start it with CORS_ORIGINS=${location.origin}`, "The server is not running, or the address or port is wrong."];
  if (location.protocol === "https:" && url.startsWith("http:") && !local) tips.unshift("This page uses https, so your browser refuses addresses that start with http, except on this computer.");
  if (local) tips.push("Your browser may ask for permission before a website can reach this computer. Allow it, or open these docs from your own computer.");
  return tips;
}

export default function Console({ operation: o }: { operation: Shown }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [ready, setReady] = useState(false);
  const [, refresh] = useState(0);
  const [values, setValues] = useState<Record<string, string>>({});
  const [file, setFile] = useState<File>();
  const [json, setJson] = useState(() => JSON.stringify(Object.fromEntries((o.body?.kind === "json" ? o.body.fields : []).map((f) => [f.name, starting(f)])), null, 2));
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<Answer>();
  const [problem, setProblem] = useState<{ text: string; tips: string[] }>();

  useEffect(() => {
    setReady(true);
    const update = () => refresh((n) => n + 1);
    listeners.add(update);
    return () => { listeners.delete(update); };
  }, []);
  const remember = (change: Partial<typeof memory>) => {
    Object.assign(memory, change);
    listeners.forEach((update) => update());
  };

  const send = async (event: React.FormEvent) => {
    event.preventDefault();
    setAnswer(undefined);
    setProblem(undefined);
    let address: URL;
    try {
      const path = o.path_parameters.reduce((text, f) => text.replace(`{${f.name}}`, encodeURIComponent(values[f.name] ?? "")), o.path);
      address = new URL(memory.url.replace(/\/+$/, "") + path);
      if (!/^https?:$/.test(address.protocol)) throw new Error();
    } catch {
      return setProblem({ text: "This is not a valid server address.", tips: ["It should look like http://localhost:8000"] });
    }
    for (const field of o.query) if (values[field.name]) address.searchParams.set(field.name, values[field.name]);
    const headers: Record<string, string> = {};
    if (o.access !== "public") headers["X-API-Key"] = memory.key;
    let body: BodyInit | undefined;
    if (o.body?.kind === "file") {
      const form = new FormData();
      if (file) form.append("file", file);
      body = form;
    } else if (o.body) {
      headers["Content-Type"] = "application/json";
      body = json;
    }
    setBusy(true);
    const started = performance.now();
    try {
      const response = await fetch(address, { method: o.method, headers, body, credentials: "omit", referrerPolicy: "no-referrer" });
      const raw = await response.text();
      let text = raw;
      try { text = JSON.stringify(JSON.parse(raw, (_, value) => (typeof value === "string" && value.startsWith("data:") && value.length > 80 ? `${value.slice(0, 48)}... (${value.length} characters)` : value)), null, 2); } catch { text = raw.slice(0, 20000); }
      setAnswer({ status: response.status, text, ms: performance.now() - started, headers: Array.from(response.headers).filter(([name]) => SHOWN_HEADERS.test(name)) });
    } catch {
      setProblem({ text: "Your browser could not get an answer. It does not say why, but these are the usual reasons:", tips: advice(memory.url) });
    } finally {
      setBusy(false);
    }
  };

  if (!open) return <p className="console-open"><button className="button" type="button" disabled={!ready} onClick={() => setOpen(true)}>Send a request to your server</button></p>;

  const set = (name: string, value: string) => setValues((all) => ({ ...all, [name]: value }));
  return (
    <form className="console" onSubmit={(event) => void send(event)} aria-label={`Send ${o.method} ${o.path}`}>
      <h3>Send a request to your server</h3>
      <div className="two">
        <label><span className="name">Server address</span><input className="field" type="url" required value={memory.url} onChange={(e) => remember({ url: e.target.value })} spellCheck={false} /></label>
        {o.access !== "public" && <label><span className="name">Key, kept until you leave this page</span><input className="field" type="password" required autoComplete="off" value={memory.key} onChange={(e) => remember({ key: e.target.value })} placeholder="dt_..." /></label>}
      </div>
      {[...o.path_parameters, ...o.query].map((f) => (
        <label key={f.name}>
          <span className="name"><code>{f.name}</code>{f.required && " (required)"}</span>
          {f.choices
            ? <select className="field" value={values[f.name] ?? ""} onChange={(e) => set(f.name, e.target.value)}><option value="">{f.default ?? "Choose"}{f.default && " (default)"}</option>{f.choices.filter((c) => c !== f.default).map((c) => <option key={c}>{c}</option>)}</select>
            : <input className="field" required={f.required} value={values[f.name] ?? ""} placeholder={f.default} onChange={(e) => set(f.name, e.target.value)} spellCheck={false} />}
        </label>
      ))}
      {o.body?.kind === "file" && <label><span className="name">File</span><input className="field" type="file" required onChange={(e) => setFile(e.target.files?.[0])} /></label>}
      {o.body?.kind === "json" && <label><span className="name">JSON body</span><textarea className="field mono" rows={Math.min(10, json.split("\n").length + 1)} value={json} onChange={(e) => setJson(e.target.value)} spellCheck={false} /></label>}
      <div className="send">
        <button className="button primary" disabled={busy}>{busy ? "Waiting for the answer" : "Send"}</button>
        {o.method !== "GET" && <p className="small soft" id={id}>This is a real request and changes things on your server.</p>}
      </div>
      <div aria-live="polite">
        {problem && <div className="console-problem"><p>{problem.text}</p>{problem.tips.length > 0 && <ul>{problem.tips.map((tip) => <li key={tip}>{tip}</li>)}</ul>}</div>}
        {answer && (
          <div className="console-answer">
            <p><strong className={answer.status >= 400 ? "refused" : ""}>{answer.status}</strong> in {answer.ms.toFixed(0)} ms</p>
            {answer.headers.length > 0 && <details><summary className="small">{answer.headers.length} headers</summary><dl className="small">{answer.headers.map(([name, value]) => <div key={name}><dt><code>{name}</code></dt><dd><code>{value}</code></dd></div>)}</dl></details>}
            <pre tabIndex={0}><code>{answer.text}</code></pre>
          </div>
        )}
      </div>
    </form>
  );
}

function starting(field: Field): unknown {
  if (field.default !== undefined) return field.default === "empty" ? "" : field.default.startsWith("[") ? JSON.parse(field.default) : field.default;
  return field.name === "url" ? "https://example.com/hooks/deeptrace" : field.name === "name" ? "my app" : null;
}
