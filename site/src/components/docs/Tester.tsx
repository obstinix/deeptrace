import { useEffect, useState } from "react";
import "./console.css";

interface Values { secret: string; timestamp: string; body: string; signature: string }
const hex = (bytes: ArrayBuffer) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, "0")).join("");

export async function sign(secret: string, timestamp: string, body: string): Promise<string> {
  const text = new TextEncoder();
  const key = await crypto.subtle.importKey("raw", text.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return `sha256=${hex(await crypto.subtle.sign("HMAC", key, text.encode(`${timestamp}.${body}`)))}`;
}

export default function Tester({ example }: { example: Values }) {
  const [values, setValues] = useState(example);
  const [result, setResult] = useState<{ good: boolean; text: string; expected?: string }>();
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const set = (change: Partial<Values>) => { setValues((all) => ({ ...all, ...change })); setResult(undefined); };

  const check = async (event: React.FormEvent) => {
    event.preventDefault();
    const { secret, timestamp, body, signature } = values;
    if (!/^\d+$/.test(timestamp.trim())) return setResult({ good: false, text: "The timestamp must be a whole number of seconds." });
    const expected = await sign(secret, timestamp.trim(), body);
    if (expected !== signature.trim()) return setResult({ good: false, text: "The signature does not fit. Check that the payload is the exact raw body, with every space, and that the secret belongs to this webhook.", expected });
    const age = Math.round(Date.now() / 1000 - Number(timestamp));
    setResult({ good: true, text: Math.abs(age) > 300 ? `The signature fits. The timestamp is ${when(age)}, so a receiver should refuse this delivery as too old.` : "The signature fits, and the timestamp is less than five minutes old." });
  };

  return (
    <form className="console tester" onSubmit={(event) => void check(event)}>
      <label><span className="name">Payload, the raw body</span><textarea className="field mono" rows={6} value={values.body} onChange={(e) => set({ body: e.target.value })} spellCheck={false} /></label>
      <div className="two">
        <label><span className="name">X-DeepTrace-Timestamp</span><input className="field mono" value={values.timestamp} onChange={(e) => set({ timestamp: e.target.value })} spellCheck={false} /></label>
        <label><span className="name">Secret</span><input className="field mono" value={values.secret} onChange={(e) => set({ secret: e.target.value })} spellCheck={false} autoComplete="off" /></label>
      </div>
      <label><span className="name">X-DeepTrace-Signature</span><input className="field mono" value={values.signature} onChange={(e) => set({ signature: e.target.value })} spellCheck={false} /></label>
      <div className="send"><button className="button primary" disabled={!ready}>Check the signature</button><p className="small soft">This happens in your browser. Nothing is sent.</p></div>
      <div aria-live="polite">
        {result && <div className={result.good ? "tester-good" : "console-problem"}><p>{result.text}</p>{result.expected && <p className="small">Expected: <code>{result.expected}</code></p>}</div>}
      </div>
    </form>
  );
}

function when(age: number): string {
  const size = Math.abs(age);
  const [amount, unit] = size < 7200 ? [Math.round(size / 60), "minute"] : size < 172800 ? [Math.round(size / 3600), "hour"] : [Math.round(size / 86400), "day"];
  return `${amount} ${unit}${amount === 1 ? "" : "s"} ${age > 0 ? "old" : "ahead"}`;
}
