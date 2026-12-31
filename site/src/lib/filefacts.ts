// Facts about the file itself. Reads just enough of JPEG, PNG and WebP to find EXIF fields and to see
// whether Content Credentials (C2PA) data is there. It does not check that such data is genuine.
export interface FileFacts {
  sha256: string;
  kind: string;
  bytes: number;
  exif: [string, string][];
  credentials: boolean;
}

const TAGS: Record<number, string> = { 0x010f: "Camera maker", 0x0110: "Camera", 0x0131: "Software", 0x0132: "Saved", 0x9003: "Taken", 0xa434: "Lens" };

function readExif(view: DataView, start: number): [string, string][] {
  const little = view.getUint16(start) === 0x4949;
  const u16 = (at: number) => view.getUint16(at, little);
  const u32 = (at: number) => view.getUint32(at, little);
  const out: [string, string][] = [];
  const walk = (at: number, depth: number) => {
    const count = u16(at);
    for (let i = 0; i < Math.min(count, 200); i++) {
      const entry = at + 2 + i * 12;
      const tag = u16(entry);
      if (tag === 0x8769 && depth === 0) walk(start + u32(entry + 8), 1);
      if (!(tag in TAGS) || u16(entry + 2) !== 2) continue;
      const length = Math.min(u32(entry + 4), 120);
      const from = length > 4 ? start + u32(entry + 8) : entry + 8;
      let text = "";
      for (let k = 0; k < length; k++) {
        const code = view.getUint8(from + k);
        if (code === 0) break;
        if (code >= 32 && code < 127) text += String.fromCharCode(code);
      }
      if (text.trim()) out.push([TAGS[tag], text.trim()]);
    }
  };
  walk(start + u32(start + 4), 0);
  return out;
}

function find(bytes: Uint8Array, text: string, end = bytes.length): number {
  const wanted = Array.from(text, (c) => c.charCodeAt(0));
  for (let i = 0; i <= end - wanted.length; i++) {
    let k = 0;
    while (k < wanted.length && bytes[i + k] === wanted[k]) k++;
    if (k === wanted.length) return i;
  }
  return -1;
}

export async function fileFacts(file: Blob): Promise<FileFacts> {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buffer));
  const kind = bytes[0] === 0xff && bytes[1] === 0xd8 ? "JPEG" : bytes[0] === 0x89 && bytes[1] === 0x50 ? "PNG"
    : find(bytes, "WEBP", 16) === 8 ? "WebP" : "Other";
  let exif: [string, string][] = [];
  try {
    const header = find(bytes, kind === "PNG" ? "eXIf" : "Exif\0\0", Math.min(bytes.length, 400_000));
    if (header >= 0) exif = readExif(new DataView(buffer), header + (kind === "PNG" ? 4 : 6));
  } catch {
    exif = []; // damaged fields are treated as missing
  }
  return {
    sha256: Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join(""),
    kind, bytes: bytes.length, exif,
    credentials: find(bytes, "jumb") >= 0 && find(bytes, "c2pa") >= 0,
  };
}
