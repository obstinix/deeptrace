import { GUIDE, REFERENCE } from "../data/docs";
import { PAGES, to } from "../lib/site";
import type { Entry } from "../scripts/search";

const sources = import.meta.glob<string>("./docs/*.mdx", { query: "?raw", import: "default", eager: true });
const PAGE_TEXT: Record<string, string> = {
  "examine/": "photo video loupe lens noise frequency jpeg error compare pdf notes file facts exif",
  "break-it/": "damage compress blur crop darken threshold curve csv",
  "results/": "accuracy balanced auc test deepfakeface stylegan models training experiments dataset errors",
  "how-it-works/": "face crop align layers heatmap calibration steps",
};

const clean = (text: string) => text.replace(/^---[\s\S]*?---/, "").replace(/^(import|export) .*$/gm, "").replace(/<[^>]+>/g, " ").replace(/[`*|#{}[\]()]/g, " ").replace(/\s+/g, " ").trim();
const slug = (text: string) => text.toLowerCase().replace(/[^a-z0-9 -]/g, "").trim().replace(/ /g, "-");

export function GET(): Response {
  const home: Entry = { title: "Home", place: "Website", url: to(""), start: true, text: "contact sheet challenge guess circle 24 faces half do not exist real photographs invented people follow one face five ways to look lenses examine your own photo video" };
  const entries: Entry[] = [home, ...PAGES.filter(({ path }) => path !== "docs/").map(({ path, name }) => ({ title: name, place: "Website", url: to(path), text: PAGE_TEXT[path] ?? "", start: true }))];
  for (const group of GUIDE) {
    for (const page of group.pages) {
      const name = page.path.replace(/^docs\/|\/$/g, "") || "index";
      const source = sources[`./docs/${name}.mdx`] ?? "";
      const [opening, ...sections] = source.replace(/```[\s\S]*?```/g, (block) => ` ${block.replace(/^#/gm, "")} `).split(/^## /m);
      entries.push({ title: page.title, place: `Docs, ${group.name}`, url: to(page.path), text: clean(`${page.text} ${opening}`), start: ["Quick start", "Photos", "Webhooks"].includes(page.title) });
      for (const section of sections) {
        const [heading, ...rest] = section.split("\n");
        entries.push({ title: heading.trim(), place: page.title, url: `${to(page.path)}#${slug(heading)}`, text: clean(rest.join("\n")) });
      }
    }
  }
  for (const group of REFERENCE) {
    for (const o of group.operations) {
      const fields = [...o.query, ...o.path_parameters, ...(o.body?.fields ?? []), ...o.response].map((field) => field.name);
      entries.push({ title: o.title, method: o.method, place: o.path, url: `${to(group.path)}#${o.id}`, text: clean(`${o.description} ${fields.join(" ")} ${o.errors.map((e) => e.code).join(" ")}`) });
    }
  }
  return new Response(JSON.stringify(entries), { headers: { "Content-Type": "application/json" } });
}
