export interface Entry {
  title: string;
  place: string;
  url: string;
  text: string;
  method?: string;
  start?: boolean;
}

const plain = (text: string) => text.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
const words = (text: string) => plain(text).split(/[^a-z0-9]+/).filter(Boolean);

export function rank(entries: Entry[], query: string): Entry[] {
  const wanted = words(query);
  if (!wanted.length) return [];
  return entries
    .map((entry) => {
      const same = (a: string, b: string) => a === b || a === `${b}s` || b === `${a}s`;
      const [title, place, text] = [words(entry.title), words(entry.place), words(entry.text)];
      let score = plain(entry.title).includes(plain(query.trim())) ? 6 : 0;
      if (title.length === wanted.length) score += 4;
      for (const word of wanted) {
        const best = Math.max(
          ...title.map((t) => (same(t, word) ? 12 : t.startsWith(word) ? 8 : 0)),
          ...place.map((t) => (t.startsWith(word) ? 3 : 0)),
          ...text.map((t) => (t === word ? 3 : t.startsWith(word) ? 2 : 0)), 0);
        if (!best) return { entry, score: 0 };
        score += best;
      }
      return { entry, score };
    })
    .filter(({ score }) => score > 0)
    .sort((a, b) => b.score - a.score)
    .map(({ entry }) => entry);
}
