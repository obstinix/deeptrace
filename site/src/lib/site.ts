export const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
export const to = (path: string): string => base + path;
export const REPOSITORY = "https://github.com/obstinix/deeptrace";

export const DEMO = `${REPOSITORY}/releases/download/v0.1.0/deeptrace-demo-4k.mp4`;

export const PAGES = [
  { path: "examine/", name: "Examine" },
  { path: "break-it/", name: "Break it" },
  { path: "results/", name: "Results" },
  { path: "how-it-works/", name: "How it works" },
  { path: "docs/", name: "Docs" },
];
