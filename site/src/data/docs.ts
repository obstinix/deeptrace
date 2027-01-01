import { GROUPS, OPERATIONS } from "../lib/api";

export interface Page { path: string; title: string; text: string }

export const GUIDE: { name: string; pages: Page[] }[] = [
  { name: "Start", pages: [
    { path: "docs/", title: "Introduction", text: "What DeepTrace can do, and where it runs." },
    { path: "docs/quick-start/", title: "Quick start", text: "From nothing to a first result in five commands." },
    { path: "docs/browser/", title: "Use it in the browser", text: "The website without a server, and calling your server from a web page." },
  ] },
  { name: "Basics", pages: [
    { path: "docs/authentication/", title: "Authentication", text: "Create a key and send it." },
    { path: "docs/limits/", title: "Limits and tiers", text: "How many requests, how large a file, how many jobs." },
    { path: "docs/errors/", title: "Errors", text: "One shape for every refusal, and every code." },
  ] },
  { name: "Guides", pages: [
    { path: "docs/photos/", title: "Photos", text: "Send a photo and read the answer." },
    { path: "docs/group-photos/", title: "Group photos", text: "Many faces, one verdict." },
    { path: "docs/video-jobs/", title: "Video jobs", text: "Send a video, follow the job, get the result." },
    { path: "docs/explanations/", title: "Explanations", text: "Heatmaps, LIME and SHAP." },
    { path: "docs/webhooks/", title: "Webhooks", text: "Let the server call you, and check the signature." },
    { path: "docs/models/", title: "Models and calibration", text: "Which model to use, and what its score means." },
  ] },
  { name: "Your server", pages: [
    { path: "docs/self-hosting/", title: "Self-hosting", text: "Docker, a worker, HTTPS and backups." },
    { path: "docs/environment/", title: "Environment variables", text: "Every setting the server reads." },
    { path: "docs/troubleshooting/", title: "Troubleshooting", text: "What to check when something does not work." },
  ] },
];

export const REFERENCE = GROUPS.map((group) => ({ ...group, path: `docs/api/${group.slug}/`, operations: OPERATIONS.filter((o) => o.group === group.name) }));
export const ALL_PAGES = [...GUIDE.flatMap((group) => group.pages), { path: "docs/api/", title: "API reference", text: "Every endpoint, generated from the server's code." }, ...REFERENCE.map(({ path, name, text }) => ({ path, title: name, text }))];
