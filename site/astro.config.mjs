import mdx from "@astrojs/mdx";
import react from "@astrojs/react";
import sitemap from "@astrojs/sitemap";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://obstinix.github.io",
  base: "/deeptrace",
  integrations: [react(), mdx(), sitemap()],
  vite: {
    worker: { format: "es" },
    // preprocess.json and the reports live outside site/
    server: { fs: { allow: [".."] } },
  },
});
