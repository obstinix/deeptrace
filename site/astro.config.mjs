import mdx from "@astrojs/mdx";
import react from "@astrojs/react";
import sitemap from "@astrojs/sitemap";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://obstinix.github.io",
  base: "/deeptrace",
  integrations: [react(), mdx(), sitemap()],
  markdown: { shikiConfig: { themes: { light: "github-light-high-contrast", dark: "github-dark-high-contrast" }, defaultColor: false } },
  vite: {
    worker: { format: "es" },
    server: { fs: { allow: [".."] } },
  },
});
