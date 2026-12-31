import type { Page } from "@playwright/test";
import { readFileSync } from "node:fs";

export interface FaceScore {
  box: number[];
  logits: number[];
  pFake: number;
}

/** Send a file through the engine of the open page. */
export async function analyse(page: Page, path: string): Promise<{ faces: FaceScore[]; backend: string }> {
  await page.waitForFunction(() => "deeptrace" in window);
  const type = path.endsWith("png") ? "image/png" : "image/jpeg";
  return page.evaluate(
    async ({ base64, type }) => {
      const engine = await (window as never as { deeptrace: () => Promise<import("../src/lib/engine").Engine> }).deeptrace();
      const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
      const { backend } = await engine.load();
      const { faces } = await engine.analyse(new Blob([bytes], { type }));
      return {
        backend,
        faces: faces.map(({ face, logits, pFake }) => ({ box: [face.x1, face.y1, face.x2, face.y2], logits, pFake })),
      };
    },
    { base64: readFileSync(path).toString("base64"), type },
  );
}
