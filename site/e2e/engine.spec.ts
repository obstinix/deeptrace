import { expect, test } from "@playwright/test";
import { join } from "node:path";
import { analyse } from "./helpers";

const fixtures = join(import.meta.dirname, "..", "..", "tests", "fixtures");

test("finds and scores every face, and says when there is none", async ({ page }) => {
  const problems: string[] = [];
  page.on("pageerror", (error) => problems.push(String(error)));
  await page.goto("./");
  const group = await analyse(page, join(fixtures, "group_6face.jpg"));
  expect(group.faces).toHaveLength(6);
  for (const { pFake } of group.faces) expect(pFake).toBeGreaterThanOrEqual(0);
  expect((await analyse(page, join(fixtures, "group_noface.jpg"))).faces).toHaveLength(0);
  expect(problems).toEqual([]);
});

test("sends nothing over the network after the model has loaded", async ({ page }) => {
  await page.goto("./");
  await analyse(page, join(fixtures, "group_2face.jpg"));
  const requests: string[] = [];
  page.on("request", (request) => requests.push(`${request.method()} ${request.url()}`));
  await analyse(page, join(fixtures, "group_6face.jpg"));
  expect(requests).toEqual([]);
});
