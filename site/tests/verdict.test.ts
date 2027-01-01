import { expect, test } from "vitest";
import { faces, invented, key, leftOut, people } from "../src/lib/sheet";
import { challenge, counted, headline, machine, open, yours } from "../src/lib/verdict";

const tally = (found: number, accused: number) => yours({ invented: 12, people: 12, found, accused });

test("every guess gets a correct sentence", () => {
  expect(tally(0, 0)).toBe("You circled nobody.");
  expect(tally(12, 12)).toBe("You circled everyone: all 12 fakes, and all 12 real people too.");
  expect(tally(12, 0)).toBe("You found all 12 and circled no real people. A perfect score.");
  expect(tally(7, 2)).toBe("You found 7 of 12 and circled 2 real people.");
  expect(tally(1, 1)).toBe("You found 1 of 12 and circled 1 real person.");
  expect(tally(0, 3)).toBe("You found none of the 12 and circled 3 real people.");
  expect(tally(12, 1)).toBe("You found all 12 and circled 1 real person.");
  expect(tally(5, 0)).toBe("You found 5 of 12 and circled no real people.");
});

test("DeepTrace's own result is told as it was", () => {
  const told = (caught: number, learned: number, out = 0) => machine({ invented: 12, caught, learned, leftOut: out });
  expect(told(4, 4)).toBe("DeepTrace found 4 of 12 and circled no real people. All 4 came from StyleGAN, the one kind of fake it learned.");
  expect(told(1, 1)).toContain("It came from StyleGAN");
  expect(told(2, 2)).toContain("Both came from StyleGAN");
  expect(told(5, 4)).toContain("4 of them came from StyleGAN");
  expect(told(0, 0)).toBe("DeepTrace found none of the 12 and circled nobody.");
  expect(told(4, 4, 1)).toContain("wrongly flagged 1 real person, not shown here.");
});

test("the count and the headline fit the numbers", () => {
  expect([counted(0), counted(1), counted(5)]).toEqual(["Nothing circled yet", "1 circled", "5 circled"]);
  expect(headline(12, 12)).toBe("Half of these people do not exist.");
  expect(headline(12, 11)).toBe("Twelve of these 23 people do not exist.");
  expect(challenge(12, 12)[0]).toBe("Twelve are photographs. Twelve were made by a computer.");
});

test("the sheet is complete, well mixed and keeps its secret", () => {
  expect(faces.length + leftOut).toBe(24);
  expect(invented + people).toBe(faces.length);
  expect(open(key)).toEqual(faces.map(({ kind, caught }) => ({ kind: ["real", "stylegan", "diffusion"].indexOf(kind), caught })));
  for (const columns of [8, 6, 4]) {
    for (let row = 0; row < faces.length / columns; row++) {
      const real = faces.slice(row * columns, (row + 1) * columns).filter(({ kind }) => kind === "real").length;
      expect(Math.abs(real - columns / 2), `row ${row} of ${columns}`).toBeLessThanOrEqual(1);
    }
  }
});
