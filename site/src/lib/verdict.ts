export interface Secret { kind: 0 | 1 | 2; caught: boolean }
export interface Tally { invented: number; people: number; found: number; accused: number }
export interface Machine { invented: number; caught: number; learned: number; leftOut: number }

export const LABELS = ["Real", "StyleGAN", "Stable Diffusion"];

export const open = (key: string): Secret[] => Array.from(key, (digit, i) => {
  const value = (((Number(digit) - i * 5) % 8) + 8) % 8;
  return { kind: (value >> 1) as Secret["kind"], caught: value % 2 === 1 };
});

export const counted = (circled: number): string => (circled ? `${circled} circled` : "Nothing circled yet");

const persons = (n: number) => `${n} real ${n === 1 ? "person" : "people"}`;

export function yours({ invented, people, found, accused }: Tally): string {
  if (!found && !accused) return "You circled nobody.";
  if (found === invented && accused === people) return `You circled everyone: all ${invented} fakes, and all ${people} real people too.`;
  if (found === invented && !accused) return `You found all ${invented} and circled no real people. A perfect score.`;
  const fakes = found === invented ? `all ${invented}` : found ? `${found} of ${invented}` : `none of the ${invented}`;
  return `You found ${fakes} and circled ${accused ? persons(accused) : "no real people"}.`;
}

export function machine({ invented, caught, learned, leftOut }: Machine): string {
  const first = `DeepTrace found ${caught === 0 ? `none of the ${invented}` : caught === invented ? `all ${invented}` : `${caught} of ${invented}`}`
    + (leftOut ? ` and wrongly flagged ${persons(leftOut)}, not shown here.` : caught ? " and circled no real people." : " and circled nobody.");
  if (!caught || !learned) return first;
  const from = "StyleGAN, the one kind of fake it learned.";
  const which = learned === caught ? (caught === 1 ? "It came" : caught === 2 ? "Both came" : `All ${caught} came`) : `${learned} of them came`;
  return `${first} ${which} from ${from}`;
}

const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"];
const word = (n: number) => WORDS[n] ?? String(n);
const capital = (text: string) => text[0].toUpperCase() + text.slice(1);
const many = (n: number, one: string, more: string) => `${capital(word(n))} ${n === 1 ? one : more}`;

export const headline = (invented: number, people: number): string =>
  invented === people ? "Half of these people do not exist." : `${capital(word(invented))} of these ${invented + people} people ${invented === 1 ? "does" : "do"} not exist.`;
export const challenge = (invented: number, people: number): string[] => [
  `${many(people, "is a photograph", "are photographs")}. ${many(invented, "was", "were")} made by a computer.`,
  "Circle the ones you think are fake.",
];
