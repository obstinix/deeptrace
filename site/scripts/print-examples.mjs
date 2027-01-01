import { OPERATIONS } from "../src/lib/api.ts";
import { LANGUAGES, example } from "../src/lib/examples.ts";

const examples = OPERATIONS.map((o) => ({ name: `${o.method} ${o.path}`, code: Object.fromEntries(LANGUAGES.map((language) => [language, example(o, language)])) }));
console.log(JSON.stringify(examples));
