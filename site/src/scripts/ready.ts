export function ready(part: HTMLElement): void {
  part.removeAttribute("data-waiting");
  part.dispatchEvent(new Event("ready"));
}
