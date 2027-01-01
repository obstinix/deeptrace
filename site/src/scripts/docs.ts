export function spy(nav: HTMLElement | null): void {
  if (!nav) return;
  const marker = nav.querySelector<HTMLElement>(":scope > i")!;
  const links = Array.from(nav.querySelectorAll<HTMLAnchorElement>("a[href*='#']")).filter((link) => link.pathname === location.pathname);
  const targets = links.map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1))));
  let current: HTMLElement | null = nav.querySelector("[aria-current='page']");

  const place = () => {
    const shown = current?.offsetParent;
    marker.style.opacity = shown ? "1" : "0";
    if (!shown || !current) return;
    const [outer, box] = [nav.getBoundingClientRect(), current.getBoundingClientRect()];
    marker.style.transform = `translateY(${box.top - outer.top + nav.scrollTop}px) scaleY(${box.height})`;
  };
  const follow = () => {
    if (links.length) {
      const line = innerHeight * 0.3;
      let found = -1;
      targets.forEach((target, i) => { if (target && target.getBoundingClientRect().top <= line) found = i; });
      if (scrollY + innerHeight >= document.documentElement.scrollHeight - 4) {
        const visible = targets.findLastIndex((target) => target && target.getBoundingClientRect().top < innerHeight);
        found = Math.max(found, visible);
      }
      const next = links[Math.max(0, found)];
      if (next !== current) {
        links.forEach((link) => link.toggleAttribute("aria-current", false));
        next.setAttribute("aria-current", "true");
        current = next;
        const panel = nav.closest<HTMLElement>(".side") ?? nav;
        const [inside, box] = [panel.getBoundingClientRect(), next.getBoundingClientRect()];
        if (box.top < inside.top + 40 || box.bottom > inside.bottom - 40) panel.scrollTop += box.top - inside.top - inside.height / 2;
      }
    }
    place();
  };
  let waiting = false;
  const soon = () => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; follow(); });
  };
  addEventListener("scroll", soon, { passive: true });
  addEventListener("resize", soon);
  nav.addEventListener("toggle", () => { soon(); setTimeout(soon, 270); }, true);
  void document.fonts.ready.then(follow);
  follow();
}

export function drawer(opener: HTMLElement, side: HTMLElement, veil: HTMLElement): void {
  const narrow = matchMedia("(max-width: 58rem)");
  const main = Array.from(document.querySelectorAll<HTMLElement>("header.bar, .docs > .text, .docs > .open, footer, .docs > .contents"));
  let from = 0;

  const show = (state: boolean) => {
    if (state && !narrow.matches) return;
    const was = side.classList.contains("shown");
    side.classList.toggle("shown", state);
    side.toggleAttribute("aria-modal", state);
    if (state) side.setAttribute("role", "dialog");
    else side.removeAttribute("role");
    side.setAttribute("aria-label", "All pages");
    veil.hidden = !state;
    main.forEach((part) => { part.inert = state; });
    document.body.style.overflow = state ? "hidden" : "";
    opener.setAttribute("aria-expanded", String(state));
    if (state) requestAnimationFrame(() => (side.querySelector<HTMLElement>("[aria-current]") ?? side.querySelector<HTMLElement>("a"))?.focus());
    else if (was) opener.focus();
  };
  opener.addEventListener("click", () => show(true));
  veil.addEventListener("click", () => show(false));
  side.addEventListener("click", (event) => { if ((event.target as Element).closest("a") && side.classList.contains("shown")) show(false); });
  side.addEventListener("keydown", (event) => {
    if (!side.classList.contains("shown")) return;
    if (event.key === "Escape") return show(false);
    if (event.key !== "Tab") return;
    const stops = Array.from(side.querySelectorAll<HTMLElement>("a, summary")).filter((stop) => stop.checkVisibility());
    const edge = event.shiftKey ? stops[0] : stops.at(-1);
    if (document.activeElement === edge) {
      event.preventDefault();
      (event.shiftKey ? stops.at(-1) : stops[0])?.focus();
    }
  });
  side.addEventListener("touchstart", (event) => { from = event.touches[0].clientX; }, { passive: true });
  side.addEventListener("touchend", (event) => { if (from - event.changedTouches[0].clientX > 60) show(false); }, { passive: true });
  narrow.addEventListener("change", () => show(false));
}

export function copyButtons(): void {
  for (const block of document.querySelectorAll<HTMLPreElement>(".prose pre, .code pre")) {
    const frame = document.createElement("div");
    frame.className = "copyable";
    block.replaceWith(frame);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.textContent = "Copy";
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(block.innerText.replace(/\n$/, ""));
        button.textContent = "Copied";
      } catch {
        button.textContent = "Select and copy by hand";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 1800);
    });
    frame.append(block, button);
  }
}
