// Entry point: load models and replays, then start every section.

import { loadAgents, loadReplayIndex } from "./data.js";
import { initFaultLab } from "./ui/faultlab.js";
import { initHero } from "./ui/hero.js";
import { initPlay } from "./ui/play.js";
import { initResults } from "./ui/results.js";
import { initVersus } from "./ui/versus.js";
import { initWatch } from "./ui/watch.js";

function initNav() {
  const links = [...document.querySelectorAll(".nav-links a[href^='#']")];
  const toggle = document.querySelector(".nav-toggle");
  toggle?.addEventListener("click", () => {
    const open = document.body.classList.toggle("nav-open");
    toggle.setAttribute("aria-expanded", String(open));
  });
  links.forEach((a) => a.addEventListener("click", () => document.body.classList.remove("nav-open")));
  const observer = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${e.target.id}`));
      }
    },
    { rootMargin: "-45% 0px -50% 0px" },
  );
  links.forEach((a) => {
    const section = document.querySelector(a.getAttribute("href"));
    if (section) observer.observe(section);
  });
}

async function main() {
  initNav();
  if (!globalThis.planck) {
    document.querySelector("[data-global-error]").hidden = false;
    return;
  }
  const [{ agents, trained }, replays] = await Promise.all([loadAgents(), loadReplayIndex()]);
  if (trained.length === 0) {
    document.querySelectorAll("[data-no-models]").forEach((el) => (el.hidden = false));
  }
  const sections = [
    () => initHero(document.getElementById("hero"), { replays }),
    () => initPlay(document.getElementById("play")),
    () => initWatch(document.getElementById("watch"), { agents, replays }),
    () => initVersus(document.getElementById("versus"), { agents }),
    () => initFaultLab(document.getElementById("faultlab"), { agents }),
    () => initResults(document.getElementById("results")),
  ];
  for (const init of sections) {
    try {
      await init();
    } catch (err) {
      console.error(err);
    }
  }
}

main();
