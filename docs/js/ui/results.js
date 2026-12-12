// "Results": figures and key findings exported by scripts/export_web.py.

import { fetchJSON } from "../data.js";

export async function initResults(root) {
  const data = await fetchJSON("assets/results.json", null);
  const grid = root.querySelector("[data-figures]");
  const findings = root.querySelector("[data-findings]");
  const notes = root.querySelector("[data-notes]");
  const placeholder = root.querySelector("[data-placeholder]");
  if (!data || (!data.figures.length && !data.findings.length)) {
    placeholder.hidden = false;
    return;
  }
  placeholder.hidden = true;
  root.querySelectorAll("[data-results-only]").forEach((el) => (el.hidden = false));
  if (notes) {
    notes.innerHTML = "";
    for (const text of data.notes ?? []) {
      const p = document.createElement("p");
      p.className = "card note";
      p.textContent = text;
      notes.appendChild(p);
    }
  }
  findings.innerHTML = "";
  for (const text of data.findings) {
    const li = document.createElement("li");
    li.textContent = text;
    findings.appendChild(li);
  }
  grid.innerHTML = "";
  for (const fig of data.figures) {
    const figure = document.createElement("figure");
    figure.className = "card figure";
    const img = document.createElement("img");
    img.src = fig.file;
    img.alt = `${fig.title}: ${fig.caption}`;
    img.loading = "lazy";
    const link = document.createElement("a");
    link.href = fig.file;
    link.appendChild(img);
    const caption = document.createElement("figcaption");
    caption.innerHTML = `<strong></strong> <span></span>`;
    caption.querySelector("strong").textContent = fig.title;
    caption.querySelector("span").textContent = fig.caption;
    figure.append(link, caption);
    grid.appendChild(figure);
  }
}
