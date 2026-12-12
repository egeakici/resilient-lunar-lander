// Small shared UI helpers: HUD, Q-value bar chart, messages.

import { ACTION_NAMES } from "../env/lunarLander.js";

/** Render HUD values into an element containing [data-hud=key] children. */
export function updateHud(root, hud) {
  const set = (key, text) => {
    const el = root.querySelector(`[data-hud="${key}"]`);
    if (el) el.textContent = text;
  };
  set("score", hud.score.toFixed(0));
  set("vx", hud.vx.toFixed(2));
  set("vy", hud.vy.toFixed(2));
  set("angle", `${hud.angle.toFixed(0)}°`);
  set("legs", `${hud.legs[0] ? "●" : "○"} ${hud.legs[1] ? "●" : "○"}`);
  set("fuel", `${hud.main} / ${hud.side}`);
  set("steps", String(hud.steps));
}

/** Live bar chart of the four Q-values with the chosen action highlighted. */
export class QChart {
  constructor(root) {
    this.root = root;
    root.innerHTML = "";
    this.bars = ACTION_NAMES.map((name) => {
      const row = document.createElement("div");
      row.className = "qrow";
      row.innerHTML = `<span class="qname">${name}</span><span class="qtrack"><span class="qbar"></span></span><span class="qval">–</span>`;
      root.appendChild(row);
      return { row, bar: row.querySelector(".qbar"), val: row.querySelector(".qval") };
    });
  }

  /** @param {number[]|null} q Q-values, @param {number} action chosen action. */
  update(q, action) {
    if (!q) {
      this.bars.forEach((b) => {
        b.bar.style.width = "0%";
        b.val.textContent = "–";
        b.row.classList.remove("chosen");
      });
      return;
    }
    const min = Math.min(...q);
    const max = Math.max(...q);
    const span = Math.max(max - min, 1e-6);
    this.bars.forEach((b, i) => {
      b.bar.style.width = `${8 + (92 * (q[i] - min)) / span}%`;
      b.val.textContent = q[i].toFixed(1);
      b.row.classList.toggle("chosen", i === action);
    });
  }
}

/** Set the text of an aria-live status element. */
export function announce(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}

/** localStorage wrapper that never throws (storage may be disabled). */
export const storage = {
  get(key, fallback) {
    try {
      const raw = window.localStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* storage unavailable: keep the page working */
    }
  },
};
