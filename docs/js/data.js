// Loading of exported models, replays and results. Every loader degrades gracefully: the
// site works (with the heuristic agent and placeholders) before any model is trained.

import { HeuristicAgent } from "./agent/heuristic.js";
import { loadQAgent } from "./agent/qnet.js";

export async function fetchJSON(url, fallback = null) {
  try {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) return fallback;
    return await response.json();
  } catch {
    return fallback;
  }
}

/**
 * Load every exported Q-network plus the heuristic reference agent.
 * @returns {Promise<{agents: object[], trained: object[], parity: object}>}
 */
export async function loadAgents() {
  const index = (await fetchJSON("models/index.json", [])) ?? [];
  const parity = (await fetchJSON("models/js_parity.json", {})) ?? {};
  const trained = [];
  for (const entry of index) {
    try {
      const agent = await loadQAgent(entry.file, { name: entry.name, label: entry.label });
      agent.meta = entry;
      agent.liveOk = parity[entry.name]?.live_ok ?? true;
      trained.push(agent);
    } catch (err) {
      console.warn(`could not load model ${entry.name}`, err);
    }
  }
  const heuristic = new HeuristicAgent();
  heuristic.liveOk = true;
  return { agents: [...trained, heuristic], trained, parity };
}

/** Replay index: [{agent, scenario, label, file, episodes, landed}]. */
export async function loadReplayIndex() {
  return (await fetchJSON("replays/index.json", [])) ?? [];
}

const replayCache = new Map();
export async function loadReplay(file) {
  if (!replayCache.has(file)) replayCache.set(file, fetchJSON(file, null));
  return replayCache.get(file);
}

/** Fill a <select> with agents. */
export function fillAgentSelect(select, agents) {
  select.innerHTML = "";
  for (const a of agents) {
    const opt = document.createElement("option");
    opt.value = a.name;
    opt.textContent = a.label;
    select.appendChild(opt);
  }
}
