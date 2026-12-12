// "Watch the AI": a trained agent flies live in the JS environment or replays episodes
// recorded in Python; a bar chart shows its Q-values and the chosen action.

import { ACTION_NAMES } from "../env/lunarLander.js";
import { randomSeed } from "../env/rng.js";
import { Renderer } from "../render/renderer.js";
import { fillAgentSelect, loadReplay } from "../data.js";
import { Flight, outcomeText } from "./flight.js";
import { FixedStepLoop } from "./loop.js";
import { ReplayPlayer } from "./replay.js";
import { announce, QChart } from "./widgets.js";

const HOLD_STEPS = 75; // pause 1.5 s between episodes

export function initWatch(root, { agents, replays }) {
  const renderer = new Renderer(root.querySelector("canvas"));
  const chart = new QChart(root.querySelector("[data-qchart]"));
  const agentSel = root.querySelector("[name=agent]");
  const modeSel = root.querySelector("[name=mode]");
  const scenarioSel = root.querySelector("[name=scenario]");
  const speedSel = root.querySelector("[name=speed]");
  const info = root.querySelector("[data-info]");
  const note = root.querySelector("[data-note]");
  const actionLabel = root.querySelector("[data-action-label]");
  fillAgentSelect(agentSel, agents);

  let flight = new Flight({ agent: agents[0] });
  let player = null;
  let hold = 0;
  let message = null;

  const agentByName = (n) => agents.find((a) => a.name === n);
  const replaysFor = (name) => replays.filter((r) => r.agent === name);

  function refreshOptions() {
    const agent = agentByName(agentSel.value);
    const recorded = replaysFor(agent.name);
    const liveOption = modeSel.querySelector("[value=live]");
    liveOption.textContent = agent.liveOk ? "Live (JavaScript physics)" : "Live (experimental)";
    modeSel.querySelector("[value=replay]").disabled = recorded.length === 0;
    if (recorded.length === 0) modeSel.value = "live";
    scenarioSel.innerHTML = "";
    for (const r of recorded) {
      const opt = document.createElement("option");
      opt.value = r.file;
      opt.textContent = `${r.label} (${r.landed}/${r.episodes} landed)`;
      scenarioSel.appendChild(opt);
    }
    scenarioSel.closest("label").hidden = modeSel.value !== "replay";
    note.textContent =
      agent.name === "heuristic"
        ? "The heuristic is a hand-written controller: it has no Q-values. Train and export a model to see the network think."
        : modeSel.value === "replay"
          ? "Replay: episodes recorded in Python with the original Box2D physics."
          : agent.liveOk
            ? "Live: the exported network runs in your browser on the JavaScript port of the environment."
            : "Live mode is experimental for this agent: it performs clearly worse on the JavaScript physics than in Python (see the README). Replays show its real behaviour.";
  }

  async function restart() {
    const agent = agentByName(agentSel.value);
    hold = 0;
    message = null;
    if (modeSel.value === "replay" && scenarioSel.value) {
      const data = await loadReplay(scenarioSel.value);
      player = data ? new ReplayPlayer(data) : null;
      if (player) announce(info, `Replay ${player.index + 1}/${player.episodeCount}: seed ${player.episode.seed}`);
    } else {
      player = null;
      flight = new Flight({ agent });
      const seed = randomSeed();
      flight.reset(seed);
      announce(info, `Live episode, scenario ${seed}`);
    }
  }

  function endEpisode(ep) {
    message = outcomeText(ep);
    hold = HOLD_STEPS;
    announce(info, `${info.textContent.split(" — ")[0]} — ${message}, score ${ep.return.toFixed(0)}`);
  }

  const loop = new FixedStepLoop({
    element: root,
    step() {
      if (hold > 0) {
        if (--hold === 0) {
          if (player) {
            player.load(player.index + 1);
            message = null;
            announce(info, `Replay ${player.index + 1}/${player.episodeCount}: seed ${player.episode.seed}`);
          } else {
            restart();
          }
        }
        return;
      }
      if (player) {
        if (player.step()) endEpisode(player.episode.outcome);
      } else {
        const ep = flight.step();
        if (ep) endEpisode(ep);
      }
    },
    render(dt) {
      if (player) {
        const cur = player.current();
        renderer.draw(cur.frame, { dt, message });
        chart.update(cur.q, cur.action);
        actionLabel.textContent = ACTION_NAMES[cur.action];
      } else {
        renderer.draw(flight.frame(), { dt, message });
        chart.update(flight.q, flight.lastAction);
        actionLabel.textContent = ACTION_NAMES[flight.lastAction];
      }
    },
  });

  // Default: replay mode when live mode is unreliable for the first agent.
  const first = agents[0];
  if (!first.liveOk && replaysFor(first.name).length) modeSel.value = "replay";
  for (const el of [agentSel, modeSel, scenarioSel]) {
    el.addEventListener("change", () => {
      if (el !== scenarioSel) refreshOptions();
      restart();
    });
  }
  speedSel.addEventListener("change", () => (loop.speed = Number(speedSel.value)));
  root.querySelector("[data-action=next]").addEventListener("click", () => {
    if (player) {
      player.load(player.index + 1);
      hold = 0;
      message = null;
      announce(info, `Replay ${player.index + 1}/${player.episodeCount}: seed ${player.episode.seed}`);
    } else restart();
  });
  refreshOptions();
  restart();
  loop.start();
}
