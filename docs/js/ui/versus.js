// "Human vs AI": the same seeded scenario, side by side, at the same time.

import { randomSeed } from "../env/rng.js";
import { Renderer } from "../render/renderer.js";
import { fillAgentSelect } from "../data.js";
import { Flight, outcomeText } from "./flight.js";
import { PilotControls } from "./keyboard.js";
import { FixedStepLoop } from "./loop.js";
import { announce, storage, updateHud } from "./widgets.js";

const SCORE_KEY = "resilient-lunar-lander:versus";

export function initVersus(root, { agents }) {
  const stage = root.querySelector(".stage");
  const humanR = new Renderer(root.querySelector("[data-canvas=human]"));
  const aiR = new Renderer(root.querySelector("[data-canvas=ai]"));
  const agentSel = root.querySelector("[name=opponent]");
  const status = root.querySelector("[data-status]");
  const resultBox = root.querySelector("[data-result]");
  const board = root.querySelector("[data-scoreboard]");
  fillAgentSelect(agentSel, agents);

  let state = "ready";
  const controls = new PilotControls(stage, { onRestart: () => newDuel(human.seed) });
  controls.bindTouchButtons(root);
  const human = new Flight({ human: () => controls.action() });
  const ai = new Flight({ agent: agents[0] });

  let score = storage.get(SCORE_KEY, { wins: 0, losses: 0, draws: 0 });
  const renderBoard = () => {
    board.textContent = `You ${score.wins} · AI ${score.losses} · draws ${score.draws}`;
  };

  function newDuel(seed = randomSeed()) {
    ai.setAgent(agents.find((a) => a.name === agentSel.value) ?? agents[0]);
    human.reset(seed);
    ai.reset(seed);
    root.querySelector("[data-seed]").textContent = String(seed);
    state = "ready";
    resultBox.hidden = true;
    announce(status, `Scenario ${seed}: press up to start both landers.`);
  }

  function finish() {
    state = "done";
    const h = human.result;
    const a = ai.result;
    const diff = h.return - a.return;
    let verdict;
    if (Math.abs(diff) < 1) {
      verdict = "Draw!";
      score.draws++;
    } else if (diff > 0) {
      verdict = "You win!";
      score.wins++;
    } else {
      verdict = "The AI wins!";
      score.losses++;
    }
    storage.set(SCORE_KEY, score);
    renderBoard();
    resultBox.hidden = false;
    resultBox.querySelector("[data-verdict]").textContent = verdict;
    const row = (ep) =>
      `<td>${ep.return.toFixed(0)}</td><td>${outcomeText(ep)}</td><td>${ep.mainEngineFrames} / ${ep.sideEngineFrames}</td>`;
    resultBox.querySelector("tbody").innerHTML =
      `<tr><th scope="row">You</th>${row(h)}</tr><tr><th scope="row">AI (${ai.agent.label})</th>${row(a)}</tr>`;
    announce(status, `${verdict} Your score ${h.return.toFixed(0)}, AI score ${a.return.toFixed(0)}.`);
  }

  const loop = new FixedStepLoop({
    element: root,
    step() {
      if (state === "ready" && controls.held.size > 0) {
        state = "flying";
        announce(status, "Go!");
      }
      if (state !== "flying") return;
      if (!human.done) human.step();
      if (!ai.done) ai.step();
      if (human.done && ai.done) finish();
    },
    render(dt) {
      const msg = (f) => (state === "ready" ? "Ready" : f.done ? outcomeText(f.result) : null);
      humanR.draw(human.frame(), { dt, message: msg(human), subMessage: state === "ready" ? "Press ↑ to start" : null });
      aiR.draw(ai.frame(), { dt, message: msg(ai) });
      updateHud(root.querySelector("[data-hud-panel=human]"), human.hud());
      updateHud(root.querySelector("[data-hud-panel=ai]"), ai.hud());
    },
  });

  stage.addEventListener("click", () => stage.focus());
  root.querySelector("[data-action=duel]").addEventListener("click", () => {
    newDuel();
    stage.focus();
  });
  root.querySelector("[data-action=rematch]").addEventListener("click", () => {
    newDuel(human.seed);
    stage.focus();
  });
  root.querySelector("[data-action=reset-score]").addEventListener("click", () => {
    score = { wins: 0, losses: 0, draws: 0 };
    storage.set(SCORE_KEY, score);
    renderBoard();
  });
  agentSel.addEventListener("change", () => newDuel(human.seed));
  renderBoard();
  newDuel();
  loop.start();
}
