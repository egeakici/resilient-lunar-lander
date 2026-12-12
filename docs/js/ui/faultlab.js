// "Fault Lab": break the AI's engines and sensors live, mid-flight.

import { DEFAULT_FILTER_ALPHA } from "../agent/filter.js";
import { FaultController, MAX_DELAY, MAX_SIGMA, MAX_SPUTTER } from "../env/faults.js";
import { randomSeed } from "../env/rng.js";
import { Renderer } from "../render/renderer.js";
import { fillAgentSelect } from "../data.js";
import { Flight, outcomeText } from "./flight.js";
import { FixedStepLoop } from "./loop.js";
import { announce } from "./widgets.js";

const HOLD_STEPS = 75;

export function initFaultLab(root, { agents }) {
  const renderer = new Renderer(root.querySelector("canvas"));
  const agentSel = root.querySelector("[name=agent]");
  const info = root.querySelector("[data-info]");
  const statsBody = root.querySelector("[data-stats] tbody");
  const faultStatus = root.querySelector("[data-fault-status]");
  fillAgentSelect(agentSel, agents);

  const faults = new FaultController(2024);
  const flight = new Flight({ agent: agents[0], faults });
  // Session stats per agent, and separately per agent + sensor filter.
  const stats = {};
  const statsFor = (key) => (stats[key] ??= { attempts: 0, landed: 0, crashed: 0, timeout: 0 });
  agents.forEach((a) => statsFor(a.name));
  let filterOn = false;
  const statsKey = () => (filterOn ? `${flight.agent.name}+filter` : flight.agent.name);
  let hold = 0;
  let message = null;
  let seed = randomSeed();

  const currentAgent = () => agents.find((a) => a.name === agentSel.value) ?? agents[0];

  function start(newScenario) {
    if (newScenario) seed = randomSeed();
    flight.setAgent(currentAgent());
    flight.reset(seed);
    hold = 0;
    message = null;
    announce(info, `${currentAgent().label} · scenario ${seed}`);
  }

  function renderStats() {
    const row = (label, s) =>
      `<tr><th scope="row">${label}</th><td>${s.attempts}</td><td>${s.landed}</td><td>${s.crashed}</td><td>${s.timeout}</td></tr>`;
    statsBody.innerHTML = agents
      .map((a) => row(a.label, stats[a.name]) + (stats[`${a.name}+filter`] ? row(`${a.label} + filter`, stats[`${a.name}+filter`]) : ""))
      .join("");
  }

  function describeFaults() {
    const s = faults.settings;
    const parts = [];
    if (s.leftEngine) parts.push("left thruster dead");
    if (s.rightEngine) parts.push("right thruster dead");
    if (s.sputter) parts.push(`main engine misfires ${(s.sputter * MAX_SPUTTER * 100).toFixed(0)}% of the time`);
    if (s.noise) parts.push(`sensor noise σ = ${(s.noise * MAX_SIGMA).toFixed(2)}`);
    if (s.delay) parts.push(`sensors ${Math.round(s.delay * MAX_DELAY)} steps late`);
    const filterText = filterOn ? ` Sensor filter on (EMA, α = ${DEFAULT_FILTER_ALPHA}).` : "";
    faultStatus.textContent =
      (parts.length ? `Active faults: ${parts.join(", ")}.` : "No faults: all systems nominal.") + filterText;
  }

  root.querySelectorAll("[data-fault-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.faultToggle;
      const on = btn.getAttribute("aria-pressed") !== "true";
      btn.setAttribute("aria-pressed", String(on));
      faults.set({ [key]: on ? Number(btn.dataset.value ?? 1) : 0 });
      describeFaults();
    });
  });
  const filterBtn = root.querySelector("[data-filter-toggle]");
  filterBtn.addEventListener("click", () => {
    filterOn = filterBtn.getAttribute("aria-pressed") !== "true";
    filterBtn.setAttribute("aria-pressed", String(filterOn));
    flight.setFilter(filterOn ? DEFAULT_FILTER_ALPHA : null); // acts immediately, mid-flight
    describeFaults();
  });
  root.querySelectorAll("input[data-fault-slider]").forEach((input) => {
    const out = root.querySelector(`output[for=${input.id}]`);
    const update = () => {
      const v = Number(input.value);
      faults.set({ [input.dataset.faultSlider]: v });
      out.textContent =
        input.dataset.faultSlider === "noise" ? `σ ${(v * MAX_SIGMA).toFixed(2)}` : `${Math.round(v * MAX_DELAY)} steps`;
      describeFaults();
    };
    input.addEventListener("input", update);
    update();
  });
  root.querySelector("[data-action=clear]").addEventListener("click", () => {
    faults.set({ leftEngine: 0, rightEngine: 0, sputter: 0, noise: 0, delay: 0 });
    root.querySelectorAll("[data-fault-toggle]").forEach((b) => b.setAttribute("aria-pressed", "false"));
    root.querySelectorAll("input[data-fault-slider]").forEach((i) => {
      i.value = "0";
      i.dispatchEvent(new Event("input"));
    });
    describeFaults();
  });
  root.querySelector("[data-action=retry]").addEventListener("click", () => start(false));
  root.querySelector("[data-action=new]").addEventListener("click", () => start(true));
  agentSel.addEventListener("change", () => start(false));

  const loop = new FixedStepLoop({
    element: root,
    step() {
      if (hold > 0) {
        if (--hold === 0) start(true);
        return;
      }
      const ep = flight.step();
      if (ep) {
        const s = statsFor(statsKey());
        s.attempts++;
        if (ep.landed) s.landed++;
        else if (ep.crashed) s.crashed++;
        else s.timeout++;
        renderStats();
        message = outcomeText(ep);
        hold = HOLD_STEPS;
        announce(info, `${flight.agent.label} · scenario ${seed} — ${message}, score ${ep.return.toFixed(0)}`);
      }
    },
    render(dt) {
      const s = faults.settings;
      renderer.draw(flight.frame(), {
        dt,
        message,
        faults: { left: s.leftEngine > 0, right: s.rightEngine > 0, main: s.sputter > 0 },
      });
    },
  });

  renderStats();
  describeFaults();
  start(true);
  loop.start();
}
