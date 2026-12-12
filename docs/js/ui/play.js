// "Play": the human flies the lander with the keyboard or touch buttons.

import { randomSeed } from "../env/rng.js";
import { Renderer } from "../render/renderer.js";
import { Flight, outcomeText } from "./flight.js";
import { PilotControls } from "./keyboard.js";
import { FixedStepLoop } from "./loop.js";
import { announce, updateHud } from "./widgets.js";

export function initPlay(root) {
  const stage = root.querySelector(".stage");
  const renderer = new Renderer(root.querySelector("canvas"));
  const status = root.querySelector("[data-status]");
  const seedLabel = root.querySelector("[data-seed]");
  let state = "ready";
  let message = "Click here, then press ↑ to fire";
  let sub = "← → steer · R restart · Space pause";

  const controls = new PilotControls(stage, {
    onRestart: () => restart(flight.seed),
    onPause: () => {
      if (state !== "flying") return;
      loop.paused = !loop.paused;
      announce(status, loop.paused ? "Paused" : "Flying");
    },
  });
  controls.bindTouchButtons(root);
  const flight = new Flight({ human: () => controls.action() });

  function restart(seed = randomSeed()) {
    flight.reset(seed);
    seedLabel.textContent = String(seed);
    state = "ready";
    loop.paused = false;
    message = "Press ↑ (or tap a button) to start";
    sub = "Land softly between the flags";
    announce(status, `New scenario ${seed}. Press up to start.`);
  }

  const loop = new FixedStepLoop({
    element: root,
    step() {
      if (state === "ready" && controls.held.size > 0) {
        state = "flying";
        message = null;
        announce(status, "Flying");
      }
      if (state !== "flying") return;
      const ep = flight.step();
      if (ep) {
        state = "done";
        message = outcomeText(ep);
        sub = `Score ${ep.return.toFixed(0)} · engine frames ${ep.mainEngineFrames} main / ${ep.sideEngineFrames} side · press R`;
        announce(status, `${message}. Final score ${ep.return.toFixed(0)}.`);
      }
    },
    render(dt) {
      renderer.draw(flight.frame(), { dt, message: loop.paused ? "Paused" : message, subMessage: loop.paused ? "Space to resume" : sub });
      updateHud(root, flight.hud());
    },
  });

  stage.addEventListener("click", () => stage.focus());
  root.querySelector("[data-action=restart]").addEventListener("click", () => {
    restart(flight.seed);
    stage.focus();
  });
  root.querySelector("[data-action=new]").addEventListener("click", () => {
    restart();
    stage.focus();
  });
  restart(randomSeed());
  message = "Click here, then press ↑ to fire";
  sub = "← → steer · R restart · Space pause";
  loop.start();
}
