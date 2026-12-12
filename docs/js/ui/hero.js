// Hero background: an AI replay (or, before models exist, the heuristic) landing on loop.

import { HeuristicAgent } from "../agent/heuristic.js";
import { randomSeed } from "../env/rng.js";
import { Renderer } from "../render/renderer.js";
import { loadReplay } from "../data.js";
import { Flight } from "./flight.js";
import { FixedStepLoop } from "./loop.js";
import { ReplayPlayer } from "./replay.js";

export async function initHero(root, { replays }) {
  const renderer = new Renderer(root.querySelector("canvas"), { stars: 140, seed: 3 });
  const entry = replays.find((r) => r.agent === "baseline" && r.scenario === "clean") ?? replays[0];
  const data = entry ? await loadReplay(entry.file) : null;
  const player = data ? new ReplayPlayer(data) : null;
  const flight = player ? null : new Flight({ agent: new HeuristicAgent() });
  flight?.reset(randomSeed());
  let hold = 0;

  const frame = () => (player ? player.current().frame : flight.frame());
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
    renderer.draw(frame(), { dt: 0 });
    return;
  }
  const loop = new FixedStepLoop({
    element: root,
    step() {
      if (hold > 0) {
        if (--hold === 0) {
          if (player) player.load(player.index + 1);
          else flight.reset(randomSeed());
        }
        return;
      }
      const done = player ? player.step() : flight.step() !== null;
      if (done) hold = 60;
    },
    render(dt) {
      renderer.draw(frame(), { dt });
    },
  });
  loop.start();
}
