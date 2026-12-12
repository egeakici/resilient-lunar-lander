// A Flight bundles an environment, a pilot (human or agent), optional live faults and an
// optional sensor filter. Observation path: true state -> faults -> filter -> pilot.

import { EMAFilter } from "../agent/filter.js";
import { LunarLander } from "../env/lunarLander.js";

export class Flight {
  /**
   * @param {object} opts
   * @param {() => number} [opts.human] Returns the human's action (for human pilots).
   * @param {object} [opts.agent] Agent with reset() and act(obs) -> {action, q}.
   * @param {object} [opts.faults] FaultController (optional).
   * @param {number|null} [opts.filterAlpha] EMA sensor filter alpha, or null for none.
   */
  constructor({ human = null, agent = null, faults = null, filterAlpha = null } = {}) {
    this.env = new LunarLander();
    this.human = human;
    this.agent = agent;
    this.faults = faults;
    this.filter = filterAlpha === null ? null : new EMAFilter(filterAlpha);
    this.reset(1);
  }

  setAgent(agent) {
    this.agent = agent;
  }

  /** Switch the sensor filter on (alpha) or off (null); takes effect at the next reset. */
  setFilter(alpha) {
    this.filter = alpha === null ? null : new EMAFilter(alpha);
  }

  /** What the pilot perceives: faulty sensors, then (optionally) the filter. */
  perceive(obs, first) {
    let out = this.faults ? (first ? this.faults.reset(obs) : this.faults.observe(obs)) : obs;
    if (this.filter) {
      if (first) this.filter.reset();
      out = this.filter.apply(out);
    }
    return out;
  }

  reset(seed) {
    this.seed = seed;
    const { obs } = this.env.reset(seed);
    this.trueObs = obs;
    this.agent?.reset();
    this.obs = this.perceive(obs, true);
    this.done = false;
    this.result = null;
    this.q = null;
    this.lastAction = 0;
    this.lastExecuted = 0;
    return this.obs;
  }

  /** One physics step. Returns the episode record when the episode ends. */
  step() {
    if (this.done) return null;
    let action;
    if (this.human) {
      action = this.human();
      this.q = null;
    } else {
      const decision = this.agent.act(this.obs);
      action = decision.action;
      this.q = decision.q;
    }
    const executed = this.faults ? this.faults.applyAction(action) : action;
    const r = this.env.step(executed);
    this.lastAction = action;
    this.lastExecuted = executed;
    this.trueObs = r.obs;
    this.obs = this.perceive(r.obs, false);
    if (r.terminated || r.truncated) {
      this.done = true;
      this.result = r.info.episode;
      return this.result;
    }
    return null;
  }

  frame() {
    return this.env.getFrame();
  }

  /** Values for the heads-up display (from the true state, not the faulty sensors). */
  hud() {
    const o = this.trueObs;
    return {
      score: this.env.totalReward,
      vx: o[2],
      vy: o[3],
      angle: (o[4] * 180) / Math.PI,
      legs: [o[6] > 0, o[7] > 0],
      main: this.env.mainEngineFrames,
      side: this.env.sideEngineFrames,
      steps: this.env.elapsedSteps,
    };
  }
}

/** Short text describing how an episode ended. */
export function outcomeText(ep) {
  if (!ep) return "";
  if (ep.landed) return ep.success ? "Landed!" : "Landed (off target)";
  if (ep.crashed) return "Crashed";
  return "Out of time";
}
