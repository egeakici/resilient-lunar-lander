// Fault injection for the website: the same logic as src/lander/envs/faults.py, but with
// settings that can be changed live, mid-flight (the Fault Lab), so faults act immediately
// (no onset sampling).
//
//   leftEngine / rightEngine  probability that the side engine fails to fire (1 = dead)
//   sputter                   main engine misfires with p = sputter * MAX_SPUTTER
//   noise                     Gaussian noise, sigma = noise * MAX_SIGMA, on obs[0..5]
//   delay                     observation from k = round(delay * MAX_DELAY) steps ago

import { SeededRandom } from "./rng.js";

export const MAX_SPUTTER = 0.8;
export const MAX_SIGMA = 0.5;
export const MAX_DELAY = 10;
const CONTINUOUS_DIMS = 6;

export class FaultController {
  constructor(seed = 12345) {
    this.rng = new SeededRandom(seed);
    this.settings = { leftEngine: 0, rightEngine: 0, sputter: 0, noise: 0, delay: 0 };
    this.buffer = [];
  }

  /** Update one or more settings, e.g. set({ leftEngine: 1 }). */
  set(partial) {
    Object.assign(this.settings, partial);
  }

  get anyActive() {
    return Object.values(this.settings).some((v) => v > 0);
  }

  /** Call with the first observation of an episode. */
  reset(obs) {
    this.buffer = [];
    return this.observe(obs);
  }

  /** The action actually executed after engine faults. */
  applyAction(action) {
    const s = this.settings;
    if (action === 1 && s.leftEngine > 0 && this.rng.random() < s.leftEngine) return 0;
    if (action === 3 && s.rightEngine > 0 && this.rng.random() < s.rightEngine) return 0;
    if (action === 2 && s.sputter > 0 && this.rng.random() < s.sputter * MAX_SPUTTER) return 0;
    return action;
  }

  /** The observation the agent receives after sensor faults (call once per env step). */
  observe(obs) {
    // The delay buffer always runs, so a delay switched on mid-flight serves stale data at once.
    if (this.buffer.length === 0) {
      for (let i = 0; i <= MAX_DELAY; i++) this.buffer.push(obs.slice());
    } else {
      this.buffer.push(obs.slice());
      if (this.buffer.length > MAX_DELAY + 1) this.buffer.shift();
    }
    const k = Math.round(this.settings.delay * MAX_DELAY);
    let out = this.buffer[this.buffer.length - 1 - k].slice();
    const sigma = this.settings.noise * MAX_SIGMA;
    if (sigma > 0) {
      out = out.map((v, i) => (i < CONTINUOUS_DIMS ? v + sigma * this.rng.normal() : v));
    }
    return out;
  }
}
