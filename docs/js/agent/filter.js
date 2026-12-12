// Sensor filter: exponential moving average on the 6 continuous observation dimensions,
// the same as src/lander/envs/filters.py (leg-contact flags pass through unchanged):
//   y_0 = x_0,   y_t = alpha * x_t + (1 - alpha) * y_(t-1)
// It sits between the (possibly faulty) sensors and the agent.

// Chosen on the validation seeds by scripts/tune_filter.py (see results/filter_tuning.md);
// must equal DEFAULT_FILTER_ALPHA in src/lander/envs/filters.py (checked by the parity test).
export const DEFAULT_FILTER_ALPHA = 0.6;
const CONTINUOUS_DIMS = 6;

export class EMAFilter {
  constructor(alpha = DEFAULT_FILTER_ALPHA) {
    if (!(alpha > 0 && alpha <= 1)) throw new Error(`filter alpha must be in (0, 1], got ${alpha}`);
    this.alpha = alpha;
    this.state = null;
  }

  reset() {
    this.state = null;
  }

  apply(obs) {
    const out = obs.slice();
    if (this.state === null) {
      this.state = obs.slice(0, CONTINUOUS_DIMS);
    } else {
      for (let i = 0; i < CONTINUOUS_DIMS; i++) {
        this.state[i] = this.alpha * obs[i] + (1 - this.alpha) * this.state[i];
      }
    }
    for (let i = 0; i < CONTINUOUS_DIMS; i++) out[i] = this.state[i];
    return out;
  }
}
