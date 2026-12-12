// Physics parity test: the JavaScript LunarLander port vs the Python (Box2D) original.
//
// Usage: node tests/web_parity/parity.mjs [scenarios.json] [--steps 100] [--tol 0.02]
//
// For each scenario exported by export_scenarios.py, the JS env is driven by the recorded
// NumPy random values and the same actions; the observations of the first N steps must
// match within the tolerance.
//
// Comparison window: the first N steps, up to and including the first step on which a leg
// touches the ground. Free flight matches to ~1e-7. When the legs reach their joint limits
// (~step 17) the joint solver leaves an offset of ~1e-3, because pybox2d computes in float32
// and planck.js in float64 (the solvers are otherwise line-for-line identical). Ground
// contacts amplify such tiny differences, so trajectories may diverge after touchdown;
// whole-episode behaviour is compared statistically by eval_agents.mjs instead.
import fs from "node:fs";
import path from "node:path";
import { ROOT, importDocs } from "./load_env.mjs";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : fallback;
};
const file = args.find((a) => a.endsWith(".json")) ?? path.join(ROOT, "runs", "web_parity", "scenarios.json");
const STEPS = flag("--steps", 100);
const TOL = flag("--tol", 0.02);

const { LunarLander } = await importDocs("env/lunarLander.js");
const { ReplayRandom } = await importDocs("env/rng.js");
const { scenarios } = JSON.parse(fs.readFileSync(file, "utf-8"));

let failed = false;
const report = [];
for (const sc of scenarios) {
  const env = new LunarLander();
  const { obs: first } = env.reset(new ReplayRandom(sc.uniform_values));
  const contactStep = sc.observations.findIndex((o) => o[6] > 0 || o[7] > 0); // index into obs
  const n = Math.min(STEPS, sc.actions.length, contactStep > 0 ? contactStep : Infinity);
  let maxErr = maxAbs(first, sc.observations[0]);
  let maxRewardErr = 0;
  let firstBad = null;
  let terminationMismatch = false;
  for (let t = 0; t < n; t++) {
    const { obs, reward, terminated } = env.step(sc.actions[t]);
    const err = maxAbs(obs, sc.observations[t + 1]);
    maxErr = Math.max(maxErr, err);
    // The terminal reward (+-100) replaces the shaping reward; compare only non-terminal steps.
    if (!terminated && !sc.terminated[t]) maxRewardErr = Math.max(maxRewardErr, Math.abs(reward - sc.rewards[t]));
    if (err > TOL && firstBad === null) firstBad = t;
    if (terminated !== sc.terminated[t]) terminationMismatch = true;
    if (terminated) break;
  }
  const ok = maxErr <= TOL && !terminationMismatch;
  failed ||= !ok;
  report.push({
    seed: sc.seed, policy: sc.policy, steps: n, contact_step: contactStep > 0 ? contactStep : null, max_obs_error: maxErr,
    max_reward_error: maxRewardErr, first_step_over_tol: firstBad,
    termination_match: !terminationMismatch, ok,
  });
}

console.table(report.map((r) => ({ ...r, max_obs_error: r.max_obs_error.toExponential(2),
  max_reward_error: r.max_reward_error.toExponential(2) })));
console.log(failed ? `PARITY FAILED (tolerance ${TOL})` : `PARITY OK (first ${STEPS} steps, tolerance ${TOL})`);
console.log(`JSON:${JSON.stringify(report)}`);
process.exit(failed ? 1 : 0);

function maxAbs(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}
