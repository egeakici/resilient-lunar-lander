// Replay a Python memory-agent trace (export_memory_trace.py) through the JS EMAFilter and
// QAgent: the network inputs, Q-values and actions must match the Python wrappers.
//
// Usage: node tests/web_parity/memory_parity.mjs trace.json
import fs from "node:fs";
import { importDocs } from "./load_env.mjs";

const trace = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const { QAgent, QNetwork } = await importDocs("agent/qnet.js");
const { EMAFilter, DEFAULT_FILTER_ALPHA } = await importDocs("agent/filter.js");

const agent = new QAgent(new QNetwork(trace.model));
const filter = new EMAFilter(trace.alpha);
agent.reset();
filter.reset();

let maxInput = 0, maxQ = 0, mismatches = 0, inputLength = true;
for (const step of trace.steps) {
  const { action, q } = agent.act(filter.apply(step.raw));
  const input = agent.lastInput;
  inputLength &&= input.length === step.input.length;
  input.forEach((v, i) => { maxInput = Math.max(maxInput, Math.abs(v - step.input[i])); });
  q.forEach((v, i) => { maxQ = Math.max(maxQ, Math.abs(v - step.q[i])); });
  if (action !== step.action) mismatches += 1;
}
const report = {
  steps: trace.steps.length,
  inputLength,
  maxInputDiff: maxInput,
  maxQDiff: maxQ,
  actionMismatches: mismatches,
  jsDefaultAlpha: DEFAULT_FILTER_ALPHA,
  pyDefaultAlpha: trace.default_alpha,
};
console.log(`JSON:${JSON.stringify(report)}`);
