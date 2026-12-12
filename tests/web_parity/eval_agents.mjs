// Evaluate agents for N episodes in the JavaScript environment (Node).
//
// Usage: node tests/web_parity/eval_agents.mjs [--episodes 100] [--docs docs] [--agents heuristic,baseline]
//                                             [--filter [alpha]]
//
// Agents: "heuristic" and every model listed in <docs>/models/index.json. Episode seeds
// 0..N-1 drive the JS SeededRandom (mulberry32), so the scenarios differ from the Python
// evaluation; compare the rates statistically. Memory models (observation + action history)
// work as on the website. --filter puts the EMA sensor filter (default alpha) in front of every
// agent. Prints a table and a JSON line.
import fs from "node:fs";
import path from "node:path";
import { ROOT, importDocs } from "./load_env.mjs";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const EPISODES = Number(opt("--episodes", 100));
const DOCS = path.resolve(ROOT, opt("--docs", "docs"));
const SEED_BASE = Number(opt("--seed-base", 0));

const { LunarLander } = await importDocs("env/lunarLander.js");
const { HeuristicAgent } = await importDocs("agent/heuristic.js");
const { QAgent, QNetwork } = await importDocs("agent/qnet.js");
const { EMAFilter, DEFAULT_FILTER_ALPHA } = await importDocs("agent/filter.js");

const filterAt = args.indexOf("--filter");
const FILTER_ALPHA =
  filterAt < 0 ? null : Number.isFinite(Number(args[filterAt + 1])) ? Number(args[filterAt + 1]) : DEFAULT_FILTER_ALPHA;

const agents = [new HeuristicAgent()];
const indexFile = path.join(DOCS, "models", "index.json");
if (fs.existsSync(indexFile)) {
  for (const m of JSON.parse(fs.readFileSync(indexFile, "utf-8"))) {
    const model = JSON.parse(fs.readFileSync(path.join(DOCS, m.file), "utf-8"));
    agents.push(new QAgent(new QNetwork(model), { name: m.name, label: m.label }));
  }
}
const only = opt("--agents", null);
const selected = only ? agents.filter((a) => only.split(",").includes(a.name)) : agents;

const results = [];
for (const agent of selected) {
  const env = new LunarLander();
  const filter = FILTER_ALPHA === null ? null : new EMAFilter(FILTER_ALPHA);
  const perceive = (o) => (filter ? filter.apply(o) : o);
  let ret = 0, success = 0, landed = 0, crashed = 0;
  const t0 = Date.now();
  for (let e = 0; e < EPISODES; e++) {
    agent.reset();
    filter?.reset();
    let { obs } = env.reset(SEED_BASE + e);
    for (;;) {
      const r = env.step(agent.act(perceive(obs)).action);
      obs = r.obs;
      if (r.terminated || r.truncated) {
        const ep = r.info.episode;
        ret += ep.return; success += ep.success; landed += ep.landed; crashed += ep.crashed;
        break;
      }
    }
  }
  results.push({
    agent: agent.name + (filter ? "+filter" : ""), episodes: EPISODES, mean_return: ret / EPISODES,
    success_rate: success / EPISODES, landed_rate: landed / EPISODES,
    crashed_rate: crashed / EPISODES, seconds: (Date.now() - t0) / 1000,
  });
}
console.table(results);
console.log(`JSON:${JSON.stringify(results)}`);
