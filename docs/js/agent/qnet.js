// Q-network inference in the browser from the JSON exported by src/lander/export/weights.py.
//
// Architectures: "mlp" (Linear+ReLU ... Linear) and "dueling"
// (trunk -> value stream V(s) and advantage stream A(s,a); Q = V + A - mean(A)).
//
// Input formats (built by QAgent, identical to the Python wrappers):
//   obs_stack = 1                     the current observation (8 values)
//   obs_stack = k                     the last k observations, oldest first (8k values)
//   obs_stack = k, action_history     the last k observations, then one-hot encodings of the
//                                     last k actions the agent commanded, oldest first:
//                                     [o(t-k+1) .. o(t), a(t-k) .. a(t-1)] (12k values);
//                                     before the first step the actions are all zeros.

function prepareLayers(layers) {
  return layers.map(({ W, b }) => ({
    rows: W.length,
    cols: W[0].length,
    w: Float64Array.from(W.flat()),
    b: Float64Array.from(b),
  }));
}

function runStack(layers, input, reluLast) {
  let x = input;
  layers.forEach((layer, li) => {
    const out = new Float64Array(layer.rows);
    const { w, b, cols } = layer;
    for (let i = 0; i < layer.rows; i++) {
      let sum = b[i];
      const off = i * cols;
      for (let j = 0; j < cols; j++) sum += w[off + j] * x[j];
      out[i] = li < layers.length - 1 || reluLast ? Math.max(sum, 0) : sum;
    }
    x = out;
  });
  return x;
}

export class QNetwork {
  constructor(model) {
    this.arch = model.arch;
    this.obsDim = model.obs_dim;
    this.obsStack = model.obs_stack ?? 1;
    this.actionHistory = Boolean(model.action_history);
    this.nActions = model.n_actions;
    this.layers = prepareLayers(model.layers ?? []);
    if (this.arch === "dueling") {
      this.value = prepareLayers(model.value);
      this.advantage = prepareLayers(model.advantage);
    }
  }

  /** Q-values (Float64Array of length n_actions) for one (stacked) observation. */
  forward(obs) {
    const x = Float64Array.from(obs);
    if (this.arch !== "dueling") return runStack(this.layers, x, false);
    const features = this.layers.length ? runStack(this.layers, x, true) : x;
    const v = runStack(this.value, features, false)[0];
    const a = runStack(this.advantage, features, false);
    const mean = a.reduce((s, t) => s + t, 0) / a.length;
    return a.map((t) => v + t - mean);
  }
}

/** Greedy agent around a QNetwork; keeps the observation (and action) history it needs. */
export class QAgent {
  constructor(network, { name = "dqn", label = "DQN" } = {}) {
    this.net = network;
    this.name = name;
    this.label = label;
    this.obsStack = network.obsStack;
    this.actionHistory = network.actionHistory;
    this.reset();
  }

  reset() {
    this.history = [];
    this.actions = [];
    for (let i = 0; i < this.obsStack; i++) this.actions.push(new Array(this.net.nActions).fill(0));
    this.lastInput = null;
  }

  /** The network input for observation `obs` (updates the observation history). */
  buildInput(obs) {
    if (this.obsStack <= 1 && !this.actionHistory) return obs;
    if (this.history.length === 0) {
      for (let i = 0; i < this.obsStack; i++) this.history.push(obs.slice());
    } else {
      this.history.push(obs.slice());
      if (this.history.length > this.obsStack) this.history.shift();
    }
    const input = this.history.flat();
    return this.actionHistory ? input.concat(this.actions.flat()) : input;
  }

  act(obs) {
    const input = this.buildInput(obs);
    this.lastInput = input;
    const q = this.net.forward(input);
    let action = 0;
    for (let i = 1; i < q.length; i++) if (q[i] > q[action]) action = i;
    if (this.actionHistory) {
      const onehot = new Array(this.net.nActions).fill(0);
      onehot[action] = 1;
      this.actions.push(onehot);
      this.actions.shift();
    }
    return { action, q: Array.from(q) };
  }
}

/** Fetch and build a QAgent from an exported JSON file. */
export async function loadQAgent(url, meta = {}) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url}: ${response.status}`);
  return new QAgent(new QNetwork(await response.json()), meta);
}
