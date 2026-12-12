// Port of gymnasium.envs.box2d.lunar_lander.heuristic (discrete actions): a hand-written
// PD-style controller used as a reference agent and as a fallback before models exist.

export class HeuristicAgent {
  constructor() {
    this.name = "heuristic";
    this.label = "Heuristic (hand-coded)";
    this.obsStack = 1;
  }

  reset() {}

  act(s) {
    let angleTarg = s[0] * 0.5 + s[2] * 1.0;
    if (angleTarg > 0.4) angleTarg = 0.4;
    if (angleTarg < -0.4) angleTarg = -0.4;
    const hoverTarg = 0.55 * Math.abs(s[0]);
    let angleTodo = (angleTarg - s[4]) * 0.5 - s[5] * 1.0;
    let hoverTodo = (hoverTarg - s[1]) * 0.5 - s[3] * 0.5;
    if (s[6] || s[7]) {
      angleTodo = 0;
      hoverTodo = -s[3] * 0.5;
    }
    let a = 0;
    if (hoverTodo > Math.abs(angleTodo) && hoverTodo > 0.05) a = 2;
    else if (angleTodo < -0.05) a = 3;
    else if (angleTodo > 0.05) a = 1;
    return { action: a, q: null };
  }
}
