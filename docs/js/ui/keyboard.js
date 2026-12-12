// Keyboard and touch controls for a human pilot.
//
// Up / W: main engine (action 2). Left / A: left thruster, pushes the lander to the left
// (action 1, verified in tests/test_envs.py). Right / D: right thruster (action 3).
// The environment takes one discrete action per step, so when several engine keys are held
// the controller alternates between them on successive steps.

const KEYMAP = {
  ArrowUp: "main", KeyW: "main",
  ArrowLeft: "left", KeyA: "left",
  ArrowRight: "right", KeyD: "right",
};
const ACTION = { main: 2, left: 1, right: 3 };

export class PilotControls {
  /**
   * @param {HTMLElement} target Focusable element that receives keyboard input.
   * @param {object} callbacks { onRestart, onPause }
   */
  constructor(target, { onRestart, onPause } = {}) {
    this.held = new Set();
    this.counter = 0;
    target.addEventListener("keydown", (e) => {
      if (KEYMAP[e.code]) {
        this.held.add(KEYMAP[e.code]);
        e.preventDefault();
      } else if (e.code === "KeyR") {
        onRestart?.();
        e.preventDefault();
      } else if (e.code === "Space") {
        onPause?.();
        e.preventDefault();
      }
    });
    target.addEventListener("keyup", (e) => {
      if (KEYMAP[e.code]) this.held.delete(KEYMAP[e.code]);
    });
    target.addEventListener("blur", () => this.held.clear());
  }

  /** Attach on-screen buttons with data-engine="main|left|right". */
  bindTouchButtons(container) {
    container.querySelectorAll("[data-engine]").forEach((btn) => {
      const engine = btn.dataset.engine;
      const down = (e) => {
        e.preventDefault();
        this.held.add(engine);
        btn.classList.add("pressed");
      };
      const up = () => {
        this.held.delete(engine);
        btn.classList.remove("pressed");
      };
      btn.addEventListener("pointerdown", down);
      btn.addEventListener("pointerup", up);
      btn.addEventListener("pointerleave", up);
      btn.addEventListener("pointercancel", up);
    });
  }

  /** The action for this physics step. */
  action() {
    if (this.held.size === 0) return 0;
    const engines = [...this.held];
    this.counter = (this.counter + 1) % 1024;
    return ACTION[engines[this.counter % engines.length]];
  }
}
