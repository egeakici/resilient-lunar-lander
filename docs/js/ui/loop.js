// Fixed-timestep loop: physics at exactly 50 Hz regardless of the display refresh rate,
// rendering on every animation frame. The loop pauses while its section is off-screen or
// the tab is hidden.

export const PHYSICS_DT = 1 / 50;
const MAX_STEPS_PER_FRAME = 8;

export class FixedStepLoop {
  /**
   * @param {object} opts
   * @param {Element} opts.element Element whose visibility controls the loop.
   * @param {() => void} opts.step Called once per physics step (50 Hz x speed).
   * @param {(dt: number) => void} opts.render Called once per animation frame.
   */
  constructor({ element, step, render }) {
    this.stepFn = step;
    this.renderFn = render;
    this.speed = 1;
    this.paused = false;
    this.visible = true;
    this.running = false;
    this.accumulator = 0;
    this.last = null;
    this.frame = this.frame.bind(this);
    if (element && typeof IntersectionObserver !== "undefined") {
      new IntersectionObserver(
        (entries) => {
          this.visible = entries.some((e) => e.isIntersecting);
          this._sync();
        },
        { threshold: 0.05 },
      ).observe(element);
    }
    document.addEventListener("visibilitychange", () => this._sync());
  }

  start() {
    this.wanted = true;
    this._sync();
  }

  stop() {
    this.wanted = false;
    this._sync();
  }

  _sync() {
    const shouldRun = this.wanted && this.visible && !document.hidden;
    if (shouldRun && !this.running) {
      this.running = true;
      this.last = null;
      requestAnimationFrame(this.frame);
    } else if (!shouldRun) {
      this.running = false;
    }
  }

  frame(now) {
    if (!this.running) return;
    const dt = this.last === null ? 0 : Math.min((now - this.last) / 1000, 0.25);
    this.last = now;
    if (!this.paused) {
      this.accumulator += dt * this.speed;
      let steps = 0;
      while (this.accumulator >= PHYSICS_DT && steps < MAX_STEPS_PER_FRAME * this.speed) {
        this.stepFn();
        this.accumulator -= PHYSICS_DT;
        steps++;
      }
      if (steps >= MAX_STEPS_PER_FRAME * this.speed) this.accumulator = 0; // avoid spiral of death
    }
    this.renderFn(this.paused ? 0 : dt);
    requestAnimationFrame(this.frame);
  }
}
