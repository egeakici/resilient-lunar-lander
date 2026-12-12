// Playback of episodes recorded in Python (src/lander/export/replays.py).

const FLAG_MAIN = 1, FLAG_LEFT = 2, FLAG_RIGHT = 4, FLAG_LEG0 = 8, FLAG_LEG1 = 16, FLAG_FAULT = 32;

/** Convert the exported terrain (snake_case) to the renderer's format. */
export function terrainFromReplay(t) {
  return { x: t.x, y: t.y, helipadX1: t.helipad_x1, helipadX2: t.helipad_x2, helipadY: t.helipad_y };
}

export class ReplayPlayer {
  /** @param {object} data Replay file contents. */
  constructor(data) {
    this.data = data;
    this.col = Object.fromEntries(data.columns.map((c, i) => [c, i]));
    this.stepsPerFrame = data.frame_step ?? 2; // physics steps per stored frame
    // Start with the representative episode (the one shown in the README GIF).
    this.load(data.representative ?? 0);
  }

  get episodeCount() {
    return this.data.episodes.length;
  }

  load(index) {
    this.index = ((index % this.episodeCount) + this.episodeCount) % this.episodeCount;
    this.episode = this.data.episodes[this.index];
    this.terrain = terrainFromReplay(this.episode.terrain);
    this.cursor = 0;
    this.tick = 0;
    this.done = false;
  }

  /** Advance one physics step (50 Hz). Returns true when the episode has finished. */
  step() {
    if (this.done) return true;
    this.tick++;
    if (this.tick % this.stepsPerFrame === 0) this.cursor++;
    if (this.cursor >= this.episode.frames.length - 1) {
      this.cursor = this.episode.frames.length - 1;
      this.done = true;
    }
    return this.done;
  }

  current() {
    const f = this.episode.frames[this.cursor];
    const c = this.col;
    const flags = f[c.flags];
    return {
      frame: {
        terrain: this.terrain,
        lander: { x: f[c.x], y: f[c.y], angle: f[c.angle] },
        legs: [
          { x: f[c.leg0_x], y: f[c.leg0_y], angle: f[c.leg0_angle] },
          { x: f[c.leg1_x], y: f[c.leg1_y], angle: f[c.leg1_angle] },
        ],
        contacts: [Boolean(flags & FLAG_LEG0), Boolean(flags & FLAG_LEG1)],
        engines: {
          main: flags & FLAG_MAIN ? 1 : 0,
          left: flags & FLAG_LEFT ? 1 : 0,
          right: flags & FLAG_RIGHT ? 1 : 0,
        },
      },
      q: [f[c.q0], f[c.q1], f[c.q2], f[c.q3]],
      action: f[c.action],
      executed: f[c.executed],
      faultActive: Boolean(flags & FLAG_FAULT),
      step: this.cursor * this.stepsPerFrame,
    };
  }
}
