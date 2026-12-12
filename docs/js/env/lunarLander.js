// JavaScript port of Gymnasium's LunarLander-v3 (discrete actions, no wind) on planck.js.
//
// Ported from gymnasium/envs/box2d/lunar_lander.py: same constants, terrain generation,
// lander/leg bodies and joints, engine impulses (including the dispersion noise and the
// orientation-dependent side-engine lever arm), observation normalisation, reward and
// termination. The time limit (1000 steps) mirrors Gymnasium's TimeLimit wrapper.
//
// Randomness comes from an injected generator with a `uniform(low, high)` method that is
// called in the same order as NumPy's `np_random.uniform` in the Python env:
// 12 terrain heights, 2 initial-force components, then 2 dispersion values per step.
//
// Requires planck.js (loaded as a global by docs/vendor/planck.min.js, or passed in).

import { SeededRandom } from "./rng.js";

export const FPS = 50;
export const SCALE = 30.0;
export const MAIN_ENGINE_POWER = 13.0;
export const SIDE_ENGINE_POWER = 0.6;
export const INITIAL_RANDOM = 1000.0;
export const LANDER_POLY = [
  [-14, 17], [-17, 0], [-17, -10], [17, -10], [17, 0], [14, 17],
];
export const LEG_AWAY = 20;
export const LEG_DOWN = 18;
export const LEG_W = 2;
export const LEG_H = 8;
export const LEG_SPRING_TORQUE = 40;
export const SIDE_ENGINE_HEIGHT = 14;
export const SIDE_ENGINE_AWAY = 12;
export const MAIN_ENGINE_Y_LOCATION = 4;
export const VIEWPORT_W = 600;
export const VIEWPORT_H = 400;
export const W = VIEWPORT_W / SCALE; // 20 world units
export const H = VIEWPORT_H / SCALE; // 13.333 world units
export const CHUNKS = 11;
export const MAX_EPISODE_STEPS = 1000;

export const ACTIONS = { NOOP: 0, LEFT: 1, MAIN: 2, RIGHT: 3 };
export const ACTION_NAMES = ["do nothing", "left thruster", "main engine", "right thruster"];

/** Build terrain from 12 uniform heights exactly like LunarLander.reset(). */
export function makeTerrain(heights) {
  const height = heights.slice();
  const chunkX = [];
  for (let i = 0; i < CHUNKS; i++) chunkX.push((W / (CHUNKS - 1)) * i);
  const helipadX1 = chunkX[Math.floor(CHUNKS / 2) - 1];
  const helipadX2 = chunkX[Math.floor(CHUNKS / 2) + 1];
  const helipadY = H / 4;
  for (let k = -2; k <= 2; k++) height[Math.floor(CHUNKS / 2) + k] = helipadY;
  const n = height.length; // CHUNKS + 1; Python's height[-1] wraps to the last element
  const smoothY = [];
  for (let i = 0; i < CHUNKS; i++) {
    smoothY.push(0.33 * (height[(i - 1 + n) % n] + height[i] + height[i + 1]));
  }
  return { x: chunkX, y: smoothY, helipadX1, helipadX2, helipadY };
}

export class LunarLander {
  /**
   * @param {object} [options]
   * @param {number} [options.maxSteps=1000] Time limit (truncation).
   * @param {object} [options.planck] planck.js namespace (defaults to the global).
   */
  constructor({ maxSteps = MAX_EPISODE_STEPS, planck = globalThis.planck } = {}) {
    if (!planck) throw new Error("planck.js is not loaded");
    this.pl = planck;
    this.maxSteps = maxSteps;
    this.world = null;
    this.lander = null;
    this.legs = [];
  }

  /**
   * Start a new episode.
   * @param {number|object} seedOrRng Scenario seed, or a generator with uniform(low, high).
   * @returns {{obs: number[], info: object}}
   */
  reset(seedOrRng = 0) {
    const pl = this.pl;
    this.rng = typeof seedOrRng === "number" ? new SeededRandom(seedOrRng) : seedOrRng;
    this.seed = typeof seedOrRng === "number" ? seedOrRng : null;
    this.world = new pl.World({ gravity: pl.Vec2(0, -10) });
    this.gameOver = false;
    this.prevShaping = null;
    this.elapsedSteps = 0;
    this.done = false;
    this.totalReward = 0;
    this.mainEngineFrames = 0;
    this.sideEngineFrames = 0;
    this.lastEngines = { main: 0, left: 0, right: 0 };

    // Terrain
    const heights = [];
    for (let i = 0; i < CHUNKS + 1; i++) heights.push(this.rng.uniform(0, H / 2));
    this.terrain = makeTerrain(heights);
    const t = this.terrain;
    this.moon = this.world.createBody({ type: "static" });
    this.moon.createFixture(pl.Edge(pl.Vec2(0, 0), pl.Vec2(W, 0)), { density: 0, friction: 0.2 });
    for (let i = 0; i < CHUNKS - 1; i++) {
      this.moon.createFixture(
        pl.Edge(pl.Vec2(t.x[i], t.y[i]), pl.Vec2(t.x[i + 1], t.y[i + 1])),
        { density: 0, friction: 0.1 },
      );
    }

    // Lander body
    const initialX = W / 2;
    const initialY = H;
    this.lander = this.world.createBody({
      type: "dynamic", position: pl.Vec2(initialX, initialY), angle: 0,
    });
    this.lander.createFixture(
      pl.Polygon(LANDER_POLY.map(([x, y]) => pl.Vec2(x / SCALE, y / SCALE))),
      {
        density: 5.0, friction: 0.1, restitution: 0.0,
        filterCategoryBits: 0x0010, filterMaskBits: 0x001,
      },
    );
    this.lander.applyForceToCenter(
      pl.Vec2(
        this.rng.uniform(-INITIAL_RANDOM, INITIAL_RANDOM),
        this.rng.uniform(-INITIAL_RANDOM, INITIAL_RANDOM),
      ),
      true,
    );

    // Legs
    this.legs = [];
    for (const i of [-1, 1]) {
      const leg = this.world.createBody({
        type: "dynamic",
        position: pl.Vec2(initialX - (i * LEG_AWAY) / SCALE, initialY),
        angle: i * 0.05,
      });
      leg.createFixture(pl.Box(LEG_W / SCALE, LEG_H / SCALE), {
        density: 1.0, restitution: 0.0, friction: 0.2,
        filterCategoryBits: 0x0020, filterMaskBits: 0x001,
      });
      leg.groundContact = false;
      const joint = pl.RevoluteJoint(
        {
          localAnchorA: pl.Vec2(0, 0),
          localAnchorB: pl.Vec2((i * LEG_AWAY) / SCALE, LEG_DOWN / SCALE),
          referenceAngle: 0, // pybox2d's revoluteJointDef default; planck would infer it
          enableMotor: true,
          enableLimit: true,
          maxMotorTorque: LEG_SPRING_TORQUE,
          motorSpeed: 0.3 * i,
          lowerAngle: i === -1 ? 0.9 - 0.5 : -0.9,
          upperAngle: i === -1 ? 0.9 : -0.9 + 0.5,
        },
        this.lander,
        leg,
      );
      this.world.createJoint(joint);
      this.legs.push(leg);
    }

    // Contact detection (ContactDetector in Python)
    this.world.on("begin-contact", (contact) => {
      const a = contact.getFixtureA().getBody();
      const b = contact.getFixtureB().getBody();
      if (a === this.lander || b === this.lander) this.gameOver = true;
      for (const leg of this.legs) if (leg === a || leg === b) leg.groundContact = true;
    });
    this.world.on("end-contact", (contact) => {
      const a = contact.getFixtureA().getBody();
      const b = contact.getFixtureB().getBody();
      for (const leg of this.legs) if (leg === a || leg === b) leg.groundContact = false;
    });

    // Python's reset() returns the observation of one no-op step (not counted by TimeLimit).
    const { obs } = this._physicsStep(0);
    this.totalReward = 0;
    this.lastObs = obs;
    return { obs, info: {} };
  }

  /**
   * Advance one step (1/50 s).
   * @param {number} action 0 no-op, 1 left engine, 2 main engine, 3 right engine.
   */
  step(action) {
    if (!this.world) throw new Error("call reset() first");
    const result = this._physicsStep(action);
    this.elapsedSteps += 1;
    this.mainEngineFrames += action === 2 ? 1 : 0;
    this.sideEngineFrames += action === 1 || action === 3 ? 1 : 0;
    this.totalReward += result.reward;
    result.truncated = !result.terminated && this.elapsedSteps >= this.maxSteps;
    this.done = result.terminated || result.truncated;
    this.lastObs = result.obs;
    if (this.done) {
      const crashed = result.terminated && (this.gameOver || Math.abs(result.obs[0]) >= 1.0);
      result.info.episode = {
        return: this.totalReward,
        length: this.elapsedSteps,
        terminated: result.terminated,
        truncated: result.truncated,
        crashed,
        landed: result.terminated && !crashed && !this.lander.isAwake(),
        success: this.totalReward >= 200,
        mainEngineFrames: this.mainEngineFrames,
        sideEngineFrames: this.sideEngineFrames,
      };
    }
    return result;
  }

  _physicsStep(action) {
    const pl = this.pl;
    const lander = this.lander;
    const angle = lander.getAngle();
    const tip = [Math.sin(angle), Math.cos(angle)];
    const side = [-tip[1], tip[0]];
    const dispersion = [this.rng.uniform(-1.0, 1.0) / SCALE, this.rng.uniform(-1.0, 1.0) / SCALE];
    const engines = { main: 0, left: 0, right: 0 };

    let mPower = 0.0;
    if (action === 2) {
      mPower = 1.0;
      const ox = tip[0] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) + side[0] * dispersion[1];
      const oy = -tip[1] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) - side[1] * dispersion[1];
      const pos = lander.getPosition();
      const impulsePos = pl.Vec2(pos.x + ox, pos.y + oy);
      lander.applyLinearImpulse(
        pl.Vec2(-ox * MAIN_ENGINE_POWER * mPower, -oy * MAIN_ENGINE_POWER * mPower),
        impulsePos,
        true,
      );
      engines.main = 1;
    }

    let sPower = 0.0;
    if (action === 1 || action === 3) {
      const direction = action - 2; // action 1 is left, action 3 is right
      sPower = 1.0;
      const lever = 3 * dispersion[1] + (direction * SIDE_ENGINE_AWAY) / SCALE;
      const ox = tip[0] * dispersion[0] + side[0] * lever;
      const oy = -tip[1] * dispersion[0] - side[1] * lever;
      const pos = lander.getPosition();
      // 17 (not SIDE_ENGINE_HEIGHT = 14) reproduces the original env's quirk.
      const impulsePos = pl.Vec2(
        pos.x + ox - (tip[0] * 17) / SCALE,
        pos.y + oy + (tip[1] * SIDE_ENGINE_HEIGHT) / SCALE,
      );
      lander.applyLinearImpulse(
        pl.Vec2(-ox * SIDE_ENGINE_POWER * sPower, -oy * SIDE_ENGINE_POWER * sPower),
        impulsePos,
        true,
      );
      if (action === 1) engines.left = 1;
      else engines.right = 1;
    }
    this.lastEngines = engines;

    this.world.step(1.0 / FPS, 6 * 30, 2 * 30);

    const pos = lander.getPosition();
    const vel = lander.getLinearVelocity();
    const obs = [
      (pos.x - VIEWPORT_W / SCALE / 2) / (VIEWPORT_W / SCALE / 2),
      (pos.y - (this.terrain.helipadY + LEG_DOWN / SCALE)) / (VIEWPORT_H / SCALE / 2),
      (vel.x * (VIEWPORT_W / SCALE / 2)) / FPS,
      (vel.y * (VIEWPORT_H / SCALE / 2)) / FPS,
      lander.getAngle(),
      (20.0 * lander.getAngularVelocity()) / FPS,
      this.legs[0].groundContact ? 1.0 : 0.0,
      this.legs[1].groundContact ? 1.0 : 0.0,
    ];

    let reward = 0;
    const shaping =
      -100 * Math.sqrt(obs[0] * obs[0] + obs[1] * obs[1]) -
      100 * Math.sqrt(obs[2] * obs[2] + obs[3] * obs[3]) -
      100 * Math.abs(obs[4]) +
      10 * obs[6] +
      10 * obs[7];
    if (this.prevShaping !== null) reward = shaping - this.prevShaping;
    this.prevShaping = shaping;
    reward -= mPower * 0.3;
    reward -= sPower * 0.03;

    let terminated = false;
    if (this.gameOver || Math.abs(obs[0]) >= 1.0) {
      terminated = true;
      reward = -100;
    }
    if (!lander.isAwake()) {
      terminated = true;
      reward = +100;
    }
    return { obs, reward, terminated, truncated: false, info: { engines } };
  }

  /** Snapshot for the renderer (world units). */
  getFrame() {
    const pose = (b) => {
      const p = b.getPosition();
      return { x: p.x, y: p.y, angle: b.getAngle() };
    };
    return {
      terrain: this.terrain,
      lander: pose(this.lander),
      legs: this.legs.map(pose),
      contacts: this.legs.map((l) => l.groundContact),
      engines: this.lastEngines,
    };
  }
}
