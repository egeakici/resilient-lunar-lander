// Seeded pseudo-random numbers for reproducible scenarios.
//
// A scenario is fully defined by its seed: the same seed gives the same terrain, the same
// initial push and the same engine-dispersion sequence, so a human and the AI can fly
// exactly the same landing.

/** mulberry32: a tiny, fast 32-bit PRNG. Returns a function producing floats in [0, 1). */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Random number generator with the methods the environment and faults need. */
export class SeededRandom {
  constructor(seed = 0) {
    this.seed = seed >>> 0;
    this.next = mulberry32(this.seed);
    this.spareNormal = null;
  }

  /** Uniform float in [0, 1). */
  random() {
    return this.next();
  }

  /** Uniform float in [low, high). */
  uniform(low = 0, high = 1) {
    return low + (high - low) * this.next();
  }

  /** Uniform integer in [0, n). */
  integer(n) {
    return Math.floor(this.next() * n);
  }

  /** Standard normal sample (Box-Muller). */
  normal() {
    if (this.spareNormal !== null) {
      const v = this.spareNormal;
      this.spareNormal = null;
      return v;
    }
    let u = 0;
    while (u === 0) u = this.next();
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spareNormal = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }
}

/**
 * Replays a recorded sequence of uniform samples (used by the physics parity test, which
 * feeds the exact random numbers NumPy produced in Python).
 */
export class ReplayRandom {
  constructor(values) {
    this.values = values;
    this.index = 0;
  }

  uniform() {
    if (this.index >= this.values.length) {
      throw new Error("ReplayRandom: ran out of recorded values");
    }
    return this.values[this.index++];
  }

  random() {
    return this.uniform();
  }
}

/** A fresh random 31-bit seed (for "new scenario" buttons). */
export function randomSeed() {
  return Math.floor(Math.random() * 2 ** 31);
}
