// Canvas renderer: starry sky, terrain, helipad flags, lander, legs, engine flames, particles.
//
// Draws "frames" (world units, y up) produced by LunarLander.getFrame() or decoded from a
// replay. The logical canvas is 600 x 400 px like the original env (SCALE = 30 px/unit);
// it is scaled to the element size and the device pixel ratio.

import { LANDER_POLY, LEG_H, LEG_W, SCALE, VIEWPORT_H, VIEWPORT_W } from "../env/lunarLander.js";
import { mulberry32 } from "../env/rng.js";

const COLORS = {
  skyTop: "#05060f",
  skyBottom: "#141a33",
  ground: "#3a3f4f",
  groundDark: "#1d2029",
  groundEdge: "#9aa3bb",
  pad: "#f5d90a",
  body: "#8b7cf6",
  bodyEdge: "#d9d3ff",
  leg: "#b3a8ff",
  legContact: "#4ade80",
  flameCore: "rgba(255, 244, 214, 0.95)",
  flameOuter: "rgba(255, 140, 40, 0.0)",
  fault: "#ff4d6d",
};

export class Renderer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} [opts] { stars: number of stars, seed: star-field seed }
   */
  constructor(canvas, { stars = 90, seed = 7 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.particles = [];
    const rand = mulberry32(seed);
    this.stars = Array.from({ length: stars }, () => ({
      x: rand() * VIEWPORT_W,
      y: rand() * VIEWPORT_H * 0.8,
      r: rand() * 1.2 + 0.2,
      phase: rand() * Math.PI * 2,
    }));
    this.time = 0;
    this.resize();
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => this.resize()).observe(canvas);
    }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(this.canvas.clientWidth, 1);
    const height = Math.round((width * VIEWPORT_H) / VIEWPORT_W);
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.scale = (width * dpr) / VIEWPORT_W;
  }

  /**
   * Draw one frame.
   * @param {object|null} frame { terrain, lander, legs, contacts, engines }
   * @param {object} [opts] { dt, faults: {left, right, main}, message, subMessage }
   */
  draw(frame, opts = {}) {
    const { ctx } = this;
    const dt = opts.dt ?? 1 / 60;
    this.time += dt;
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    this._sky();
    if (frame) {
      this._terrain(frame.terrain);
      this._spawnParticles(frame);
      this._updateParticles(dt);
      this._lander(frame, opts.faults ?? {});
    }
    if (opts.message) this._message(opts.message, opts.subMessage);
  }

  _sky() {
    const { ctx } = this;
    const g = ctx.createLinearGradient(0, 0, 0, VIEWPORT_H);
    g.addColorStop(0, COLORS.skyTop);
    g.addColorStop(1, COLORS.skyBottom);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, VIEWPORT_W, VIEWPORT_H);
    for (const s of this.stars) {
      const twinkle = 0.55 + 0.45 * Math.sin(this.time * 1.3 + s.phase);
      ctx.fillStyle = `rgba(255,255,255,${0.35 + 0.5 * twinkle})`;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _terrain(t) {
    const { ctx } = this;
    const sx = (x) => x * SCALE;
    const sy = (y) => VIEWPORT_H - y * SCALE;
    ctx.beginPath();
    ctx.moveTo(0, VIEWPORT_H);
    for (let i = 0; i < t.x.length; i++) ctx.lineTo(sx(t.x[i]), sy(t.y[i]));
    ctx.lineTo(VIEWPORT_W, VIEWPORT_H);
    ctx.closePath();
    const g = ctx.createLinearGradient(0, VIEWPORT_H * 0.4, 0, VIEWPORT_H);
    g.addColorStop(0, COLORS.ground);
    g.addColorStop(1, COLORS.groundDark);
    ctx.fillStyle = g;
    ctx.fill();
    ctx.beginPath();
    for (let i = 0; i < t.x.length; i++) {
      if (i === 0) ctx.moveTo(sx(t.x[i]), sy(t.y[i]));
      else ctx.lineTo(sx(t.x[i]), sy(t.y[i]));
    }
    ctx.strokeStyle = COLORS.groundEdge;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    // landing pad and flags (as in the original renderer)
    const padY = sy(t.helipadY);
    ctx.strokeStyle = "rgba(245, 217, 10, 0.55)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(sx(t.helipadX1), padY);
    ctx.lineTo(sx(t.helipadX2), padY);
    ctx.stroke();
    for (const x of [t.helipadX1, t.helipadX2]) {
      const px = sx(x);
      const top = padY - 50;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, padY);
      ctx.lineTo(px, top);
      ctx.stroke();
      ctx.fillStyle = COLORS.pad;
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, top + 10);
      ctx.lineTo(px + 25, top + 5);
      ctx.closePath();
      ctx.fill();
    }
  }

  // Engine nozzles in lander-local pixels (x right, y up) and exhaust directions.
  static nozzles() {
    return {
      main: { x: 0, y: -10, dx: 0, dy: -1 },
      left: { x: 15, y: 10, dx: 1, dy: 0 }, // action 1: exhaust to +x, lander pushed to -x
      right: { x: -15, y: 10, dx: -1, dy: 0 }, // action 3: exhaust to -x, lander pushed to +x
    };
  }

  _toScreen(lander, lx, ly) {
    const c = Math.cos(lander.angle);
    const s = Math.sin(lander.angle);
    const wx = lander.x * SCALE + lx * c - ly * s;
    const wy = lander.y * SCALE + lx * s + ly * c;
    return [wx, VIEWPORT_H - wy];
  }

  _spawnParticles(frame) {
    const e = frame.engines ?? {};
    const nz = Renderer.nozzles();
    const c = Math.cos(frame.lander.angle);
    const s = Math.sin(frame.lander.angle);
    for (const key of ["main", "left", "right"]) {
      if (!e[key]) continue;
      const n = nz[key];
      const [px, py] = this._toScreen(frame.lander, n.x, n.y);
      const dirX = n.dx * c - n.dy * s;
      const dirY = -(n.dx * s + n.dy * c);
      const count = key === "main" ? 3 : 1;
      for (let i = 0; i < count; i++) {
        const speed = (key === "main" ? 140 : 90) * (0.6 + Math.random() * 0.6);
        this.particles.push({
          x: px, y: py,
          vx: dirX * speed + (Math.random() - 0.5) * 40,
          vy: dirY * speed + (Math.random() - 0.5) * 40,
          ttl: 0.5 + Math.random() * 0.3, life: 0.8,
          size: key === "main" ? 2.4 : 1.6,
        });
      }
    }
    if (this.particles.length > 400) this.particles.splice(0, this.particles.length - 400);
  }

  _updateParticles(dt) {
    const { ctx } = this;
    this.particles = this.particles.filter((p) => (p.ttl -= dt) > 0);
    for (const p of this.particles) {
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      const a = Math.max(p.ttl / p.life, 0);
      ctx.fillStyle = `rgba(255, ${Math.round(120 + 120 * a)}, ${Math.round(60 * a)}, ${a})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * (0.6 + a), 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _lander(frame, faults) {
    const { ctx } = this;
    // legs
    frame.legs.forEach((leg, i) => {
      const [x, y] = [leg.x * SCALE, VIEWPORT_H - leg.y * SCALE];
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(-leg.angle);
      ctx.fillStyle = frame.contacts?.[i] ? COLORS.legContact : COLORS.leg;
      ctx.fillRect(-LEG_W, -LEG_H, 2 * LEG_W, 2 * LEG_H);
      ctx.restore();
    });
    // body
    const L = frame.lander;
    ctx.save();
    ctx.translate(L.x * SCALE, VIEWPORT_H - L.y * SCALE);
    ctx.rotate(-L.angle);
    this._flames(frame.engines ?? {});
    ctx.beginPath();
    LANDER_POLY.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, -y) : ctx.lineTo(x, -y)));
    ctx.closePath();
    const g = ctx.createLinearGradient(0, -17, 0, 10);
    g.addColorStop(0, "#a99cff");
    g.addColorStop(1, "#5b4fc4");
    ctx.fillStyle = g;
    ctx.fill();
    ctx.strokeStyle = COLORS.bodyEdge;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "rgba(180, 230, 255, 0.85)";
    ctx.beginPath();
    ctx.arc(0, -7, 4, 0, Math.PI * 2);
    ctx.fill();
    // broken engines: red cross on the nozzle
    const nz = Renderer.nozzles();
    for (const key of ["left", "right", "main"]) {
      if (!faults[key]) continue;
      const n = nz[key];
      const x = n.x;
      const y = -n.y;
      ctx.strokeStyle = COLORS.fault;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x - 4, y - 4);
      ctx.lineTo(x + 4, y + 4);
      ctx.moveTo(x + 4, y - 4);
      ctx.lineTo(x - 4, y + 4);
      ctx.stroke();
    }
    ctx.restore();
  }

  _flames(engines) {
    const { ctx } = this;
    const nz = Renderer.nozzles();
    const flicker = 0.75 + Math.random() * 0.5;
    const draw = (n, length, width) => {
      const x0 = n.x;
      const y0 = -n.y;
      const x1 = x0 + n.dx * length * flicker;
      const y1 = y0 - n.dy * length * flicker;
      const g = ctx.createLinearGradient(x0, y0, x1, y1);
      g.addColorStop(0, COLORS.flameCore);
      g.addColorStop(0.4, "rgba(255, 170, 60, 0.85)");
      g.addColorStop(1, COLORS.flameOuter);
      ctx.fillStyle = g;
      ctx.beginPath();
      const px = -n.dy * width;
      const py = -n.dx * width;
      ctx.moveTo(x0 + px, y0 + py);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x0 - px, y0 - py);
      ctx.closePath();
      ctx.fill();
    };
    if (engines.main) draw(nz.main, 26, 6);
    if (engines.left) draw(nz.left, 13, 3);
    if (engines.right) draw(nz.right, 13, 3);
  }

  _message(text, sub) {
    const { ctx } = this;
    ctx.fillStyle = "rgba(5, 6, 15, 0.55)";
    ctx.fillRect(0, VIEWPORT_H / 2 - 48, VIEWPORT_W, sub ? 96 : 70);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = "700 30px system-ui, sans-serif";
    ctx.fillText(text, VIEWPORT_W / 2, VIEWPORT_H / 2 - (sub ? 6 : -2));
    if (sub) {
      ctx.font = "16px system-ui, sans-serif";
      ctx.fillStyle = "#cbd5ff";
      ctx.fillText(sub, VIEWPORT_W / 2, VIEWPORT_H / 2 + 26);
    }
    ctx.textAlign = "left";
  }
}
