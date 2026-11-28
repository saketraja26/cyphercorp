import { useEffect, useRef } from "react";

/**
 * Hero background: a grid of small cells that drifts like a messy spreadsheet, then snaps
 * into a bar chart (distribution) and a correlation heatmap, the same views the product
 * produces. One canvas, no libraries. Cells ripple around the cursor.
 *
 * Reduced motion: a single static frame (the bar chart), no loop, no pointer effects.
 */

const ACCENT = [216, 255, 62];
const INK = [23, 23, 23];

const PHASES = [
  { key: "messy", label: "raw_export_final_v7.csv", dur: 2400 },
  { key: "bars", label: "distribution · revenue by month", dur: 3600 },
  { key: "heat", label: "correlation · 12 columns", dur: 4000 },
];
const BARS = 1;
const MAX_CELLS = 1500;

function mulberry32(seed) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function corr(i, j) {
  if (i === j) return 1;
  const v = Math.sin(i * 1.7) * Math.sin(j * 1.7) * 0.9 + 0.35 * Math.cos((i - j) * 0.9);
  return Math.max(-1, Math.min(1, v));
}

// Slots for the bar chart, in pixels.
function barSlots(W, H, cell) {
  const slots = [];
  const gap = cell * 0.18;
  const step = cell + gap;
  const bw = 2; // cells wide
  const barGap = 1; // cells between bars
  const usableCols = Math.floor((W * 0.86) / step);
  const nBars = Math.max(6, Math.min(18, Math.floor((usableCols + barGap) / (bw + barGap))));
  const chartW = nBars * bw * step + (nBars - 1) * barGap * step;
  const x0 = (W - chartW) / 2;
  const base = H - cell * 2.2;
  const maxRows = Math.max(3, Math.floor((H * 0.62) / step));
  let tallest = 0;
  const heights = [];
  for (let b = 0; b < nBars; b++) {
    const trend = 0.28 + (b / nBars) * 0.38;
    const wobble = 0.2 * Math.abs(Math.sin(b * 1.9 + 0.6));
    const h = Math.max(2, Math.round(maxRows * Math.min(1, trend + wobble)));
    heights.push(h);
    if (h > heights[tallest]) tallest = b;
  }
  for (let b = 0; b < nBars; b++) {
    for (let c = 0; c < bw; c++) {
      for (let r = 0; r < heights[b]; r++) {
        const top = r === heights[b] - 1;
        slots.push({
          x: x0 + (b * (bw + barGap) + c) * step + cell / 2,
          y: base - r * step,
          s: cell * 0.82,
          rgb: b === tallest ? ACCENT : INK,
          a: b === tallest ? 0.62 : top ? 0.3 : 0.2,
        });
      }
    }
  }
  return slots;
}

// Slots for the correlation heatmap, in pixels.
function heatSlots(W, H, cell) {
  const slots = [];
  const S = cell * 1.9;
  const m = Math.max(6, Math.min(12, Math.floor((H * 0.78) / S)));
  const x0 = (W - m * S) / 2;
  const y0 = (H - m * S) / 2;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      const v = corr(i, j);
      const pos = v >= 0;
      slots.push({
        x: x0 + j * S + S / 2,
        y: y0 + i * S + S / 2,
        s: S * 0.9,
        rgb: pos ? ACCENT : INK,
        a: i === j ? 0.7 : 0.1 + Math.abs(v) * (pos ? 0.55 : 0.3),
      });
    }
  }
  return slots;
}

function build(W, H) {
  const cell = Math.max(22, Math.sqrt((W * H) / MAX_CELLS));
  const cols = Math.ceil(W / cell) + 1;
  const rows = Math.ceil(H / cell) + 1;
  const rnd = mulberry32(7);
  const cells = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const accent = rnd() < 0.05;
      const base = cell * (0.42 + rnd() * 0.4);
      cells.push({
        hx: c * cell + cell / 2,
        hy: r * cell + cell / 2,
        p1: rnd() * 6.283,
        p2: rnd() * 6.283,
        f1: 0.35 + rnd() * 0.6,
        f2: 0.3 + rnd() * 0.6,
        amp: cell * (0.18 + rnd() * 0.5),
        size: base,
        a0: accent ? 0.5 : 0.05 + rnd() * 0.15,
        rgb0: accent ? ACCENT : INK,
        // current state
        x: c * cell + cell / 2,
        y: r * cell + cell / 2,
        s: base,
        a: 0.1,
        cr: INK[0],
        cg: INK[1],
        cb: INK[2],
        ph: 0,
        delay: 0,
        key: 0,
        target: [null, null, null],
      });
    }
  }

  // Assign each chart slot to a cell. Cells are ordered by x (with noise) so each cell
  // travels a moderate distance and the leftover cells stay spread across the whole hero.
  const order = cells
    .map((cell_, idx) => ({ idx, k: cell_.hx + (rnd() - 0.5) * W * 0.5 }))
    .sort((a, b) => a.k - b.k)
    .map((o) => o.idx);
  [barSlots(W, H, cell), heatSlots(W, H, cell)].forEach((slots, n) => {
    slots.sort((a, b) => a.x - b.x || a.y - b.y);
    const K = slots.length;
    const N = cells.length;
    if (K > N) slots.length = N;
    slots.forEach((slot, k) => {
      const cellIdx = order[Math.min(N - 1, Math.floor((k * N) / Math.min(K, N)))];
      cells[cellIdx].target[n + 1] = slot;
    });
  });
  cells.forEach((c) => {
    c.key = c.hx / W;
  });
  return { cells, W, H, cell };
}

export default function HeroCellGrid() {
  const canvasRef = useRef(null);
  const labelRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const host = canvas?.parentElement;
    if (!canvas || !host) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduced = motionQuery.matches;
    let layout = null;
    let raf = 0;
    let running = false;
    let visible = true;
    let phase = 0;
    let phaseStart = performance.now();
    let last = performance.now();
    const pointer = { x: 0, y: 0, strength: 0, target: 0 };

    const setLabel = (text) => {
      if (labelRef.current) labelRef.current.textContent = text;
    };

    const enterPhase = (p, now) => {
      phase = p;
      phaseStart = now;
      canvas.dataset.phase = PHASES[p].key;
      setLabel(PHASES[p].label);
      if (!layout) return;
      const rnd = mulberry32(100 + p + Math.floor(now));
      layout.cells.forEach((c) => {
        // a wave sweeps left to right, with a little randomness per cell
        c.delay = c.key * 0.55 + rnd() * 0.25;
      });
    };

    const desired = (c, ph, t) => {
      const slot = ph === 0 ? null : c.target[ph];
      if (slot) return slot;
      const wob = reduced ? 0 : 1;
      return {
        x: c.hx + Math.sin(t * c.f1 + c.p1) * c.amp * wob,
        y: c.hy + Math.cos(t * c.f2 + c.p2) * c.amp * wob,
        s: c.size,
        rgb: c.rgb0,
        a: ph === 0 ? c.a0 : c.a0 * 0.35,
      };
    };

    const draw = () => {
      const { cells, W, H } = layout;
      ctx.clearRect(0, 0, W, H);
      for (let i = 0; i < cells.length; i++) {
        const c = cells[i];
        let x = c.x;
        let y = c.y;
        let s = c.s;
        if (pointer.strength > 0.01) {
          const dx = x - pointer.x;
          const dy = y - pointer.y;
          const d = Math.hypot(dx, dy);
          if (d < 280 && d > 0.5) {
            const fall = (1 - d / 280) ** 2 * pointer.strength;
            const wave = Math.sin(d * 0.05 - pointer.phase) * fall;
            x += (dx / d) * wave * 14;
            y += (dy / d) * wave * 14;
            s *= 1 + wave * 0.35;
          }
        }
        if (c.a < 0.012) continue;
        ctx.fillStyle = `rgba(${c.cr | 0},${c.cg | 0},${c.cb | 0},${c.a.toFixed(3)})`;
        ctx.fillRect(x - s / 2, y - s / 2, s, s);
      }
    };

    const snapAll = (ph) => {
      layout.cells.forEach((c) => {
        const d = desired(c, ph, 0);
        c.x = d.x;
        c.y = d.y;
        c.s = d.s;
        c.a = d.a;
        [c.cr, c.cg, c.cb] = d.rgb;
        c.ph = ph;
      });
    };

    const frame = (now) => {
      if (!running) return;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const t = now / 1000;

      if (now - phaseStart > PHASES[phase].dur) enterPhase((phase + 1) % PHASES.length, now);

      pointer.strength += (pointer.target - pointer.strength) * (1 - Math.exp(-dt * 6));
      pointer.phase = t * 7;

      const since = (now - phaseStart) / 1000;
      const kPos = 1 - Math.exp(-dt * 7);
      const kCol = 1 - Math.exp(-dt * 5);
      const cells = layout.cells;
      for (let i = 0; i < cells.length; i++) {
        const c = cells[i];
        if (c.ph !== phase && since >= c.delay) c.ph = phase;
        const d = desired(c, c.ph, t);
        c.x += (d.x - c.x) * kPos;
        c.y += (d.y - c.y) * kPos;
        c.s += (d.s - c.s) * kPos;
        c.a += (d.a - c.a) * kCol;
        c.cr += (d.rgb[0] - c.cr) * kCol;
        c.cg += (d.rgb[1] - c.cg) * kCol;
        c.cb += (d.rgb[2] - c.cb) * kCol;
      }
      draw();
      raf = requestAnimationFrame(frame);
    };

    const start = () => {
      if (running || reduced || !visible || document.hidden) return;
      running = true;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    };
    const stop = () => {
      running = false;
      cancelAnimationFrame(raf);
    };

    const resize = () => {
      const rect = host.getBoundingClientRect();
      const W = Math.max(1, Math.round(rect.width));
      const H = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      canvas.style.width = `${W}px`;
      canvas.style.height = `${H}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      layout = build(W, H);
      if (reduced) {
        enterPhase(BARS, performance.now());
        snapAll(BARS);
        draw();
      } else {
        snapAll(phase);
        layout.cells.forEach((c) => {
          c.delay = 0;
        });
        draw();
      }
    };

    const onMove = (e) => {
      if (reduced || e.pointerType === "touch") return;
      const rect = canvas.getBoundingClientRect();
      pointer.x = e.clientX - rect.left;
      pointer.y = e.clientY - rect.top;
      pointer.target = 1;
    };
    const onLeave = () => {
      pointer.target = 0;
    };
    const onVisibility = () => (document.hidden ? stop() : start());
    const onMotionChange = () => {
      reduced = motionQuery.matches;
      stop();
      if (reduced) {
        pointer.strength = 0;
        pointer.target = 0;
      }
      resize();
      start();
    };

    enterPhase(0, performance.now());
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) start();
      else stop();
    });
    io.observe(host);
    host.addEventListener("pointermove", onMove);
    host.addEventListener("pointerleave", onLeave);
    document.addEventListener("visibilitychange", onVisibility);
    motionQuery.addEventListener("change", onMotionChange);
    start();

    return () => {
      stop();
      ro.disconnect();
      io.disconnect();
      host.removeEventListener("pointermove", onMove);
      host.removeEventListener("pointerleave", onLeave);
      document.removeEventListener("visibilitychange", onVisibility);
      motionQuery.removeEventListener("change", onMotionChange);
    };
  }, []);

  return (
    <>
      <canvas ref={canvasRef} className="hero-grid-canvas" aria-hidden="true" />
      <div ref={labelRef} className="hero-grid-label" aria-hidden="true" />
    </>
  );
}
