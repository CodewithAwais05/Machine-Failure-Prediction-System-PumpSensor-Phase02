(() => {
  "use strict";

  const INSTANCE_KEY = "__pumpSensorNeuralLayer";
  const ROOT_ID = "pumpsensor-neural-visual-layer";
  const CANVAS_ID = "pumpsensor-neural-canvas";

  // A Streamlit rerun can execute this script again. Tear down the prior
  // animation loop and resize listener before attaching a replacement.
  try {
    const previous = window[INSTANCE_KEY];
    if (previous && typeof previous.destroy === "function") previous.destroy();
  } catch (_) { /* Decorative layer must never affect the dashboard. */ }

  const currentScript = document.currentScript;
  const host = currentScript && currentScript.parentElement;
  const localRoot = host && host.querySelector("#" + ROOT_ID);
  const allRoots = Array.from(document.querySelectorAll("#" + ROOT_ID));
  const root = localRoot || allRoots[allRoots.length - 1];
  if (!root) return;
  // Remove stale roots left by a prior Streamlit rerun.
  allRoots.forEach((candidate) => {
    if (candidate !== root) candidate.remove();
  });
  const canvas = root.querySelector("#" + CANVAS_ID);
  if (!canvas) return;

  const reducedMotion = window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ctx = canvas.getContext && canvas.getContext("2d", { alpha: true });
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let dpr = 1;
  let raf = 0;
  let destroyed = false;
  let lastFrame = 0;
  const maxFps = reducedMotion ? 8 : 30;
  const frameInterval = 1000 / maxFps;
  const nodes = [];
  const particles = [];
  const NODE_COUNT = 34;
  const PARTICLE_COUNT = 26;

  const random = (min, max) => min + Math.random() * (max - min);

  function resize() {
    const w = Math.max(1, window.innerWidth || document.documentElement.clientWidth);
    const h = Math.max(1, window.innerHeight || document.documentElement.clientHeight);
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    width = w;
    height = h;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    seed();
  }

  function seed() {
    nodes.length = 0;
    particles.length = 0;
    for (let i = 0; i < NODE_COUNT; i++) {
      nodes.push({
        x: random(-30, width + 30),
        y: random(-30, height + 30),
        ox: 0, oy: 0,
        phase: random(0, Math.PI * 2),
        radius: random(1.1, 2.5),
        drift: random(.12, .34)
      });
    }
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const from = Math.floor(random(0, nodes.length));
      let to = (from + Math.floor(random(1, 8))) % nodes.length;
      particles.push({ from, to, t: random(0, 1), speed: random(.0008, .0022) });
    }
  }

  function draw(time) {
    if (destroyed) return;
    if (time - lastFrame < frameInterval) {
      raf = window.requestAnimationFrame(draw);
      return;
    }
    const delta = Math.min(time - (lastFrame || time), 48);
    lastFrame = time;
    const t = reducedMotion ? 0 : time * .00018;

    ctx.clearRect(0, 0, width, height);

    // Fine, low-contrast perspective grid, deliberately independent of theme.
    const horizon = height * .42;
    const gridAlpha = reducedMotion ? .025 : .045;
    ctx.save();
    ctx.strokeStyle = `rgba(68, 177, 235, ${gridAlpha})`;
    ctx.lineWidth = 1;
    for (let i = 0; i < 9; i++) {
      const y = horizon + Math.pow(i / 8, 1.7) * height * .7;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
    }
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(width / 2 + i * 12, horizon);
      ctx.lineTo(width / 2 + i * width * .12, height);
      ctx.stroke();
    }
    ctx.restore();

    nodes.forEach((n) => {
      n.ox = n.x;
      n.oy = n.y;
      if (!reducedMotion) {
        n.x += Math.sin(t + n.phase) * n.drift * (delta / 16);
        n.y += Math.cos(t * .8 + n.phase) * n.drift * (delta / 16);
      }
    });

    // Sparse nearest-neighbour connections keep CPU cost bounded.
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      let linked = 0;
      for (let j = i + 1; j < nodes.length && linked < 4; j++) {
        const b = nodes[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < Math.min(190, width * .19)) {
          const alpha = (1 - dist / Math.min(190, width * .19)) * .16;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = `rgba(65, 177, 238, ${alpha})`;
          ctx.lineWidth = .8;
          ctx.stroke();
          linked++;
        }
      }
    }

    if (!reducedMotion) {
      particles.forEach((p) => {
        p.t += p.speed * delta;
        if (p.t >= 1) {
          p.t = 0;
          p.from = p.to;
          p.to = (p.to + Math.floor(random(1, 8))) % nodes.length;
        }
        const a = nodes[p.from], b = nodes[p.to];
        const x = a.x + (b.x - a.x) * p.t;
        const y = a.y + (b.y - a.y) * p.t;
        ctx.beginPath();
        ctx.arc(x, y, 1.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(91, 222, 255, .72)";
        ctx.shadowColor = "rgba(55, 190, 255, .9)";
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.shadowBlur = 0;
      });
    }

    nodes.forEach((n) => {
      const pulse = reducedMotion ? 0 : (Math.sin(time * .0012 + n.phase) + 1) * .5;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.radius + pulse * .65, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(87, 207, 255, ${.42 + pulse * .28})`;
      ctx.shadowColor = "rgba(37, 164, 255, .8)";
      ctx.shadowBlur = reducedMotion ? 2 : 5 + pulse * 7;
      ctx.fill();
      ctx.shadowBlur = 0;
    });

    if (!reducedMotion) raf = window.requestAnimationFrame(draw);
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (raf) window.cancelAnimationFrame(raf);
    window.removeEventListener("resize", resize);
    try { ctx.clearRect(0, 0, width, height); } catch (_) {}
    if (window[INSTANCE_KEY] === instance) {
      try { delete window[INSTANCE_KEY]; } catch (_) { window[INSTANCE_KEY] = null; }
    }
  }

  const instance = { destroy };
  window[INSTANCE_KEY] = instance;
  window.addEventListener("resize", resize, { passive: true });
  resize();

  if (reducedMotion) {
    draw(frameInterval); // one static frame; no continuous animation loop
  } else {
    raf = window.requestAnimationFrame(draw);
  }
})();