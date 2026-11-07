/* ND2Studios standalone viewer (2026-11-05, panels 2026-11-07) — vanilla JavaScript, no
 * dependencies.
 *
 * The Viewer's controls and arithmetic, rebuilt for a browser: the additive composite
 * (nodelab_v2.viewer.composite_with_clim), the 1 / 99.5-percentile Auto (_auto_clim), the
 * log histogram LUT with its lo / hi handles and gamma dot (HistogramLUT), the M / T / Z
 * strips with a play button and an fps spinner each, the hover readout (_hover_text), the
 * 1-2-5 scale bar (movie_draw._scalebar) and the timestamp (placement.elapsed_text), and the
 * overlays — points, labels, tracks, a scalar wash, a field raster, vectors — in the looks
 * nodelab_v2.overlays declares.
 *
 * Panels. The controls are PANELS — Playback, Channels & LUTs, Overlays, View — each built
 * for a GROUP of viewers (ND2V.panels.<kind>(group)): one viewer in the standalone page,
 * where they stack in the side bar; on a figure page every live item has a ⋯ button whose
 * menu opens any of them as a floating card beside the item, and a panel PLACED on the page
 * in the editor (fig.panels) is built once for every item it drives, so one Playback strip
 * scrubs a label image and a tracking image of the same frames together. Charts are drawn
 * live from their geometry (ND2V.ChartView): a legend entry hides its series, a marker
 * answers a hover, ⋯ downloads the values. ND2V.core holds the pure functions so they can
 * be checked outside a browser; ND2V.mount / ND2V.mountFigure build the DOM.
 */
(function () {
"use strict";
const ND2V = window.ND2V = window.ND2V || {};
ND2V.version = "2";
const GOLDEN = 137.507764;
const PT_MM = 25.4 / 72;
const BAR_STEPS_UM = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000];
const PRESET_FALLBACK = [["Red", [255, 40, 40]], ["Green", [60, 255, 80]], ["Blue", [70, 120, 255]],
  ["Cyan", [60, 230, 240]], ["Magenta", [255, 70, 220]], ["Yellow", [255, 220, 60]],
  ["Orange", [255, 150, 40]], ["Grey", [210, 214, 222]]];
const INK = "#c9d2de", ACCENT = "#6fe3ff", BODY = "#1e242c";
const PANEL_NAMES = { playback: "Playback", channels: "Channels & LUTs", overlays: "Overlays", view: "View & export" };
const SVG_NS = "http://www.w3.org/2000/svg";

// ───────────────────────────── core: pure functions ─────────────────────────────
const clamp = (v, lo, hi) => v < lo ? lo : (v > hi ? hi : v);
function flatWindow(lo, hi) { if (hi > lo) return [lo, hi]; return lo > 0 ? [0, lo] : [lo, lo + 1]; }
function percentile(sorted, p) {          // numpy's linear interpolation
  const n = sorted.length; if (!n) return NaN;
  const pos = (p / 100) * (n - 1), i = Math.floor(pos), f = pos - i;
  return i + 1 < n ? sorted[i] + f * (sorted[i + 1] - sorted[i]) : sorted[i];
}
function sampleValues(plane, target) {    // a[::step, ::step] in data units, finite only
  const { data, w, h } = plane, scale = plane.scale || 1, off = plane.offset || 0;
  const step = Math.max(1, Math.floor(Math.sqrt(data.length / (target || 200000))));
  const out = [];
  for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) {
    const v = data[y * w + x]; if (plane.nan0 && v === 0) continue; out.push(v * scale + off);
  }
  return Float64Array.from(out).sort();
}
function autoWindow(plane) {              // the Viewer's _auto_clim
  const s = sampleValues(plane, 200000);
  if (!s.length) return [0, 1];
  return flatWindow(percentile(s, 1.0), percentile(s, 99.5));
}
function histogram(plane, vmin, vmax, bins) {   // log-normalised bar heights in [0, 1]
  bins = bins || 256;
  const s = sampleValues(plane, 60000), counts = new Float32Array(bins);
  const span = vmax - vmin || 1;
  for (let i = 0; i < s.length; i++) {
    const k = Math.floor((s[i] - vmin) / span * bins);
    if (k >= 0 && k < bins) counts[k] += 1; else if (s[i] === vmax) counts[bins - 1] += 1;
  }
  let m = 0; for (let i = 0; i < bins; i++) { counts[i] = Math.log1p(counts[i]); if (counts[i] > m) m = counts[i]; }
  if (m > 0) for (let i = 0; i < bins; i++) counts[i] /= m;
  return counts;
}
function composite(out, w, h, layers) {   // composite_with_clim, additive, clipped
  const n = w * h, acc = new Float32Array(n * 3);
  for (const L of layers) {
    const lut = new Float32Array(65536), scale = L.scale || 1, off = L.offset || 0;
    let lo = L.lo, hi = L.hi; if (hi <= lo) hi = lo + 1;
    const g = L.gamma && Math.abs(L.gamma - 1) > 1e-3 ? Math.max(L.gamma, 1e-3) : 0;
    const top = Math.min(65535, Math.max(0, Math.ceil((hi - off) / scale)) + 1);
    for (let c = 0; c <= top; c++) { let t = clamp((c * scale + off - lo) / (hi - lo), 0, 1); if (g) t = Math.pow(t, g); lut[c] = t; }
    for (let c = top + 1; c < 65536; c++) lut[c] = 1;
    const r = L.rgb[0] / 255, gg = L.rgb[1] / 255, b = L.rgb[2] / 255, d = L.data;
    for (let i = 0, j = 0; i < n; i++, j += 3) { const t = lut[d[i]]; acc[j] += t * r; acc[j + 1] += t * gg; acc[j + 2] += t * b; }
  }
  for (let i = 0, j = 0, k = 0; i < n; i++, j += 3, k += 4) {
    out[k] = acc[j] * 255; out[k + 1] = acc[j + 1] * 255; out[k + 2] = acc[j + 2] * 255; out[k + 3] = 255;
  }
}
function elapsedText(seconds, span) {     // placement.elapsed_text
  let t = Number(seconds); span = Math.max(0, Number(span)); const sign = t < 0 ? "-" : ""; t = Math.abs(t);
  const p2 = v => String(v).padStart(2, "0");
  if (span < 90) return `${sign}${t.toFixed(1)} s`;
  if (span < 5400) return `${sign}${p2(Math.floor(t / 60))}:${p2(Math.round(t) % 60)}`;
  const s = Math.round(t);
  if (span < 86400) return `${sign}${p2(Math.floor(s / 3600))}:${p2(Math.floor((s % 3600) / 60))}:${p2(s % 60)}`;
  return `${sign}${Math.floor(s / 86400)}d ${p2(Math.floor((s % 86400) / 3600))}:${p2(Math.floor((s % 3600) / 60))}:${p2(s % 60)}`;
}
function fmtIntensity(v) { return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(4))); }
function hsvRgb(hue, sat, val) {          // label_paint._hues_to_rgb
  const hh = ((hue / 60) % 6 + 6) % 6, i = Math.floor(hh), f = hh - i, v = val;
  const p = v * (1 - sat), q = v * (1 - sat * f), t = v * (1 - sat * (1 - f));
  const rgb = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i] || [v, p, q];
  return rgb.map(c => Math.round(clamp(c * 255, 0, 255)));
}
function slotColor(slot, sat255, val255) { return hsvRgb((slot * GOLDEN) % 360, (sat255 == null ? 205 : sat255) / 255, (val255 == null ? 255 : val255) / 255); }
function scalebar(widthPx, pxUm) {        // movie_draw._scalebar
  if (!pxUm || !(pxUm > 0)) return null;
  const target = 0.18 * widthPx * pxUm, fit = BAR_STEPS_UM.filter(s => s <= target);
  if (!fit.length) return null;
  const um = fit[fit.length - 1], q = um / pxUm, fl = Math.floor(q);
  const px = (q - fl === 0.5) ? (fl % 2 === 0 ? fl : fl + 1) : Math.round(q);   // Python's round: half to even
  if (px < 4 || px > widthPx * 0.9) return null;
  return { px, um, label: um < 1000 ? `${um} µm` : `${um / 1000} mm` };
}
function hexRgb(s) {
  const t = String(s || "").trim(); const m = /^#?([0-9a-f]{6})/i.exec(t);
  if (!m) return [255, 255, 255];
  const v = parseInt(m[1], 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
const rgbCss = (rgb, a) => a == null ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
function Scale(kind, lo, hi, m0, m1) {    // figure.charts.Scale (mm ↔ data)
  const log = kind === "log";
  const a = log ? Math.log10(Math.max(lo, 1e-300)) : lo, b = log ? Math.log10(Math.max(hi, 1e-300)) : hi;
  return { fromMm: mm => { const f = (mm - m0) / ((m1 - m0) || 1); const v = a + f * (b - a); return log ? Math.pow(10, v) : v; } };
}
function sharedFrames(lists) {            // the frames a group scrubs: the intersection when it
  const L = lists.filter(f => f && f.length > 1);   // holds more than one, else the union
  if (!L.length) return [];
  const inter = L[0].filter(f => L.every(l => l.includes(f)));
  if (inter.length > 1) return inter;
  const u = new Set(); for (const l of L) for (const f of l) u.add(f);
  return Array.from(u).sort((a, b) => a - b);
}
ND2V.core = { flatWindow, percentile, autoWindow, histogram, composite, elapsedText, fmtIntensity,
  hsvRgb, slotColor, scalebar, hexRgb, sampleValues, Scale, sharedFrames };

// ───────────────────────────── plane store ─────────────────────────────
function decodeRecord(rec) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      try {
        const w = img.naturalWidth, H = img.naturalHeight, u16 = rec.enc === "u16", h = u16 ? H / 2 : H;
        const cv = document.createElement("canvas"); cv.width = w; cv.height = H;
        const ctx = cv.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(img, 0, 0);
        const d = ctx.getImageData(0, 0, w, H).data, n = w * h, out = new Uint16Array(n);
        // a 16-bit plane is two stacked grey halves: the high bytes above the low bytes
        if (u16) for (let i = 0, k = 0, lo = n * 4; i < n; i++, k += 4, lo += 4) out[i] = d[k] * 256 + d[lo];
        else for (let i = 0, k = 0; i < n; i++, k += 4) out[i] = d[k];
        resolve({ data: out, w, h, scale: rec.scale || 1, offset: rec.offset || 0, nan0: !!rec.nan0, extent: rec.extent, lattice: rec.lattice });
      } catch (e) { reject(e); }
    };
    img.onerror = () => reject(new Error("plane did not decode"));
    img.src = rec.png;
  });
}
class PlaneStore {
  constructor(budget) { this.budget = budget || 320e6; this.map = new Map(); this.bytes = 0; this.pending = new Map(); }
  get(key, rec) {
    const have = this.map.get(key);
    if (have) { this.map.delete(key); this.map.set(key, have); return Promise.resolve(have); }
    if (this.pending.has(key)) return this.pending.get(key);
    const p = decodeRecord(rec).then(pl => {
      this.pending.delete(key); this.map.set(key, pl); this.bytes += pl.data.byteLength;
      while (this.bytes > this.budget && this.map.size > 1) { const k = this.map.keys().next().value; this.bytes -= this.map.get(k).data.byteLength; this.map.delete(k); }
      return pl;
    }, e => { this.pending.delete(key); throw e; });
    this.pending.set(key, p); return p;
  }
}

// ───────────────────────────── DOM helpers ─────────────────────────────
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in (attrs || {})) { if (k === "class") e.className = attrs[k]; else if (k === "style") e.style.cssText = attrs[k]; else if (k.startsWith("on")) e.addEventListener(k.slice(2), attrs[k]); else if (k === "text") e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); }
  for (const kid of kids) if (kid != null) e.append(kid);
  return e;
}
function svgEl(tag, attrs) { const e = document.createElementNS(SVG_NS, tag); for (const k in (attrs || {})) if (attrs[k] != null) e.setAttribute(k, attrs[k]); return e; }
function btn(label, onclick, cls) { return h("button", { class: "nd2v-btn" + (cls ? " " + cls : ""), onclick, text: label }); }
function numInput(value, step, onchange, cls) {
  const i = h("input", { class: "nd2v-num" + (cls ? " " + cls : ""), type: "number", step: step || "any", value });
  i.addEventListener("change", () => onchange(Number(i.value))); return i;
}
function deep(o) { return JSON.parse(JSON.stringify(o)); }
function closeMenus() { document.querySelectorAll(".nd2v-menu").forEach(m => m.remove()); }
function popMenu(x, y, head, entries) {   // entries: [label, fn] | null (a rule) | [label, fn, {on}]
  closeMenus();
  const menu = h("div", { class: "nd2v-menu", style: `left:${x}px;top:${y}px` });
  if (head) menu.append(h("div", { class: "head", text: head }));
  for (const e of entries) {
    if (!e) { menu.append(h("div", { class: "rule" })); continue; }
    const [label, fn, opt] = e; const row = h("div", { class: "item" + (opt && opt.on ? " on" : ""), onclick: () => { menu.remove(); fn(); } }, h("span", { class: "tick", text: opt && opt.on ? "✓" : "" }), h("span", { text: label }));
    if (opt && opt.hint) row.title = opt.hint; menu.append(row);
  }
  document.body.append(menu);
  const r = menu.getBoundingClientRect();
  if (r.right > window.innerWidth - 4) menu.style.left = `${Math.max(4, x - r.width)}px`;
  if (r.bottom > window.innerHeight - 4) menu.style.top = `${Math.max(4, y - r.height)}px`;
  const close = ev => { if (!menu.contains(ev.target)) { menu.remove(); document.removeEventListener("pointerdown", close, true); } };
  setTimeout(() => document.addEventListener("pointerdown", close, true), 0);
  return menu;
}
function download(name, text, type) { const a = document.createElement("a"); a.download = name; a.href = URL.createObjectURL(new Blob([text], { type: type || "text/plain" })); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function safeName(s) { return String(s || "figure").replace(/[^\w.-]+/g, "_"); }

// ───────────────────────────── histogram LUT ─────────────────────────────
class HistLUT {
  constructor(onWindow, onGamma) {
    this.cv = h("canvas", { class: "nd2v-hist", title: "Drag the handles to set the LUT · drag the middle dot up/down for gamma · wheel to zoom · double-click to reset the zoom" });
    this.rmin = 0; this.rmax = 1; this.vmin = 0; this.vmax = 1; this.lo = 0; this.hi = 1; this.gamma = 1; this.tint = [120, 170, 255];
    this.hist = null; this.plane = null; this.drag = null; this.onWindow = onWindow; this.onGamma = onGamma;
    this.cv.addEventListener("pointerdown", e => this.down(e));
    this.cv.addEventListener("pointermove", e => { if (this.drag) this.apply(e); });
    this.cv.addEventListener("pointerup", () => { this.drag = null; });
    this.cv.addEventListener("dblclick", () => { this.vmin = this.rmin; this.vmax = this.rmax; this.rebin(); });
    this.cv.addEventListener("wheel", e => this.wheel(e), { passive: false });
    this.cv.addEventListener("contextmenu", e => e.preventDefault());
  }
  setRange(rmin, rmax) { rmax = rmax > rmin ? rmax : rmin + 1; if (rmin !== this.rmin || rmax !== this.rmax) { this.rmin = rmin; this.rmax = rmax; this.vmin = rmin; this.vmax = rmax; } this.paint(); }
  setWindow(lo, hi) { this.lo = lo; this.hi = hi; this.paint(); }
  setGamma(g) { this.gamma = Math.max(0.01, g); this.paint(); }
  setTint(rgb) { this.tint = rgb; this.paint(); }
  setValues(plane) { this.plane = plane; this.rebin(); }
  rebin() { this.hist = this.plane ? histogram(this.plane, this.vmin, this.vmax, 256) : null; this.paint(); }
  fitView() { const lo = Math.min(this.lo, this.hi), hi = Math.max(this.lo, this.hi); const pad = Math.max((hi - lo) * 0.15, (this.rmax - this.rmin) * 1e-3);
    this.vmin = Math.max(this.rmin, lo - pad); this.vmax = Math.min(this.rmax, hi + pad); if (this.vmax - this.vmin < 1e-9) { this.vmin = this.rmin; this.vmax = this.rmax; } this.rebin(); }
  v2x(v) { return (v - this.vmin) / (this.vmax - this.vmin) * this.cv.clientWidth; }
  x2v(x) { return this.vmin + clamp(x / Math.max(1, this.cv.clientWidth), 0, 1) * (this.vmax - this.vmin); }
  gammaDot() { const xlo = this.v2x(this.lo), xhi = this.v2x(this.hi), H = this.cv.clientHeight; return [xlo + 0.5 * (xhi - xlo), (H - 1) - Math.pow(0.5, this.gamma) * (H - 2)]; }
  down(e) {
    const r = this.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const xlo = this.v2x(this.lo), xhi = this.v2x(this.hi), [mx, my] = this.gammaDot();
    if ((x - mx) ** 2 + (y - my) ** 2 <= 64) this.drag = "gamma";
    else if (Math.abs(x - xlo) <= 6) this.drag = "lo"; else if (Math.abs(x - xhi) <= 6) this.drag = "hi";
    else if (xlo < x && x < xhi) this.drag = "band"; else this.drag = Math.abs(x - xlo) < Math.abs(x - xhi) ? "lo" : "hi";
    this.x0 = x; this.lo0 = this.lo; this.hi0 = this.hi; this.cv.setPointerCapture(e.pointerId); this.apply(e); e.preventDefault();
  }
  apply(e) {
    const r = this.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, eps = (this.vmax - this.vmin) * 1e-3;
    if (this.drag === "gamma") { const bot = this.cv.clientHeight - 1; const m = clamp((bot - y) / Math.max(bot, 1), 0.02, 0.98); this.gamma = clamp(Math.log(m) / Math.log(0.5), 0.1, 10); this.paint(); this.onGamma(this.gamma); return; }
    if (this.drag === "band") { const dv = this.x2v(x) - this.x2v(this.x0), span = this.hi0 - this.lo0; const lo = Math.min(Math.max(this.rmin, this.lo0 + dv), this.rmax - span); this.lo = lo; this.hi = lo + span; }
    else if (this.drag === "lo") this.lo = Math.min(this.x2v(x), this.hi - eps);
    else if (this.drag === "hi") this.hi = Math.max(this.x2v(x), this.lo + eps); else return;
    this.paint(); this.onWindow(this.lo, this.hi);
  }
  wheel(e) {
    e.preventDefault(); const r = this.cv.getBoundingClientRect(); const factor = e.deltaY < 0 ? 0.8 : 1.25; const center = this.x2v(e.clientX - r.left);
    const full = this.rmax - this.rmin; let span = clamp((this.vmax - this.vmin) * factor, full * 1e-3, full);
    const frac = (center - this.vmin) / Math.max(this.vmax - this.vmin, 1e-9); let vmin = center - frac * span, vmax = vmin + span;
    if (vmin < this.rmin) { vmin = this.rmin; vmax = vmin + span; } if (vmax > this.rmax) { vmax = this.rmax; vmin = vmax - span; }
    this.vmin = Math.max(this.rmin, vmin); this.vmax = Math.min(this.rmax, vmax); this.rebin();
  }
  paint() {
    const cv = this.cv, dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 120, H = cv.clientHeight || 56;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = BODY; ctx.fillRect(0, 0, W, H);
    const [r, g, b] = this.tint;
    if (this.hist) { const n = this.hist.length, bw = W / n; ctx.fillStyle = rgbCss(this.tint, 130 / 255); for (let i = 0; i < n; i++) { const bh = this.hist[i] * (H - 2); ctx.fillRect(i * bw, H - bh, bw + 0.6, bh); } }
    const xlo = this.v2x(this.lo), xhi = this.v2x(this.hi);
    ctx.fillStyle = "rgba(255,255,255,0.086)"; ctx.fillRect(xlo, 0, Math.max(1, xhi - xlo), H);
    ctx.strokeStyle = rgbCss(this.tint); ctx.lineWidth = 1.6; ctx.beginPath();
    for (let k = 0; k <= 40; k++) { const tt = k / 40, out = Math.pow(tt, this.gamma); const x = xlo + tt * (xhi - xlo), y = (H - 1) - out * (H - 2); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.stroke();
    ctx.strokeStyle = INK; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xlo, 0); ctx.lineTo(xlo, H); ctx.moveTo(xhi, 0); ctx.lineTo(xhi, H); ctx.stroke();
    ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(xlo, H - 3, 3, 0, 7); ctx.fill(); ctx.beginPath(); ctx.arc(xhi, 3, 3, 0, 7); ctx.fill();
    const [mx, my] = this.gammaDot(); ctx.fillStyle = `rgb(${r},${g},${b})`; ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(mx, my, 4.5, 0, 7); ctx.fill(); ctx.stroke();
  }
}

// ───────────────────────────── a frame strip ─────────────────────────────
// `target` is a Viewer or a ViewerGroup: get(axis), setAxis(axis, frame), stopAll(),
// axisCount(axis), times()
class Strip {
  constructor(axis, frames, target, compact, fps) {
    this.axis = axis; this.frames = frames; this.target = target; this.playing = false; this.timer = null; this.fps = fps || 10; this.ticks = [];
    this.cv = h("canvas", { class: "nd2v-strip", tabindex: "0" });
    this.play = btn("▶", () => this.toggle(), "play small");
    this.play.title = `play ${axis.toUpperCase()} (space on the image plays T)`;
    this.fpsIn = numInput(this.fps, 1, v => { this.fps = Math.max(0.5, v || 10); if (this.playing) this.start(); });
    this.fpsIn.title = "target frames per second for ▶";
    this.read = h("span", { class: "nd2v-readout" });
    this.el = h("div", { class: "nd2v-axis" }, h("span", { class: "ax", text: axis.toUpperCase() }), this.play, this.cv, h("div", { class: "fps" }, this.fpsIn, h("span", { text: "fps" })), this.read);
    if (compact) { this.el.querySelector(".fps").style.display = "none"; }
    const scrub = e => { const r = this.cv.getBoundingClientRect(); const f = clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 0.999999); this.set(Math.floor(f * frames.length)); };
    this.cv.addEventListener("pointerdown", e => { this.cv.setPointerCapture(e.pointerId); this.drag = true; scrub(e); e.preventDefault(); });
    this.cv.addEventListener("pointermove", e => { if (this.drag) scrub(e); else this.hoverTip(e); });
    this.cv.addEventListener("pointerup", () => { this.drag = false; });
    this.cv.addEventListener("wheel", e => { e.preventDefault(); this.step(e.deltaY > 0 ? 1 : -1); }, { passive: false });
    this.cv.addEventListener("keydown", e => { if (e.key === "ArrowRight") { this.step(1); e.preventDefault(); } if (e.key === "ArrowLeft") { this.step(-1); e.preventDefault(); } });
  }
  index() { const cur = this.target.get(this.axis); let i = this.frames.indexOf(cur); if (i < 0) { i = 0; for (let k = 0; k < this.frames.length; k++) if (this.frames[k] <= cur) i = k; } return i; }
  set(i) { i = clamp(i, 0, this.frames.length - 1); this.target.setAxis(this.axis, this.frames[i]); this.paint(); }
  step(d) { this.set(this.index() + d); }
  toggle() { if (this.playing) this.stop(); else { this.target.stopAll(); this.start(); } }
  start() { this.stop(); this.playing = true; this.play.textContent = "⏸"; this.play.classList.add("on"); this.ticks = []; this.timer = setInterval(() => { this.ticks.push(performance.now()); if (this.ticks.length > 20) this.ticks.shift(); this.set((this.index() + 1) % this.frames.length); }, Math.max(1, 1000 / this.fps)); }
  stop() { if (this.timer) clearInterval(this.timer); this.timer = null; this.playing = false; this.play.textContent = "▶"; this.play.classList.remove("on"); this.paint(); }
  hoverTip(e) {
    if (this.axis !== "t") { this.cv.title = ""; return; }
    const tm = this.target.times(); const secs = tm && tm.seconds; if (!secs) { this.cv.title = ""; return; }
    const r = this.cv.getBoundingClientRect(); const i = clamp(Math.floor((e.clientX - r.left) / Math.max(1, r.width) * this.frames.length), 0, this.frames.length - 1); const t = this.frames[i];
    const span = secs[secs.length - 1] - secs[0]; let s = `t ${t + 1}: ${elapsedText(secs[t] - secs[0], span)} after frame 0`;
    if (t > 0) s += ` · ${(secs[t] - secs[t - 1]).toFixed(2)} s after the frame before`;
    if (secs.length > 1) s += ` · mean gap ${(span / (secs.length - 1)).toFixed(2)} s`;
    this.cv.title = s;
  }
  paint() {
    const cv = this.cv, dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 100, H = cv.clientHeight || 22;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    const n = this.frames.length, cur = this.index(); const bw = Math.min(16, (W - 2) / n); const boxes = bw >= 3;
    ctx.fillStyle = "#2b323c"; ctx.fillRect(0, 0, W, H);
    if (boxes) { for (let i = 0; i < n; i++) { ctx.fillStyle = i === cur ? ACCENT : "#39424f"; ctx.fillRect(1 + i * bw, 3, Math.max(1, bw - 1), H - 6); } }
    else { ctx.fillStyle = "#39424f"; ctx.fillRect(1, 3, W - 2, H - 6); ctx.fillStyle = ACCENT; ctx.fillRect(1 + cur / n * (W - 2), 2, Math.max(2, (W - 2) / n), H - 4); }
    let rate = ""; if (this.playing && this.ticks.length > 2) { const d = (this.ticks[this.ticks.length - 1] - this.ticks[0]) / (this.ticks.length - 1); rate = ` · ${(1000 / d).toFixed(1)} fps`; }
    this.read.textContent = `${this.axis} ${this.frames[cur] + 1}/${this.target.axisCount(this.axis)}${rate}`;
  }
}

// ───────────────────────────── a group of viewers ─────────────────────────────
// What a panel drives: one viewer in the standalone page, several on a figure page. The
// first viewer leads (its channels, its looks are what the panel shows); every change is
// applied to all of them.
class ViewerGroup {
  constructor(viewers) { this.viewers = viewers.filter(Boolean); }
  get leader() { return this.viewers[0]; }
  get(axis) { return this.leader ? this.leader.get(axis) : 0; }
  frames(axis) { return sharedFrames(this.viewers.map(v => v.shownFrames(axis))); }
  setAxis(axis, value) { for (const v of this.viewers) v.setFrame({ [axis]: value }); }
  stopAll() { for (const v of this.viewers) v.stopAll(); }
  axisCount(axis) { return Math.max(1, ...this.viewers.map(v => v.doc.axes[axis] || 1)); }
  times() { return this.leader ? this.leader.doc.times : null; }
  listen(panel) { for (const v of this.viewers) v.listeners.push(panel); }
  each(fn) { for (const v of this.viewers) fn(v); }
}

// ───────────────────────────── the panels ─────────────────────────────
function section(title, extra) { const head = h("h4", { text: title }); if (extra) head.append(h("span", { class: "sp" }), extra); return h("div", { class: "nd2v-section" }, head); }

function playbackPanel(group, opts) {
  opts = opts || {};
  const el = h("div", { class: "nd2v-panel nd2v-playback" });
  const strips = [];
  for (const ax of (opts.axes || ["m", "t", "z"])) {
    const frames = group.frames(ax);
    if (frames.length > 1) { const s = new Strip(ax, frames, group, !!opts.compact, opts.fps); strips.push(s); el.append(s.el); }
  }
  if (!strips.length) el.append(h("div", { class: "nd2v-note", text: group.viewers.length ? "one frame on every axis — nothing to play" : "no image is linked to this panel" }));
  const panel = { kind: "playback", el, strips, onFrame() { for (const s of strips) s.paint(); }, paint() { for (const s of strips) s.paint(); } };
  group.listen(panel);
  return panel;
}

function channelsPanel(group, opts) {
  opts = opts || {};
  const lead = group.leader, el = h("div", { class: "nd2v-panel nd2v-channels" });
  if (!lead) { el.append(h("div", { class: "nd2v-note", text: "no image is linked to this panel" })); return { kind: "channels", el }; }
  const autoBtn = btn("Auto", () => { const on = !lead.autoOn; group.each(v => { v.autoOn = on; if (on) for (const c of v.chans) c.userWindow = false; v.render(); }); autoBtn.classList.toggle("on", on); }, lead.autoOn ? "on" : "");
  autoBtn.title = "Auto: recompute the 1 / 99.5-percentile window for every frame";
  const fitBtn = btn("Fit", () => { for (const c of cols) c.hist.fitView(); }); fitBtn.title = "zoom every histogram to its window";
  const splitBtn = btn("⊞ Split", () => { const on = !lead.split; group.each(v => { v.split = on; v.draw(); }); splitBtn.classList.toggle("on", on); }, lead.split ? "on" : "");
  splitBtn.title = "split-channel view: the composite plus one pane per active channel, one shared zoom";
  el.append(h("div", { class: "nd2v-chan-tools" }, autoBtn, fitBtn, splitBtn));
  const colsEl = h("div", { class: "nd2v-cols" }); el.append(colsEl);
  const cols = [];
  for (const c of lead.chans) {
    const col = h("div", { class: "nd2v-col" });
    const b = h("button", { class: "nd2v-chbtn", text: c.name, title: c.emission_nm ? `${c.name} · emission ${c.emission_nm} nm · right-click for the colour` : `${c.name} · right-click for the colour` });
    const style = () => { b.style.background = rgbCss(c.rgb, 0.22); b.style.borderColor = rgbCss(c.rgb); b.style.color = rgbCss(c.rgb); b.classList.toggle("off", !c.on); };
    b.addEventListener("click", () => { group.each(v => v.applyChannel(c.c, { on: !c.on })); style(); });
    b.addEventListener("contextmenu", e => { e.preventDefault(); colorMenu(lead, c, e.clientX, e.clientY, rgb => { group.each(v => v.applyChannel(c.c, { rgb: rgb.slice() })); hist.setTint(rgb); style(); }); });
    const hist = new HistLUT((lo, hi) => { group.each(v => v.applyChannel(c.c, { lo, hi, userWindow: true })); loIn.value = fmtIntensity(lo); hiIn.value = fmtIntensity(hi); }, g => { group.each(v => v.applyChannel(c.c, { gamma: g })); });
    hist.setRange(c.range[0], c.range[1]); hist.setWindow(c.lo, c.hi); hist.setGamma(c.gamma); hist.setTint(c.rgb);
    const loIn = numInput(fmtIntensity(c.lo), "any", v => { group.each(x => x.applyChannel(c.c, { lo: v, userWindow: true })); hist.setWindow(c.lo, c.hi); });
    const hiIn = numInput(fmtIntensity(c.hi), "any", v => { group.each(x => x.applyChannel(c.c, { hi: v, userWindow: true })); hist.setWindow(c.lo, c.hi); });
    loIn.title = "black point (lo)"; hiIn.title = "white point (hi)"; style();
    col.append(b, hist.cv, h("div", { class: "nd2v-lohi" }, loIn, hiIn));
    colsEl.append(col); cols.push({ c: c.c, hist, loIn, hiIn, style });
    const pl = lead.planes[c.c]; if (pl) hist.setValues(pl);
  }
  const panel = { kind: "channels", el, cols, onRender(v) {
    if (v !== lead) return;
    for (const col of cols) { const c = lead.chans.find(x => x.c === col.c); const pl = lead.planes[col.c]; if (!c) continue; col.hist.setWindow(c.lo, c.hi); col.hist.setGamma(c.gamma); col.hist.setTint(c.rgb); if (pl) col.hist.setValues(pl); col.loIn.value = fmtIntensity(c.lo); col.hiIn.value = fmtIntensity(c.hi); col.style(); }
    autoBtn.classList.toggle("on", !!lead.autoOn); splitBtn.classList.toggle("on", !!lead.split);
  }, paint() { for (const col of cols) col.hist.paint(); } };
  group.listen(panel);
  return panel;
}

function colorMenu(viewer, c, x, y, pick) {
  closeMenus();
  const menu = h("div", { class: "nd2v-menu", style: `left:${x}px;top:${y}px` }, h("div", { class: "head", text: `${c.name} colour` }));
  const choose = rgb => { menu.remove(); pick(rgb); };
  for (const p of (viewer.doc.presets || PRESET_FALLBACK.map(([name, rgb]) => ({ name, rgb })))) menu.append(h("div", { class: "item", onclick: () => choose(p.rgb) }, h("span", { class: "sw", style: `background:${rgbCss(p.rgb)}` }), p.name));
  const custom = h("input", { type: "color", value: `#${c.rgb.map(v => v.toString(16).padStart(2, "0")).join("")}` }); custom.addEventListener("input", () => choose(hexRgb(custom.value)));
  menu.append(h("div", { class: "item" }, custom, "Custom colour…"));
  const emis = viewer.doc.channels.find(d => d.c === c.c); if (emis) menu.append(h("div", { class: "item", onclick: () => choose(emis.rgb.slice()) }, h("span", { class: "sw", style: `background:${rgbCss(emis.rgb)}` }), "Reset to emission colour"));
  document.body.append(menu);
  const close = e => { if (!menu.contains(e.target)) { menu.remove(); document.removeEventListener("pointerdown", close, true); } };
  setTimeout(() => document.addEventListener("pointerdown", close, true), 0);
}

function overlaysPanel(group) {
  const lead = group.leader, box = h("div", { class: "nd2v-panel nd2v-ov" });
  if (!lead) { box.append(h("div", { class: "nd2v-note", text: "no image is linked to this panel" })); return { kind: "overlays", el: box }; }
  const ov = lead.ov, tabs = h("div", { class: "nd2v-tabs" }), bodies = [];
  const avail = ["points", "labels", "tracks", "voxels", "field", "vectors"].filter(t => ov[t]);
  if (!avail.length) box.append(h("div", { class: "nd2v-note", text: "this result carries no overlay" }));
  const show = name => { for (const [n, b, t] of bodies) { b.classList.toggle("on", n === name); t.classList.toggle("on", n === name); } };
  const set = (tab, key, val, redraw) => group.each(v => { if (!v.look[tab]) return; v.look[tab][key] = val; if (redraw) v.invalidate(tab); v.draw(); });
  const slider = (tab, look, key, lo, hi, step, redraw) => { const r = h("input", { class: "nd2v-range", type: "range", min: lo, max: hi, step, value: look[key] }); r.title = `${key}: ${look[key]}`; r.addEventListener("input", () => { r.title = `${key}: ${r.value}`; set(tab, key, Number(r.value), redraw); }); return r; };
  const check = (tab, look, key, label, redraw) => { const c = h("input", { type: "checkbox" }); c.checked = !!look[key]; c.addEventListener("change", () => set(tab, key, c.checked, redraw)); return h("label", {}, c, ` ${label}`); };
  for (const tab of avail) {
    const look = lead.look[tab], body = h("div", { class: "nd2v-tabbody" }), tb = btn(tab[0].toUpperCase() + tab.slice(1), () => show(tab), "nd2v-tab small");
    tabs.append(tb); bodies.push([tab, body, tb]);
    const sel = (key, options) => { const s = h("select", { class: "nd2v-num" }); for (const o of options) s.append(h("option", { value: o, text: o })); s.value = look[key]; s.addEventListener("change", () => set(tab, key, s.value, true)); return s; };
    const row = (...kids) => body.append(h("div", { class: "nd2v-row" }, ...kids));
    row(check(tab, look, "enabled", `draw ${tab}`), h("span", { class: "sp" }), h("label", { text: "opacity" }), slider(tab, look, "opacity", 0, 100, 1));
    if (tab === "points") { row(h("label", { text: "colour by" }), sel("color_mode", ["single", "per_point", "per_z", "per_layer"]), h("label", { text: "size" }), slider(tab, look, "unit_px", 1, 8, 0.5)); row(check(tab, look, "z_project", "show points from every Z"), h("label", { text: "off-plane opacity" }), slider(tab, look, "off_opacity", 0, 100, 1)); if (ov.points.layers) body.append(h("div", { class: "nd2v-note", text: "layers: " + ov.points.layers.join(", ") })); }
    if (tab === "labels") { row(h("label", { text: "style" }), sel("style", ["outline", "fill", "both"]), h("label", { text: "width" }), slider(tab, look, "width", 0.5, 6, 0.5)); row(check(tab, look, "show_ids", "ids"), h("label", { text: "fill opacity" }), slider(tab, look, "fill_opacity", 0, 100, 1, true), h("label", { text: "colour" }), sel("color_mode", ["per_label", "single"])); body.append(h("div", { class: "nd2v-note", text: `raster: ${ov.labels.layer || "?"}` })); }
    if (tab === "tracks") { row(h("label", { text: "trail" }), sel("trail", ["all", "past", "window"]), h("label", { text: "window" }), slider(tab, look, "window", 1, 50, 1), h("label", { text: "width" }), slider(tab, look, "width", 0.5, 6, 0.5)); row(check(tab, look, "fade", "fade with age"), h("label", { text: "colour" }), sel("color_mode", ["per_track", "single"])); }
    if (tab === "voxels") { row(h("label", { text: "colour map" }), sel("colormap", Object.keys(lead.doc.cmaps || { viridis: 1 })), h("label", { text: "alpha" }), sel("alpha_mode", ["ramp", "flat", "gated"])); const au = h("input", { type: "checkbox" }); au.checked = !!look.clim_auto; const lo = numInput(look.clim_lo, "any", v => { set(tab, "clim_lo", v, true); set(tab, "clim_auto", false, true); au.checked = false; }); const hi = numInput(look.clim_hi, "any", v => { set(tab, "clim_hi", v, true); set(tab, "clim_auto", false, true); au.checked = false; }); au.addEventListener("change", () => set(tab, "clim_auto", au.checked, true)); row(h("label", {}, au, " limits from the data"), lo, hi); }
    if (tab === "field") { row(h("label", { text: "style" }), sel("style", ["smooth", "cells"]), h("label", { text: "colour map" }), sel("colormap", ["auto"].concat(Object.keys(lead.doc.cmaps || {})))); const lim = sel("limits", ["series", "frame", "manual"]); const lo = numInput(look.clim_lo, "any", v => { set(tab, "clim_lo", v, true); set(tab, "limits", "manual", true); lim.value = "manual"; }); const hi = numInput(look.clim_hi, "any", v => { set(tab, "clim_hi", v, true); set(tab, "limits", "manual", true); lim.value = "manual"; }); row(h("label", { text: "limits" }), lim, lo, hi); row(check(tab, look, "colorbar", "colour bar")); body.append(h("div", { class: "nd2v-note", text: `${ov.field.layer} · ${ov.field.label}` })); }
    if (tab === "vectors") { row(check(tab, look, "auto_scale", "auto length"), h("label", { text: "× scale" }), slider(tab, look, "scale", 0.1, 10, 0.1), h("label", { text: "every" }), slider(tab, look, "every", 1, 20, 1)); row(h("label", { text: "colour" }), sel("color_mode", ["magnitude", "flat"]), h("label", { text: "width" }), slider(tab, look, "width", 0.5, 5, 0.5)); }
    box.append(body);
  }
  if (avail.length) { box.prepend(tabs); show(avail[0]); }
  for (const u of (ov.unsupported || [])) box.append(h("div", { class: "nd2v-note", text: `the ${u} overlay is not drawn in an HTML view` }));
  for (const n of (ov.notes || [])) box.append(h("div", { class: "nd2v-note", text: n }));
  return { kind: "overlays", el: box };
}

function viewPanel(group) {
  const lead = group.leader, el = h("div", { class: "nd2v-panel nd2v-view" });
  if (!lead) { el.append(h("div", { class: "nd2v-note", text: "no image is linked to this panel" })); return { kind: "view", el }; }
  const row = h("div", { class: "nd2v-row" });
  row.append(btn("Fit", () => group.each(v => v.fit(true))), btn("1:1", () => group.each(v => v.one())), btn("Save PNG", () => group.each(v => v.savePng())));
  const sb = h("input", { type: "checkbox" }); sb.checked = !!lead.doc.scalebar.show; sb.addEventListener("change", () => group.each(v => { v.doc.scalebar.show = sb.checked; v.draw(); }));
  row.append(h("label", {}, sb, " scale bar"));
  const ts = h("select", { class: "nd2v-num" }); for (const [v, l] of [["elapsed", "elapsed time"], ["clock", "clock"], ["frame", "frame"], ["elapsed_clock", "elapsed + clock"], ["off", "no timestamp"]]) ts.append(h("option", { value: v, text: l }));
  ts.value = lead.doc.timestamp.mode || "off"; ts.addEventListener("change", () => group.each(v => { v.doc.timestamp.mode = ts.value; v.draw(); })); row.append(ts);
  el.append(row, h("div", { class: "nd2v-note", text: "keys on the image: ← → T · ↑ ↓ Z · PgUp PgDn M · space play · Home fit · 0 one-to-one · S split · wheel zoom · drag pan" }));
  return { kind: "view", el };
}
const PANELS = { playback: playbackPanel, channels: channelsPanel, overlays: overlaysPanel, view: viewPanel };
ND2V.panels = PANELS;
ND2V.ViewerGroup = ViewerGroup;

// ───────────────────────────── floating cards ─────────────────────────────
// A panel opened from a ⋯ menu floats beside its item inside the figure sheet; its header
// drags it, ✕ closes it; one card per (item, kind).
function floatCard(host, title, body, near) {
  const card = h("div", { class: "nd2v-float" });
  const head = h("div", { class: "nd2v-float-head" }, h("span", { class: "t", text: title }), h("span", { class: "sp" }));
  const x = btn("✕", () => card.remove(), "small flat"); head.append(x);
  card.append(head, body); host.append(card);
  const hr = host.getBoundingClientRect();
  let left = near.right - hr.left + 8, top = near.top - hr.top;
  if (left + 300 > hr.width) left = Math.max(0, near.left - hr.left - 308);
  if (left < 0) left = Math.max(0, near.left - hr.left);
  card.style.left = `${left}px`; card.style.top = `${Math.max(0, top)}px`;
  head.addEventListener("pointerdown", e => {
    if (e.target === x) return;
    const r0 = card.getBoundingClientRect(), x0 = e.clientX, y0 = e.clientY; head.setPointerCapture(e.pointerId);
    const mv = ev => { card.style.left = `${r0.left - hr.left + ev.clientX - x0}px`; card.style.top = `${r0.top - hr.top + ev.clientY - y0}px`; };
    const up = () => { head.removeEventListener("pointermove", mv); head.removeEventListener("pointerup", up); };
    head.addEventListener("pointermove", mv); head.addEventListener("pointerup", up); e.preventDefault();
  });
  return card;
}

// ───────────────────────────── the viewer ─────────────────────────────
class Viewer {
  constructor(el, doc, opts) {
    this.el = el; this.doc = doc; this.opts = opts || {}; this.compact = !!this.opts.compact;
    this.store = this.opts.store || new PlaneStore(this.opts.cacheBytes || 320e6);
    this.m = doc.start.m; this.t = doc.start.t; this.z = String(doc.start.z);
    this.chans = doc.channels.map(c => Object.assign({}, c, { userWindow: !c.auto }));
    this.autoOn = this.chans.some(c => c.auto);
    this.split = false; this.look = deep(doc.overlays.look || {}); this.ov = doc.overlays || {};
    for (const tab of ["points", "labels", "tracks", "voxels", "field", "vectors"]) if (!this.ov[tab] && this.look[tab]) this.look[tab].enabled = false;
    this.zoom = 1; this.ox = 0; this.oy = 0; this.userView = false; this.gen = 0; this.planes = {}; this.labelCache = new Map(); this.rgbaCache = new Map();
    this.pointIndex = null; this.tracksByM = null; this.hoverPt = null; this.listeners = []; this.floats = {}; this.readoutOn = false;
    this.build(); this.indexOverlays();
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(this.stage);
    this.resize(); this.render();
  }
  // ── state ──
  get(axis) { return axis === "m" ? this.m : axis === "t" ? this.t : this.zIndex(); }
  zIndex() { const v = parseInt(this.z, 10); return Number.isFinite(v) ? v : 0; }
  shownFrames(axis) { return axis === "z" ? this.doc.shown.z.map(v => parseInt(v, 10)).filter(Number.isFinite) : (this.doc.shown[axis] || []); }
  axisCount(axis) { return this.doc.axes[axis] || 1; }
  times() { return this.doc.times; }
  setAxis(axis, value) { this.setFrame({ [axis]: value }); }
  setFrame(f, fromLink) {
    let changed = false;
    if (f.m != null && this.doc.shown.m.includes(f.m) && f.m !== this.m) { this.m = f.m; changed = true; }
    if (f.t != null && this.doc.shown.t.includes(f.t) && f.t !== this.t) { this.t = f.t; changed = true; }
    if (f.z != null && this.doc.shown.z.includes(String(f.z)) && String(f.z) !== this.z) { this.z = String(f.z); changed = true; }
    if (!changed) return;
    this.render(); this.notify("onFrame");
    if (!fromLink && this.opts.onFrame) this.opts.onFrame(this, f);
  }
  notify(what) { for (const l of this.listeners) if (l[what]) l[what](this); }
  stopAll() { for (const l of this.listeners) if (l.strips) for (const s of l.strips) s.stop(); }
  stepAxis(axis, d) { const fr = this.shownFrames(axis); if (fr.length < 2) return; let i = fr.indexOf(this.get(axis)); if (i < 0) i = 0; this.setFrame({ [axis]: fr[clamp(i + d, 0, fr.length - 1)] }); }
  stripFor(axis) { for (const l of this.listeners) if (l.strips) { const s = l.strips.find(x => x.axis === axis); if (s) return s; } return null; }
  applyChannel(c, patch) {
    const ch = this.chans.find(x => x.c === c); if (!ch) return;
    for (const k in patch) ch[k] = patch[k];
    if ("lo" in patch || "hi" in patch) ch.userWindow = patch.userWindow !== false;
    this.render();
  }
  frameKey(c) { return `${this.m},${this.t},${this.z},${c}`; }
  ovKey() { return `${this.m},${this.t},${this.z}`; }
  // ── DOM ──
  build() {
    const el = this.el; el.classList.add("nd2v"); if (this.compact) el.classList.add("compact");
    this.canvas = h("canvas"); this.stage = h("div", { class: "nd2v-stage", tabindex: "0" }, this.canvas);
    this.hover = h("div", { class: "nd2v-hover hint", text: "hover the image to read a pixel" });
    this.status = h("div", { class: "nd2v-status" });
    this.main = h("div", { class: "nd2v-main" }, this.stage, this.hover, this.status);
    el.append(this.main);
    this.buf = document.createElement("canvas");
    if (!this.compact) {
      this.side = h("div", { class: "nd2v-side" }); el.append(this.side);
      const group = new ViewerGroup([this]);
      const pb = section("Playback"); pb.append(playbackPanel(group, { fps: 10 }).el); this.side.append(pb);
      const ch = section("Channels"); ch.append(channelsPanel(group).el); this.side.append(ch);
      const ovHead = btn("▸ Overlays", () => { const on = ovSec.classList.toggle("open"); ovHead.textContent = (on ? "▾ " : "▸ ") + "Overlays"; }, "small flat");
      const ovSec = h("div", { class: "nd2v-section nd2v-collapsible" }, h("h4", {}, ovHead)); ovSec.append(overlaysPanel(group).el); this.side.append(ovSec);
      const vw = section("View"); vw.append(viewPanel(group).el); this.side.append(vw);
    } else {
      // the ⋯ menu: what this panel can do; the hover ministrip; the readout line
      this.more = btn("⋯", e => this.moreMenu(e), "nd2v-more"); this.more.title = "what this panel can do"; el.append(this.more);
      this.mini = h("div", { class: "nd2v-ministrip" }); this.miniPanel = playbackPanel(new ViewerGroup([this]), { compact: true, fps: this.opts.fps }); this.mini.append(this.miniPanel.el); this.stage.append(this.mini);
      this.figRead = h("div", { class: "nd2v-fig-readout" }); el.append(this.figRead);
    }
    // stage interaction
    const st = this.stage;
    st.addEventListener("wheel", e => { e.preventDefault(); const r = st.getBoundingClientRect(); this.zoomAt(e.clientX - r.left, e.clientY - r.top, e.deltaY < 0 ? 1.15 : 1 / 1.15); }, { passive: false });
    st.addEventListener("pointerdown", e => { if (e.button !== 0) return; st.setPointerCapture(e.pointerId); this.dragging = { x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy, moved: false }; st.classList.add("dragging"); st.focus(); });
    st.addEventListener("pointermove", e => { const r = st.getBoundingClientRect(); if (this.dragging) { const dx = e.clientX - this.dragging.x, dy = e.clientY - this.dragging.y; if (Math.abs(dx) + Math.abs(dy) > 2) this.dragging.moved = true; this.ox = this.dragging.ox + dx; this.oy = this.dragging.oy + dy; this.userView = true; this.draw(); } this.onHover(e.clientX - r.left, e.clientY - r.top); });
    st.addEventListener("pointerup", () => { this.dragging = null; st.classList.remove("dragging"); });
    st.addEventListener("pointerleave", () => { this.hoverPt = null; this.hover.textContent = "hover the image to read a pixel"; this.hover.classList.add("hint"); if (this.figRead && !this.readoutOn) this.figRead.textContent = ""; });
    st.addEventListener("dblclick", () => this.fit(true));
    st.addEventListener("keydown", e => this.onKey(e));
    st.addEventListener("contextmenu", e => { if (this.compact) { e.preventDefault(); this.moreMenu(e); } });
  }
  moreMenu(e) {
    const r = this.more ? this.more.getBoundingClientRect() : null;
    const x = e && e.clientX != null && e.type === "contextmenu" ? e.clientX : (r ? r.left : 0), y = e && e.type === "contextmenu" ? e.clientY : (r ? r.bottom + 2 : 0);
    const hasOv = ["points", "labels", "tracks", "voxels", "field", "vectors"].some(t => this.ov[t]);
    const anyFrames = ["m", "t", "z"].some(a => this.shownFrames(a).length > 1);
    const entries = [
      ["Playback — scrub and play M / T / Z", () => this.openPanel("playback"), { on: !!this.floats.playback, hint: anyFrames ? "" : "one frame only" }],
      ["Channels & LUTs — windows, gamma, colours", () => this.openPanel("channels"), { on: !!this.floats.channels }],
      ["Overlays — layers and their looks", () => this.openPanel("overlays"), { on: !!this.floats.overlays, hint: hasOv ? "" : "this result carries no overlay" }],
      ["View & export — fit, 1:1, PNG, scale bar, timestamp", () => this.openPanel("view"), { on: !!this.floats.view }],
      null,
      ["Pixel readout", () => { this.readoutOn = !this.readoutOn; this.el.classList.toggle("readout", this.readoutOn); if (!this.readoutOn) this.figRead.textContent = ""; }, { on: this.readoutOn }],
      ["Split channels", () => { this.split = !this.split; this.draw(); }, { on: this.split }],
      null,
      ["Fit", () => this.fit(true)], ["1:1", () => this.one()], ["Save PNG", () => this.savePng()],
    ];
    popMenu(x, y, this.doc.title, entries);
  }
  openPanel(kind) {
    const have = this.floats[kind];
    if (have && have.isConnected) { have.remove(); delete this.floats[kind]; return null; }
    const host = this.opts.floatHost || this.el.parentElement || document.body;
    const panel = PANELS[kind](new ViewerGroup([this]), { fps: this.opts.fps });
    const card = floatCard(host, `${PANEL_NAMES[kind]} · ${this.doc.title}`, panel.el, this.el.getBoundingClientRect());
    card.classList.add(`kind-${kind}`);
    this.floats[kind] = card; if (panel.paint) panel.paint();
    const mo = new MutationObserver(() => { if (!card.isConnected) { if (this.floats[kind] === card) delete this.floats[kind]; this.listeners = this.listeners.filter(l => l !== panel); mo.disconnect(); } });
    mo.observe(host, { childList: true });
    return card;
  }
  // ── overlay indexes ──
  indexOverlays() {
    const pts = this.ov.points; if (pts) { this.pointIndex = new Map(); for (let i = 0; i < pts.m.length; i++) { const k = `${pts.m[i]},${pts.t[i]}`; let a = this.pointIndex.get(k); if (!a) { a = []; this.pointIndex.set(k, a); } a.push(i); } }
    const tr = this.ov.tracks; if (tr) { this.tracksByM = new Map(); for (const t of tr.tracks) { let a = this.tracksByM.get(t.m); if (!a) { a = []; this.tracksByM.set(t.m, a); } a.push(t); } }
  }
  invalidate(tab) { if (tab === "labels") this.labelCache.clear(); else this.rgbaCache.clear(); }
  // ── view transform ──
  resize() { const dpr = window.devicePixelRatio || 1, W = this.stage.clientWidth, H = this.stage.clientHeight; if (!W || !H) return; this.canvas.width = Math.round(W * dpr); this.canvas.height = Math.round(H * dpr); this.canvas.style.width = W + "px"; this.canvas.style.height = H + "px"; if (!this.userView) this.fit(false); else this.draw(); this.notify("paint"); }
  fit(user) { const W = this.stage.clientWidth, H = this.stage.clientHeight, pw = this.doc.plane.w, ph = this.doc.plane.h; if (!W || !H) return; this.zoom = Math.min(W / pw, H / ph); this.ox = (W - pw * this.zoom) / 2; this.oy = (H - ph * this.zoom) / 2; this.userView = false; if (user) this.userView = false; this.draw(); }
  one() { const W = this.stage.clientWidth, H = this.stage.clientHeight; this.zoomAt(W / 2, H / 2, 1 / this.zoom); }
  zoomAt(x, y, f) { const nz = clamp(this.zoom * f, 0.02, 400); f = nz / this.zoom; this.ox = x - (x - this.ox) * f; this.oy = y - (y - this.oy) * f; this.zoom = nz; this.userView = true; this.draw(); }
  imgPt(x, y) { const p = this.doc.plane; return [(x + 0.5) * p.sx - p.x0, (y + 0.5) * p.sy - p.y0]; }
  // ── rendering ──
  async render() {
    const gen = ++this.gen, doc = this.doc, on = this.chans.filter(c => c.on);
    const planes = {};
    try {
      for (const c of on) { const rec = doc.frames[this.frameKey(c.c)]; if (rec) planes[c.c] = await this.store.get(this.frameKey(c.c), rec); }
      const ok = this.ovKey(); const L = this.ov.labels && this.ov.labels.frames[ok]; if (L) this.labelPlane = await this.store.get("L" + ok, L); else this.labelPlane = null;
      const V = this.ov.voxels && this.ov.voxels.frames[ok]; if (V) this.voxPlane = await this.store.get("V" + ok, V); else this.voxPlane = null;
      const F = this.ov.field && this.ov.field.frames[ok]; if (F) this.fieldPlane = await this.store.get("F" + ok, F); else this.fieldPlane = null;
    } catch (e) { this.status.textContent = `decode failed: ${e.message}`; return; }
    if (gen !== this.gen) return;
    this.planes = planes;
    const layers = [];
    for (const c of on) { const pl = planes[c.c]; if (!pl) continue; if (this.autoOn && !c.userWindow) { [c.lo, c.hi] = autoWindow(pl); } layers.push({ data: pl.data, scale: pl.scale, offset: pl.offset, lo: c.lo, hi: c.hi, gamma: c.gamma, rgb: c.rgb }); }
    const w = doc.plane.w, hgt = doc.plane.h; this.buf.width = w; this.buf.height = hgt;
    const ctx = this.buf.getContext("2d"); const img = ctx.createImageData(w, hgt); composite(img.data, w, hgt, layers); ctx.putImageData(img, 0, 0);
    this.paneBufs = {};
    if (this.split && on.length >= 2) for (const c of on) { const pl = planes[c.c]; if (!pl) continue; const cv = document.createElement("canvas"); cv.width = w; cv.height = hgt; const id = cv.getContext("2d").createImageData(w, hgt); composite(id.data, w, hgt, [{ data: pl.data, scale: pl.scale, offset: pl.offset, lo: c.lo, hi: c.hi, gamma: c.gamma, rgb: c.rgb }]); cv.getContext("2d").putImageData(id, 0, 0); this.paneBufs[c.c] = cv; }
    this.draw(); this.syncStatus(); this.notify("onRender"); if (this.hoverPt) this.onHover(this.hoverPt[0], this.hoverPt[1]);
  }
  syncStatus() { const d = this.doc; const parts = [d.title, `${d.axes.x} × ${d.axes.y} px`, `m ${this.m + 1}/${d.axes.m} · t ${this.t + 1}/${d.axes.t} · z ${this.z === "max" || this.z === "mean" ? this.z + " projection" : (this.zIndex() + 1) + "/" + d.axes.z}`]; if (d.plane_um) parts.push(`${d.plane_um.toPrecision(3)} µm/px shown`); this.status.textContent = parts.join("  ·  "); }
  draw() {
    const cv = this.canvas, dpr = window.devicePixelRatio || 1, W = this.stage.clientWidth, H = this.stage.clientHeight; if (!W || !H) return;
    const ctx = cv.getContext("2d"); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cv.width, cv.height);
    const on = this.chans.filter(c => c.on);
    const panes = (this.split && on.length >= 2) ? [{ label: "composite", buf: this.buf, rgb: null }].concat(on.map(c => ({ label: c.name, buf: this.paneBufs[c.c], rgb: c.rgb }))) : [{ label: "", buf: this.buf, rgb: null }];
    const n = panes.length, cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols), pw = W / cols, ph = H / rows;
    panes.forEach((pane, i) => {
      if (!pane.buf) return;
      const px0 = (i % cols) * pw, py0 = Math.floor(i / cols) * ph, f = n > 1 ? Math.min(pw / W, ph / H) : 1;
      const z = this.zoom * f, ox = px0 + this.ox * f, oy = py0 + this.oy * f;
      ctx.save(); ctx.beginPath(); ctx.rect(px0 * dpr, py0 * dpr, pw * dpr, ph * dpr); ctx.clip();
      ctx.setTransform(z * dpr, 0, 0, z * dpr, ox * dpr, oy * dpr); ctx.imageSmoothingEnabled = z < 1; ctx.drawImage(pane.buf, 0, 0);
      if (i === 0) this.drawOverlays(ctx, z, dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (i === 0) this.drawHud(ctx, px0, py0, pw, ph, z, ox - px0, oy - py0);
      if (pane.label) { ctx.font = "bold 12px Segoe UI, sans-serif"; ctx.fillStyle = "rgba(0,0,0,.6)"; ctx.fillText(pane.label, px0 + 7, py0 + 16); ctx.fillStyle = pane.rgb ? rgbCss(pane.rgb) : "#fff"; ctx.fillText(pane.label, px0 + 6, py0 + 15); }
      ctx.restore();
    });
  }
  cmap(name) { const c = this.doc.cmaps || {}; return c[name] || c.viridis || [[0, 0, 0], [255, 255, 255]]; }
  mapColor(lut, t) { const i = clamp(Math.round(t * (lut.length - 1)), 0, lut.length - 1); return lut[i]; }
  rgbaCanvas(key, plane, lut, lo, hi, opacity, alphaMode, nan0, threshold) {
    const ck = `${key}|${lo}|${hi}|${opacity}|${alphaMode}|${lut.length}`; const have = this.rgbaCache.get(ck); if (have && have.lutRef === lut) return have.cv;
    const cv = document.createElement("canvas"); cv.width = plane.w; cv.height = plane.h; const ctx = cv.getContext("2d"); const id = ctx.createImageData(plane.w, plane.h), d = id.data;
    const n = plane.w * plane.h, scale = plane.scale || 1, off = plane.offset || 0, span = (hi - lo) || 1, op = clamp(opacity / 100, 0, 1);
    for (let i = 0, k = 0; i < n; i++, k += 4) { const code = plane.data[i]; if (nan0 && code === 0) continue; const v = code * scale + off; const t = clamp((v - lo) / span, 0, 1); const c = this.mapColor(lut, t); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; let a = op; if (alphaMode === "ramp") a = op * t; else if (alphaMode === "gated") a = v > (threshold || 0) ? op : 0; d[k + 3] = Math.round(a * 255); }
    ctx.putImageData(id, 0, 0); if (this.rgbaCache.size > 24) this.rgbaCache.clear(); this.rgbaCache.set(ck, { cv, lutRef: lut }); return cv;
  }
  labelGeom(key, plane, look) {
    const ck = `${key}|${look.fill_opacity}|${look.color_mode}|${look.color}`; const have = this.labelCache.get(ck); if (have) return have;
    const { data, w, h: hh } = plane, keys = this.ov.labels.keys, paths = new Map(), sums = new Map();
    const colorOf = new Map(); const col = id => { let c = colorOf.get(id); if (!c) { c = look.color_mode === "single" ? hexRgb(look.color) : slotColor(keys && id < keys.length ? keys[id] : id, look.sat, look.val); colorOf.set(id, c); } return c; };
    const pathOf = id => { let p = paths.get(id); if (!p) { p = new Path2D(); paths.set(id, p); } return p; };
    const seg = (id, x0, y0, x1, y1) => { const p = pathOf(id); p.moveTo(x0, y0); p.lineTo(x1, y1); };
    let count = 0;
    for (let y = 0; y < hh; y++) for (let x = 0; x < w; x++) {
      const id = data[y * w + x]; const right = x + 1 < w ? data[y * w + x + 1] : 0, down = y + 1 < hh ? data[(y + 1) * w + x] : 0;
      if (id) { let s = sums.get(id); if (!s) { s = [0, 0, 0]; sums.set(id, s); } s[0] += x; s[1] += y; s[2] += 1; if (x === 0) seg(id, 0, y, 0, y + 1); if (y === 0) seg(id, x, 0, x + 1, 0); }
      if (right !== id) { if (id) { seg(id, x + 1, y, x + 1, y + 1); count++; } if (right) { seg(right, x + 1, y, x + 1, y + 1); count++; } }
      if (down !== id) { if (id) { seg(id, x, y + 1, x + 1, y + 1); count++; } if (down) { seg(down, x, y + 1, x + 1, y + 1); count++; } }
    }
    const fill = document.createElement("canvas"); fill.width = w; fill.height = hh; const id2 = fill.getContext("2d").createImageData(w, hh), d = id2.data, fa = Math.round(clamp(look.fill_opacity / 100, 0, 1) * 255);
    for (let i = 0, k = 0; i < w * hh; i++, k += 4) { const id = data[i]; if (!id) continue; const c = col(id); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = fa; }
    fill.getContext("2d").putImageData(id2, 0, 0);
    const cents = []; for (const [id, s] of sums) cents.push([id, s[0] / s[2] + 0.5, s[1] / s[2] + 0.5]);
    const geom = { paths, colorOf: col, fill, cents, count }; if (this.labelCache.size > 12) this.labelCache.clear(); this.labelCache.set(ck, geom); return geom;
  }
  drawOverlays(ctx, z, dpr) {
    const look = this.look, ov = this.ov, zi = this.zIndex(), proj = this.z === "max" || this.z === "mean";
    const screen = px => px / z;                             // a screen size in plane units
    // scalar wash, under everything
    if (ov.voxels && look.voxels.enabled && this.voxPlane) { const lk = look.voxels; const lims = lk.clim_auto ? ov.voxels.limits : [lk.clim_lo, lk.clim_hi]; const cv = this.rgbaCanvas("V" + this.ovKey(), this.voxPlane, this.cmap(lk.colormap), lims[0], lims[1], lk.opacity, lk.alpha_mode, false, 0); ctx.imageSmoothingEnabled = z < 1; ctx.drawImage(cv, 0, 0); }
    // a measured field's column
    if (ov.field && look.field.enabled && this.fieldPlane) { const lk = look.field, fp = this.fieldPlane; const lims = this.fieldLimits(); const cmap = lk.colormap === "auto" ? ov.field.cmap : lk.colormap; const cv = this.rgbaCanvas("F" + this.ovKey() + lk.colormap, fp, this.cmap(cmap), lims[0], lims[1], lk.opacity, "flat", true, 0); const [y0, y1, x0, x1] = fp.extent.map(v => v); const a = this.imgPt(x0, y0), b = this.imgPt(x1, y1); ctx.imageSmoothingEnabled = lk.style !== "cells"; ctx.drawImage(cv, a[0] - 0.5 * this.doc.plane.sx, a[1] - 0.5 * this.doc.plane.sy, (b[0] - a[0]), (b[1] - a[1])); }
    // vectors
    if (ov.vectors && look.vectors.enabled) { const rows = ov.vectors.frames[this.ovKey()]; if (rows) { const lk = look.vectors, k = (lk.auto_scale ? ov.vectors.auto : 1) * lk.scale, lut = this.cmap(lk.colormap), hi = ov.vectors.mag_hi || 1, flat = hexRgb(lk.color), every = Math.max(1, Math.round(lk.every)); ctx.lineWidth = screen(lk.width); ctx.lineCap = "round"; const head = screen(lk.head_px); for (let i = 0; i < rows.length; i += every) { const [y, x, dy, dx] = rows[i]; const mag = Math.hypot(dx, dy); if (mag < lk.gate) continue; const col = lk.color_mode === "flat" ? flat : this.mapColor(lut, clamp(mag / hi, 0, 1)); ctx.strokeStyle = rgbCss(col, lk.opacity / 100); const a = this.imgPt(x, y), b = this.imgPt(x + dx * k, y + dy * k); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); const ang = Math.atan2(b[1] - a[1], b[0] - a[0]); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - head * Math.cos(ang - 0.5), b[1] - head * Math.sin(ang - 0.5)); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - head * Math.cos(ang + 0.5), b[1] - head * Math.sin(ang + 0.5)); ctx.stroke(); } } }
    // labels
    if (ov.labels && look.labels.enabled && this.labelPlane) { const lk = look.labels, g = this.labelGeom("L" + this.ovKey(), this.labelPlane, lk); if (lk.style !== "outline") { ctx.imageSmoothingEnabled = false; ctx.drawImage(g.fill, 0, 0); } if (lk.style !== "fill") { ctx.lineWidth = screen(lk.width); ctx.lineJoin = "miter"; for (const [id, p] of g.paths) { ctx.strokeStyle = rgbCss(g.colorOf(id), lk.opacity / 100); ctx.stroke(p); } } if (lk.show_ids && g.cents.length <= 400) { ctx.font = `bold ${screen(lk.id_px)}px Segoe UI, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; for (const [id, cx, cy] of g.cents) { ctx.fillStyle = "rgba(0,0,0,.7)"; ctx.fillText(String(id), cx + screen(1), cy + screen(1)); ctx.fillStyle = "#fff"; ctx.fillText(String(id), cx, cy); } } }
    // points
    if (ov.points && look.points.enabled && this.pointIndex) { const pts = ov.points, lk = look.points, idx = this.pointIndex.get(`${this.m},${this.t}`) || []; const unit = screen(lk.unit_px), arm = unit * lk.spread; ctx.lineCap = "round"; for (const i of idx) { const zp = Math.round(pts.z[i]); const onPlane = proj || zp === zi; if (!onPlane && !lk.z_project) continue; const col = lk.color_mode === "single" ? hexRgb(lk.color) : lk.color_mode === "per_z" ? slotColor(zp, lk.sat, lk.val) : lk.color_mode === "per_layer" ? slotColor(pts.layer[i], lk.sat, lk.val) : slotColor(pts.slot[i], lk.sat, lk.val); const a = (onPlane ? lk.opacity : lk.off_opacity) / 100; const [x, y] = this.imgPt(pts.x[i], pts.y[i]); ctx.strokeStyle = rgbCss(col, a); ctx.lineWidth = screen(1.6); for (let s = 1; s <= 3; s++) { const r0 = arm * (s - 1) / 3, r1 = arm * s / 3; ctx.globalAlpha = 1 - (s - 1) * 0.3; ctx.beginPath(); ctx.moveTo(x - r1, y); ctx.lineTo(x - r0, y); ctx.moveTo(x + r0, y); ctx.lineTo(x + r1, y); ctx.moveTo(x, y - r1); ctx.lineTo(x, y - r0); ctx.moveTo(x, y + r0); ctx.lineTo(x, y + r1); ctx.stroke(); } ctx.globalAlpha = 1; ctx.fillStyle = rgbCss([255, 255, 255], a); ctx.fillRect(x - unit * 0.35, y - unit * 0.35, unit * 0.7, unit * 0.7); } }
    // tracks
    if (ov.tracks && look.tracks.enabled && this.tracksByM) { const lk = look.tracks, list = this.tracksByM.get(this.m) || [], T = this.t; ctx.lineWidth = screen(lk.width); ctx.lineJoin = "round"; ctx.lineCap = "round"; for (const tr of list) { const col = lk.color_mode === "single" ? hexRgb(lk.color) : slotColor(tr.slot, lk.sat, lk.val); const n = tr.t.length; let lo = 0, hi = n; if (lk.trail === "past") { hi = 0; while (hi < n && tr.t[hi] <= T) hi++; } else if (lk.trail === "window") { lo = 0; while (lo < n && tr.t[lo] < T - lk.window) lo++; hi = lo; while (hi < n && tr.t[hi] <= T) hi++; } if (hi - lo < 1) continue; if (lk.fade && lk.trail !== "all") { for (let i = lo + 1; i < hi; i++) { const age = T - tr.t[i]; ctx.strokeStyle = rgbCss(col, (lk.opacity / 100) * clamp(1 - age / Math.max(1, lk.window || 10), 0.15, 1)); const a = this.imgPt(tr.x[i - 1], tr.y[i - 1]), b = this.imgPt(tr.x[i], tr.y[i]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); } } else { ctx.strokeStyle = rgbCss(col, lk.opacity / 100); ctx.beginPath(); for (let i = lo; i < hi; i++) { const p = this.imgPt(tr.x[i], tr.y[i]); if (i === lo) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); } ctx.stroke(); } ctx.fillStyle = rgbCss(col, lk.opacity / 100); const vr = screen(lk.vertex_px) / 2; for (let i = lo; i < hi; i++) { const p = this.imgPt(tr.x[i], tr.y[i]); const r = tr.t[i] === T ? screen(lk.head_px) / 2 : vr; ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 7); ctx.fill(); } } }
  }
  fieldLimits() { const lk = this.look.field, ov = this.ov.field; if (lk.limits === "manual") return [lk.clim_lo, lk.clim_hi]; if (lk.limits === "frame" && this.fieldPlane) { const s = sampleValues(this.fieldPlane, 50000); return s.length ? [percentile(s, 1), percentile(s, 99)] : ov.limits; } return ov.limits; }
  drawHud(ctx, px0, py0, pw, ph, z, ox, oy) {
    const doc = this.doc, W = pw, H = ph, imgX0 = px0 + ox, imgY0 = py0 + oy, imgW = doc.plane.w * z, imgH = doc.plane.h * z;
    const ax0 = Math.max(px0, imgX0), ay0 = Math.max(py0, imgY0), ax1 = Math.min(px0 + W, imgX0 + imgW), ay1 = Math.min(py0 + H, imgY0 + imgH);
    const shadow = (fn, x, y) => { ctx.fillStyle = "rgba(0,0,0,.66)"; fn(x + 1, y + 1); ctx.fillStyle = this.decorColor(); fn(x, y); };
    if (doc.scalebar.show && doc.plane_um && ax1 > ax0 && ay1 > ay0) {
      let lenPlane, label; if (doc.scalebar.um > 0) { lenPlane = doc.scalebar.um / doc.plane_um; label = doc.scalebar.um < 1000 ? `${doc.scalebar.um} µm` : `${doc.scalebar.um / 1000} mm`; } else { const sb = scalebar(doc.axes.x, doc.pixel_size_um); if (sb) { lenPlane = sb.um / doc.plane_um; label = sb.label; } }
      if (lenPlane) { let len = Math.min(lenPlane * z, (ax1 - ax0) * 0.9); if (len >= 4) { const inset = Math.max(8, Math.min(16, (ax1 - ax0) * 0.05)); const x1 = ax0 + inset, y1 = ay1 - inset; ctx.fillStyle = "rgba(0,0,0,.43)"; ctx.fillRect(x1 - 1.5, y1 - 4.5, len + 3, 6); ctx.fillStyle = this.decorColor(); ctx.fillRect(x1, y1 - 3, len, 3); ctx.font = "bold 12px Segoe UI, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic"; shadow((x, y) => ctx.fillText(label, x, y), x1 + len / 2, y1 - 7); ctx.textAlign = "left"; } }
    }
    const ts = this.timestampText(); if (ts) { ctx.font = "bold 13px Segoe UI, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top"; shadow((x, y) => ctx.fillText(ts, x, y), px0 + 8, py0 + 6); }
    if (this.ov.field && this.look.field.enabled && this.look.field.colorbar && this.fieldPlane) { const lims = this.fieldLimits(), lk = this.look.field, cmap = this.cmap(lk.colormap === "auto" ? this.ov.field.cmap : lk.colormap); const bx = px0 + W - 24, by = py0 + 10, bw = 10, bh = Math.min(120, H * 0.4); for (let i = 0; i < bh; i++) { const c = this.mapColor(cmap, 1 - i / bh); ctx.fillStyle = rgbCss(c); ctx.fillRect(bx, by + i, bw, 1.5); } ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = 1; ctx.strokeRect(bx - 0.5, by - 0.5, bw + 1, bh + 1); ctx.font = "11px Segoe UI, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "top"; shadow((x, y) => ctx.fillText(fmtIntensity(lims[1]), x, y), bx - 4, by - 2); ctx.textBaseline = "bottom"; shadow((x, y) => ctx.fillText(fmtIntensity(lims[0]), x, y), bx - 4, by + bh + 2); ctx.save(); ctx.translate(bx + bw + 11, by + bh / 2); ctx.rotate(Math.PI / 2); ctx.textAlign = "center"; ctx.textBaseline = "middle"; shadow((x, y) => ctx.fillText(this.ov.field.label, x, y), 0, 0); ctx.restore(); ctx.textAlign = "left"; }
  }
  decorColor() { const named = { white: "#ffffff", black: "#000000", yellow: "#ffd600", cyan: "#00e5ff" }; return named[this.doc.scalebar.color] || "#ffffff"; }
  timestampText() {
    const mode = this.doc.timestamp.mode; if (!mode || mode === "off") return ""; const tm = this.doc.times || {}, T = this.doc.axes.t, t = this.t;
    const clock = () => (tm.clock && tm.clock[t]) || "";
    const elapsed = () => { if (tm.seconds) return elapsedText(tm.seconds[t] - tm.seconds[0], tm.seconds[T - 1] - tm.seconds[0]); if (tm.dt_s) return elapsedText(tm.dt_s * t, tm.dt_s * (T - 1)); return `t ${t + 1}/${T}`; };
    if (mode === "clock") return clock(); if (mode === "frame") return `t ${t + 1}/${T}`; if (mode === "elapsed_clock") { const c = clock(); return c ? `${elapsed()}  [${c}]` : elapsed(); } return elapsed();
  }
  // ── hover ──
  screenToPlane(sx, sy) { const W = this.stage.clientWidth, H = this.stage.clientHeight, on = this.chans.filter(c => c.on); const n = (this.split && on.length >= 2) ? on.length + 1 : 1; const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols), pw = W / cols, ph = H / rows; const i = Math.min(n - 1, Math.floor(sx / pw) + Math.floor(sy / ph) * cols); const px0 = (i % cols) * pw, py0 = Math.floor(i / cols) * ph, f = n > 1 ? Math.min(pw / W, ph / H) : 1; const z = this.zoom * f, ox = px0 + this.ox * f, oy = py0 + this.oy * f; return [(sx - ox) / z, (sy - oy) / z]; }
  onHover(sx, sy) {
    this.hoverPt = [sx, sy]; const [px, py] = this.screenToPlane(sx, sy); const doc = this.doc, p = doc.plane;
    if (px < 0 || py < 0 || px >= p.w || py >= p.h) { this.hover.textContent = "hover the image to read a pixel"; this.hover.classList.add("hint"); if (this.figRead && !this.readoutOn) this.figRead.textContent = ""; return; }
    const xf = (px + p.x0) / p.sx - 0.5, yf = (py + p.y0) / p.sy - 0.5;   // the node's own pixel grid
    const parts = [`x ${Math.floor(xf + 0.5)}, y ${Math.floor(yf + 0.5)} px`];
    const vals = []; const ix = Math.floor(px), iy = Math.floor(py);
    for (const c of this.chans) { if (!c.on) continue; const pl = this.planes[c.c]; if (!pl) continue; const v = pl.data[iy * pl.w + ix] * (pl.scale || 1) + (pl.offset || 0); vals.push(`${c.name} ${fmtIntensity(v)}`); }
    if (doc.pixel_size_um) { parts.push(`${(xf * doc.pixel_size_um).toFixed(1)}, ${(yf * doc.pixel_size_um).toFixed(1)} µm`); const st = doc.stage_ok && doc.positions.stage_xy_um[this.m]; if (st) { const sxx = st[0] + (xf - (doc.axes.x - 1) / 2) * doc.pixel_size_um, syy = st[1] + (yf - (doc.axes.y - 1) / 2) * doc.pixel_size_um; parts.push(`stage ${sxx.toFixed(1)}, ${syy.toFixed(1)} µm`); } }
    if (vals.length) parts.push(vals.join(" · "));
    if (this.labelPlane) { const id = this.labelPlane.data[iy * this.labelPlane.w + ix]; if (id) parts.push(`${this.ov.labels.layer || "label"} ${id}`); }
    if (this.fieldPlane && this.look.field.enabled) { const fp = this.fieldPlane, [y0, y1, x0, x1] = fp.extent; const gx = (xf - x0) / ((x1 - x0) || 1) * fp.w, gy = (yf - y0) / ((y1 - y0) || 1) * fp.h; if (gx >= 0 && gy >= 0 && gx < fp.w && gy < fp.h) { const code = fp.data[Math.floor(gy) * fp.w + Math.floor(gx)]; if (code !== 0) parts.push(`${this.ov.field.column} ${fmtIntensity(code * fp.scale + fp.offset)}`); } }
    const text = parts.join("  ·  "); this.hover.textContent = text; this.hover.classList.remove("hint"); if (this.figRead) this.figRead.textContent = text;
  }
  onKey(e) {
    const k = e.key;
    if (k === "ArrowRight" || k === "ArrowLeft") this.stepAxis("t", k === "ArrowRight" ? 1 : -1);
    else if (k === "ArrowUp" || k === "ArrowDown") this.stepAxis("z", k === "ArrowUp" ? 1 : -1);
    else if (k === "PageUp" || k === "PageDown") this.stepAxis("m", k === "PageDown" ? 1 : -1);
    else if (k === " ") { const s = this.stripFor("t"); if (s) s.toggle(); }
    else if (k === "Home") this.fit(true); else if (k === "0") this.one();
    else if (k === "s" || k === "S") { this.split = !this.split; this.render(); } else return;
    e.preventDefault();
  }
  savePng() { const cv = this.canvas, a = document.createElement("a"); a.download = `${safeName(this.doc.title)}_m${this.m}_t${this.t}_z${this.z}.png`; a.href = cv.toDataURL("image/png"); a.click(); }
}

// ───────────────────────────── a chart, drawn live ─────────────────────────────
// The chart's geometry (nodegraph.figure.charts.chart_geometry: marks, texts, legend, colour
// bar in page millimetres) drawn as SVG in the item's place — the same lines the editor and
// the PNG export paint — so a legend entry can hide its series, a marker can answer a hover
// and the values can be downloaded.
class ChartView {
  constructor(el, rec, fig, tip) {
    this.el = el; this.rec = rec; this.g = rec.geometry; this.fig = fig; this.tip = tip; this.hidden = new Set(); this.hoverMark = null;
    const [x, y, w, hh] = rec.rect_mm;
    this.svg = svgEl("svg", { viewBox: `${x} ${y} ${w} ${hh}`, preserveAspectRatio: "none", class: "nd2v-chart-svg" });
    this.svg.style.fontFamily = (fig.page && fig.page.font) === "serif" ? "'DejaVu Serif', Georgia, serif" : "'DejaVu Sans', 'Segoe UI', sans-serif";
    el.append(this.svg);
    // the labelled series, in order: legend entry k ↔ labelled[k]
    this.labelled = (rec.series || []).map((s, i) => (s && s.label ? i : -1)).filter(i => i >= 0);
    this.draw();
    el.addEventListener("mousemove", e => this.onMove(e));
    el.addEventListener("mouseleave", () => { this.tip.style.display = "none"; this.setHover(null); });
    this.more = btn("⋯", e => this.moreMenu(e), "nd2v-more"); this.more.title = "what this chart can do"; el.append(this.more);
    el.addEventListener("contextmenu", e => { e.preventDefault(); this.moreMenu(e); });
  }
  moreMenu(e) {
    const r = this.more.getBoundingClientRect();
    const x = e.type === "contextmenu" ? e.clientX : r.left, y = e.type === "contextmenu" ? e.clientY : r.bottom + 2;
    const name = safeName(this.fig.title) + "_" + safeName(this.rec.id || "chart");
    const entries = [];
    if (this.rec.csv) entries.push(["Download the values (CSV)", () => download(name + ".csv", this.rec.csv, "text/csv")]);
    entries.push(["Save as SVG", () => { const s = this.svg.cloneNode(true); s.setAttribute("xmlns", SVG_NS); const [, , w, hh] = this.rec.rect_mm; s.setAttribute("width", `${w}mm`); s.setAttribute("height", `${hh}mm`); download(name + ".svg", new XMLSerializer().serializeToString(s), "image/svg+xml"); }]);
    if (this.labelled.length) { entries.push(null); entries.push(["Show every series", () => { this.hidden.clear(); this.draw(); }, { on: !this.hidden.size }]); for (const i of this.labelled) { const s = this.rec.series[i]; entries.push([s.label, () => this.toggle(i), { on: !this.hidden.has(i) }]); } }
    popMenu(x, y, (this.g.x.label || this.g.y.label) ? `${this.g.y.label || "y"} vs ${this.g.x.label || "x"}` : "chart", entries);
  }
  toggle(i) { if (this.hidden.has(i)) this.hidden.delete(i); else this.hidden.add(i); this.draw(); }
  col(c) { return c == null ? "none" : String(c); }
  pt(w) { return `${(w || 0) * PT_MM}`; }
  draw() {
    const svg = this.svg, g = this.g; while (svg.firstChild) svg.removeChild(svg.firstChild);
    this.defs = svgEl("defs"); svg.append(this.defs);
    const fg = g.fg || "#111";
    for (const mk of g.marks || []) { if (mk.series != null && this.hidden.has(mk.series)) continue; this.mark(mk, fg); }
    for (const tx of g.texts || []) this.text(tx);
    if (g.legend) this.legend(g.legend, fg);
    if (g.colorbar) this.colorbar(g.colorbar, fg);
    this.hoverEl = svgEl("circle", { r: 0, fill: "none", stroke: ACCENT, "stroke-width": this.pt(1.2), class: "nd2v-chart-hover" }); svg.append(this.hoverEl);
  }
  add(tag, attrs, mk) { const e = svgEl(tag, attrs); if (mk && mk.series != null) e.setAttribute("data-series", mk.series); this.svg.append(e); return e; }
  path(segs) { return segs.map(([a, b]) => `M${a[0]} ${a[1]}L${b[0]} ${b[1]}`).join(""); }
  dash(d) { return d === "dashed" ? "1.2 0.8" : d === "dotted" ? "0.3 0.6" : null; }
  mark(mk, fg) {
    const k = mk.kind, st = mk.stroke, lw = this.pt(mk.width_pt);
    if (k === "rect") { const [x, y, w, hh] = mk.rect_mm; this.add("rect", { x, y, width: w, height: hh, fill: this.col(mk.fill), stroke: this.col(st), "stroke-width": lw }, mk); }
    else if (k === "segments") { this.add("path", { d: this.path(mk.segs_mm || []), stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 0.6), fill: "none", "stroke-linecap": "round" }, mk); }
    else if (k === "polyline") { const pts = mk.pts_mm || []; if (pts.length >= 2) this.add("polyline", { points: pts.map(p => p.join(",")).join(" "), stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 1), fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": this.dash(mk.dash) }, mk); }
    else if (k === "polygon") { const pts = mk.pts_mm || []; if (pts.length >= 3) this.add("polygon", { points: pts.map(p => p.join(",")).join(" "), stroke: this.col(st), "stroke-width": this.pt(mk.width_pt || 0.5), fill: this.col(mk.fill) }, mk); }
    else if (k === "markers") {
      const r = (mk.size_pt || 3) * PT_MM / 2, fills = mk.fills, shape = mk.shape || "circle";
      (mk.pts_mm || []).forEach((q, i) => { const fill = fills && i < fills.length ? fills[i] : mk.fill; const e = this.marker(shape, q[0], q[1], r, this.col(fill), st ? this.col(st) : null, this.pt(mk.stroke_pt || 0.5), fill || st || fg); e.setAttribute("data-series", mk.series == null ? "" : mk.series); e.setAttribute("data-index", i); e.classList.add("nd2v-mk"); this.svg.append(e); });
      if (mk.labels) { const pt = (this.fig.page.font_pt || 8) * 0.8; (mk.pts_mm || []).forEach((q, i) => { if (mk.labels[i]) { const t = svgEl("text", { x: q[0] + r * 1.4, y: q[1] - r * 0.8, "font-size": pt * PT_MM, fill: fg }); t.textContent = mk.labels[i]; this.svg.append(t); } }); }
    }
    else if (k === "rects") { for (const rc of mk.rects_mm || []) this.add("rect", { x: rc[0], y: rc[1], width: rc[2], height: rc[3], fill: this.col(mk.fill), stroke: this.col(st), "stroke-width": this.pt(mk.width_pt || 0.5) }, mk); }
    else if (k === "box") {
      const [x, y, w, hh] = mk.rect_mm; this.add("rect", { x, y, width: w, height: hh, fill: this.col(mk.fill), stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 1) }, mk);
      const segs = [mk.median_mm].concat(mk.whiskers_mm || [], mk.caps_mm || []); this.add("path", { d: this.path(segs), stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 1), fill: "none" }, mk);
    }
    else if (k === "cells") { for (const c of mk.cells || []) { if (c.fill == null) continue; if (c.rect_mm) this.add("rect", { x: c.rect_mm[0], y: c.rect_mm[1], width: c.rect_mm[2], height: c.rect_mm[3], fill: c.fill }, mk); else if (c.pts_mm) this.add("polygon", { points: c.pts_mm.map(p => p.join(",")).join(" "), fill: c.fill }, mk); } }
    else if (k === "wedge") { for (const wd of mk.wedges || []) { const r1 = wd.r1_mm, a0 = -wd.a0_deg * Math.PI / 180, a1 = -wd.a1_deg * Math.PI / 180; const x0 = wd.cx_mm + r1 * Math.cos(a0), y0 = wd.cy_mm + r1 * Math.sin(a0), x1 = wd.cx_mm + r1 * Math.cos(a1), y1 = wd.cy_mm + r1 * Math.sin(a1); const large = Math.abs(wd.a1_deg - wd.a0_deg) > 180 ? 1 : 0; this.add("path", { d: `M${wd.cx_mm} ${wd.cy_mm}L${x0} ${y0}A${r1} ${r1} 0 ${large} 0 ${x1} ${y1}Z`, fill: this.col(mk.fill), stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 0.4) }, mk); } }
    else if (k === "rings") { for (const rg of mk.rings || []) this.add("circle", { cx: rg.cx_mm, cy: rg.cy_mm, r: rg.r_mm, fill: "none", stroke: st || "#808080", "stroke-width": this.pt(mk.width_pt || 0.4), "stroke-dasharray": this.dash("dashed") }, mk); }
    else if (k === "bracket") { const x0 = mk.x0_mm, x1 = mk.x1_mm, y = mk.y_mm, d = mk.drop_mm || 1; this.add("path", { d: `M${x0} ${y + d}L${x0} ${y}L${x1} ${y}L${x1} ${y + d}`, stroke: st || fg, "stroke-width": this.pt(mk.width_pt || 0.6), fill: "none" }, mk); }
  }
  marker(shape, x, y, r, fill, stroke, sw, col) {
    let e;
    if (shape === "square") e = svgEl("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r });
    else if (shape === "triangle") e = svgEl("polygon", { points: `${x},${y - r} ${x + r},${y + r} ${x - r},${y + r}` });
    else if (shape === "diamond") e = svgEl("polygon", { points: `${x},${y - r} ${x + r},${y} ${x},${y + r} ${x - r},${y}` });
    else if (shape === "cross" || shape === "plus") { const d = shape === "plus" ? `M${x - r} ${y}L${x + r} ${y}M${x} ${y - r}L${x} ${y + r}` : `M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}`; e = svgEl("path", { d, stroke: col, "stroke-width": Math.max(0.1, r * 0.45), fill: "none", "stroke-linecap": "round" }); return e; }
    else e = svgEl("circle", { cx: x, cy: y, r });
    e.setAttribute("fill", fill); if (stroke) { e.setAttribute("stroke", stroke); e.setAttribute("stroke-width", sw); }
    return e;
  }
  text(tx) {
    const [hz, vt] = String(tx.anchor || "start").split("_");
    const e = svgEl("text", { x: tx.x_mm, y: tx.y_mm, "font-size": (tx.pt || 8) * PT_MM, fill: tx.color || "#111", "text-anchor": hz === "middle" ? "middle" : hz === "end" ? "end" : "start", "font-weight": tx.bold ? "700" : "400" });
    e.style.dominantBaseline = vt === "top" ? "hanging" : vt === "middle" ? "central" : vt === "bottom" ? "text-after-edge" : "alphabetic";
    if (tx.rotate) e.setAttribute("transform", `rotate(${tx.rotate} ${tx.x_mm} ${tx.y_mm})`);
    e.textContent = tx.text; e.classList.add("nd2v-chart-text"); if (tx.role) e.setAttribute("data-role", tx.role); this.svg.append(e); return e;
  }
  legend(leg, fg) {
    const [x, y, w, hh] = leg.rect_mm, lh = leg.line_h_mm || 3, pt = leg.pt || 8;
    if (leg.fill) this.svg.append(svgEl("rect", { x, y, width: w, height: hh, fill: leg.fill, rx: 0.4 }));
    (leg.entries || []).forEach((e, k) => {
      const cy = y + 0.6 + k * lh + lh / 2, col = e.color || fg, idx = this.labelled[k], off = idx != null && this.hidden.has(idx);
      const grp = svgEl("g", { class: "nd2v-leg" + (off ? " off" : ""), style: "cursor:pointer" });
      grp.append(svgEl("rect", { x: x + 0.3, y: cy - lh / 2, width: w - 0.6, height: lh, fill: "transparent" }));
      if (e.fill) grp.append(svgEl("rect", { x: x + 0.8, y: cy - lh * 0.3, width: 3, height: lh * 0.6, fill: col }));
      else if (e.line) grp.append(svgEl("path", { d: `M${x + 0.8} ${cy}L${x + 3.8} ${cy}`, stroke: col, "stroke-width": this.pt(1) }));
      if (e.marker) grp.append(this.marker(e.marker, x + 2.3, cy, 0.6, col, null, 0, col));
      const t = svgEl("text", { x: x + 5, y: cy, "font-size": pt * PT_MM, fill: fg }); t.style.dominantBaseline = "central"; t.textContent = e.label; grp.append(t);
      if (idx != null) { grp.addEventListener("click", ev => { ev.stopPropagation(); this.toggle(idx); }); const tt = svgEl("title"); tt.textContent = off ? "show this series" : "hide this series"; grp.append(tt); }
      this.svg.append(grp);
    });
  }
  colorbar(cb, fg) {
    const [x, y, w, hh] = cb.rect_mm, lut = (this.fig.cmaps || {})[cb.cmap] || [[68, 1, 84], [253, 231, 37]];
    const id = `nd2v-grad-${Math.random().toString(36).slice(2, 8)}`, grad = svgEl("linearGradient", { id, x1: 0, y1: 1, x2: 0, y2: 0 });
    const n = 32; for (let i = 0; i <= n; i++) { const c = lut[Math.round(i / n * (lut.length - 1))]; grad.append(svgEl("stop", { offset: `${(100 * i / n).toFixed(1)}%`, "stop-color": rgbCss(c) })); }
    this.defs.append(grad);
    this.svg.append(svgEl("rect", { x, y, width: w, height: hh, fill: `url(#${id})`, stroke: fg, "stroke-width": this.pt(0.5) }));
    const pt = (cb.pt || 8) * 0.85; let widest = 0;
    for (const t of cb.ticks || []) { this.svg.append(svgEl("path", { d: `M${x + w} ${t.pos_mm}L${x + w + 0.6} ${t.pos_mm}`, stroke: fg, "stroke-width": this.pt(0.5) })); const e = svgEl("text", { x: x + w + 0.9, y: t.pos_mm, "font-size": pt * PT_MM, fill: fg }); e.style.dominantBaseline = "central"; e.textContent = t.label; this.svg.append(e); widest = Math.max(widest, String(t.label).length * 0.55 * pt * PT_MM); }
    if (cb.label) { const lx = x + w + 0.9 + widest + 1.2 + pt * PT_MM, ly = y + hh / 2; const e = svgEl("text", { x: lx, y: ly, "font-size": pt * PT_MM, fill: fg, "text-anchor": "middle", transform: `rotate(90 ${lx} ${ly})` }); e.textContent = cb.label; this.svg.append(e); }
  }
  setHover(mk) {
    this.hoverMark = mk;
    if (!mk) { this.hoverEl.setAttribute("r", 0); return; }
    this.hoverEl.setAttribute("cx", mk.p[0]); this.hoverEl.setAttribute("cy", mk.p[1]); this.hoverEl.setAttribute("r", (mk.mk.size_pt || 3) * PT_MM * 0.9);
  }
  onMove(e) {
    const r = this.el.getBoundingClientRect(), [x, y, w, hh] = this.rec.rect_mm, g = this.g;
    const xmm = x + (e.clientX - r.left) / r.width * w, ymm = y + (e.clientY - r.top) / r.height * hh;
    const [ax, ay, aw, ah] = g.axes_mm; const inside = xmm >= ax && xmm <= ax + aw && ymm >= ay && ymm <= ay + ah;
    const xs = Scale(g.x.scale === "category" ? "linear" : g.x.scale, g.x.lim[0], g.x.lim[1], ax, ax + aw), ys = Scale(g.y.scale === "category" ? "linear" : g.y.scale, g.y.lim[0], g.y.lim[1], ay + ah, ay);
    const fmt = (v, cats) => cats && cats.length ? (cats[Math.round(v)] != null ? cats[Math.round(v)] : "") : fmtIntensity(Number(v.toPrecision(4)));
    let best = null;
    for (const mk of g.marks || []) { if (mk.kind !== "markers" || !["series", "means"].includes(mk.role) || this.hidden.has(mk.series)) continue; (mk.pts_mm || []).forEach((p, k) => { const d = Math.hypot(p[0] - xmm, p[1] - ymm); if (d <= 1.5 && (!best || d < best.d)) best = { d, mk, k, p }; }); }
    let text = "";
    if (best) { const s = (this.rec.series || [])[best.mk.series]; const label = s && s.label ? `${s.label}  ·  ` : ""; text = `${label}${g.x.label || "x"} = ${fmt(xs.fromMm(best.p[0]), g.x.categories)}   ${g.y.label || "y"} = ${fmt(ys.fromMm(best.p[1]), g.y.categories)}`; const row = s && s.rows && s.rows[best.k]; if (row) { const parts = String(row).split(","); if (parts.length === 5 && parts[2]) text += `   object ${parts[2]}`; } }
    else if (inside) text = `${g.x.label || "x"} = ${fmt(xs.fromMm(xmm), g.x.categories)}   ${g.y.label || "y"} = ${fmt(ys.fromMm(ymm), g.y.categories)}`;
    this.setHover(best);
    if (!text) { this.tip.style.display = "none"; return; }
    this.tip.textContent = text; this.tip.style.display = "block"; this.tip.style.left = `${e.pageX + 12}px`; this.tip.style.top = `${e.pageY + 12}px`;
  }
}
ND2V.ChartView = ChartView;

// ───────────────────────────── mounting ─────────────────────────────
ND2V.mount = function (el, doc, opts) { return new Viewer(el, doc, opts); };
ND2V.mountFigure = function (container, fig) {
  const W = fig.page.width_mm, H = fig.page.height_mm, store = new PlaneStore(480e6), viewers = {};
  const pct = (v, total) => `${(100 * v / total).toFixed(4)}%`;
  const place = (el, rect) => { const [x, y, w, hh] = rect; el.style.left = pct(x, W); el.style.top = pct(y, H); el.style.width = pct(w, W); el.style.height = pct(hh, H); };
  const groups = fig.links || [];
  // cursor groups (twins, popouts with their parent, cursor followers): one scrubs, the
  // others follow — a follower is told from a link, so it does not tell its own group back
  const onFrame = (v, f) => { for (const g of groups) if (g.includes(v.figId)) for (const other of g) if (other !== v.figId && viewers[other]) viewers[other].setFrame(f, true); };
  const sheet = container.parentElement && container.parentElement.classList.contains("nd2v-sheet") ? container.parentElement : container;
  for (const [id, view] of Object.entries(fig.views || {})) {
    const item = h("div", { class: "nd2v-fig-item" }); place(item, view.rect_mm);
    container.append(item); const v = new Viewer(item, view.doc, { compact: true, store, onFrame, floatHost: sheet, fps: view.fps }); v.figId = id; viewers[id] = v;
    if (view.letter) item.append(h("div", { class: "nd2v-letter", text: view.letter }));
  }
  const letterPx = () => { const px = container.clientWidth * ((fig.page.font_pt || 8) * 1.25 / 72 * 25.4) / W; container.querySelectorAll(".nd2v-letter").forEach(e => { e.style.fontSize = `${Math.max(9, px)}px`; }); };
  new ResizeObserver(letterPx).observe(container); letterPx();
  const tip = h("div", { class: "nd2v-tip" }); document.body.append(tip);
  const charts = {};
  for (const [id, ch] of Object.entries(fig.charts || {})) {
    if (!ch.geometry) continue;
    const el = h("div", { class: "nd2v-chart" }); place(el, ch.rect_mm); container.append(el);
    charts[id] = new ChartView(el, Object.assign({ id }, ch), fig, tip);
  }
  // the panels placed on the page: each built once for the group of items it drives
  const panels = {};
  for (const [id, pn] of Object.entries(fig.panels || {})) {
    const el = h("div", { class: `nd2v-pagepanel kind-${pn.kind}` }); place(el, pn.rect_mm);
    const group = new ViewerGroup((pn.items || []).map(i => viewers[i]));
    const title = pn.title || PANEL_NAMES[pn.kind] || pn.kind;
    const head = h("div", { class: "nd2v-pagepanel-head" }, h("span", { class: "t", text: title }), h("span", { class: "sp" }));
    const sub = group.viewers.length ? group.viewers.map(v => v.doc.title).join(" · ") : "not linked";
    head.append(h("span", { class: "sub", text: sub }));
    el.append(head);
    const body = h("div", { class: "nd2v-pagepanel-body" }); el.append(body);
    const panel = (PANELS[pn.kind] || playbackPanel)(group, { axes: pn.axes, fps: pn.fps });
    body.append(panel.el);
    container.append(el); if (panel.paint) panel.paint();
    panels[id] = { el, group, panel };
  }
  return { viewers, charts, panels };
};
})();
