// Small SVG line charts for the slides: legend, direct end labels, hover
// tooltip with a crosshair, and a table view. Colors come from CSS variables
// (--series-sme, --series-ort, --series-max) so light and dark modes swap in
// one place.

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function niceMax(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function fmt(v) {
  if (v >= 100) return Math.round(v).toLocaleString("en-US");
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

/**
 * spec = {
 *   title, xLabel, yLabel, unit,
 *   xs: [x values], xFormat: (x) => string, xLog: bool,
 *   series: [{name, color: "var(--series-sme)", values: [y or null per x]}],
 *   width, height,
 * }
 */
export function lineChart(container, spec) {
  const W = spec.width ?? 560, H = spec.height ?? 320;
  const m = { top: 28, right: 112, bottom: 44, left: 64 };
  const pw = W - m.left - m.right, ph = H - m.top - m.bottom;
  const fig = document.createElement("figure");
  fig.className = "chart";
  container.appendChild(fig);
  if (spec.title) {
    const cap = document.createElement("figcaption");
    cap.textContent = spec.title;
    fig.appendChild(cap);
  }
  // Legend (>= 2 series).
  if (spec.series.length >= 2) {
    const legend = document.createElement("div");
    legend.className = "legend";
    for (const s of spec.series) {
      const item = document.createElement("span");
      item.innerHTML = `<i style="background:${s.color}"></i>${s.name}`;
      legend.appendChild(item);
    }
    fig.appendChild(legend);
  }
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": spec.title ?? "chart" }, fig);
  const g = el("g", { transform: `translate(${m.left},${m.top})` }, svg);

  const xs = spec.xs;
  const xPos = (i) => {
    if (!spec.xLog) return (i / (xs.length - 1)) * pw;
    const lo = Math.log(xs[0]), hi = Math.log(xs[xs.length - 1]);
    return ((Math.log(xs[i]) - lo) / (hi - lo)) * pw;
  };
  const all = spec.series.flatMap((s) => s.values.filter((v) => v != null));
  const yMax = niceMax(Math.max(...all) * 1.05);
  const yPos = (v) => ph - (v / yMax) * ph;

  // Grid and y ticks.
  const step = yMax / 4;
  const decimals = step >= 10 ? 0 : step >= 1 ? (Number.isInteger(step) ? 0 : 1) : 2;
  const tickFmt = (v) => v === 0 ? "0" : v.toLocaleString("en-US",
    { maximumFractionDigits: decimals });
  for (let t = 0; t <= 4; t++) {
    const v = step * t, y = yPos(v);
    el("line", { x1: 0, x2: pw, y1: y, y2: y,
      class: t === 0 ? "axis" : "grid" }, g);
    const lab = el("text", { x: -8, y: y + 4, class: "tick", "text-anchor": "end" }, g);
    lab.textContent = tickFmt(v);
  }
  // x labels: skip one that would sit closer than 34px to the last drawn.
  let lastX = -Infinity;
  xs.forEach((x, i) => {
    if (xPos(i) - lastX < 34 && i !== xs.length - 1) return;
    if (i === xs.length - 1 && xPos(i) - lastX < 34) return;
    lastX = xPos(i);
    const lab = el("text", { x: xPos(i), y: ph + 18, class: "tick",
      "text-anchor": "middle" }, g);
    lab.textContent = spec.xFormat ? spec.xFormat(x) : String(x);
  });
  const xl = el("text", { x: pw / 2, y: ph + 38, class: "axis-title",
    "text-anchor": "middle" }, g);
  xl.textContent = spec.xLabel;
  const yl = el("text", { x: -ph / 2, y: -48, class: "axis-title",
    transform: "rotate(-90)", "text-anchor": "middle" }, g);
  yl.textContent = spec.yLabel;

  // Lines, end markers, end labels (moved apart if they would collide).
  const ends = [];
  for (const s of spec.series) {
    const pts = s.values.map((v, i) => (v == null ? null : [xPos(i), yPos(v)]));
    const d = pts.filter(Boolean).map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join("");
    el("path", { d, class: "line", style: `stroke:${s.color}` }, g);
    pts.forEach((p) => p && el("circle", { cx: p[0], cy: p[1], r: 4,
      class: "dot", style: `fill:${s.color}` }, g));
    const last = pts.filter(Boolean).pop();
    if (last) ends.push({ y: last[1], x: last[0], name: s.name });
  }
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++)
    if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
  for (const e of ends) {
    const t = el("text", { x: e.x + 8, y: e.y + 4, class: "end-label" }, g);
    t.textContent = e.name;
  }

  // Hover: nearest x column, crosshair, tooltip.
  const cross = el("line", { y1: 0, y2: ph, class: "crosshair", visibility: "hidden" }, g);
  const tip = document.createElement("div");
  tip.className = "tooltip";
  fig.appendChild(tip);
  const hit = el("rect", { x: -10, y: 0, width: pw + 20, height: ph,
    fill: "transparent" }, g);
  hit.addEventListener("mousemove", (ev) => {
    const box = svg.getBoundingClientRect();
    const sx = ((ev.clientX - box.left) / box.width) * W - m.left;
    let best = 0;
    xs.forEach((_, i) => { if (Math.abs(xPos(i) - sx) < Math.abs(xPos(best) - sx)) best = i; });
    cross.setAttribute("x1", xPos(best));
    cross.setAttribute("x2", xPos(best));
    cross.setAttribute("visibility", "visible");
    const rows = spec.series
      .map((s) => ({ s, v: s.values[best] }))
      .filter((r) => r.v != null)
      .sort((a, b) => b.v - a.v)
      .map((r) => `<div><i style="background:${r.s.color}"></i>${r.s.name}<b>${fmt(r.v)} ${spec.unit ?? ""}</b></div>`)
      .join("");
    tip.innerHTML = `<div class="tip-title">${spec.xFormat ? spec.xFormat(xs[best]) : xs[best]}</div>${rows}`;
    tip.style.display = "block";
    const px = ((xPos(best) + m.left) / W) * box.width;
    tip.style.left = `${px + 12}px`;
    tip.style.top = `${m.top}px`;
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden");
    tip.style.display = "none";
  });

  // Table view.
  const det = document.createElement("details");
  det.innerHTML = `<summary>Table</summary>`;
  const table = document.createElement("table");
  table.innerHTML = `<thead><tr><th>${spec.xLabel}</th>${spec.series
    .map((s) => `<th>${s.name}</th>`).join("")}</tr></thead><tbody>${xs
    .map((x, i) => `<tr><td>${spec.xFormat ? spec.xFormat(x) : x}</td>${spec.series
      .map((s) => `<td>${s.values[i] == null ? "–" : fmt(s.values[i])}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  det.appendChild(table);
  fig.appendChild(det);
}
