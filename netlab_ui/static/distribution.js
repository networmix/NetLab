// The step curves of one metric over the draws, and the limit the person moves along them.
import { element, svgElement } from "./dom.js";
import { exactDecimal, unitText } from "./quantity.js";

const width = 640;
const height = 330;
const frame = { left: 48, right: 22, top: 14, bottom: 40 };

// The largest of 1, 2 and 5 times a power of ten that is not above the value.
export function niceStep(value) {
  const power = 10 ** Math.floor(Math.log10(value));
  const lead = value / power;
  return (lead >= 5 ? 5 : lead >= 2 ? 2 : 1) * power;
}

// The height of a curve at x. A curve of "at or above" counts a draw equal to x, a curve of "above" does not.
export function shareAt({ points, total_weight: total, measured_weight: measured }, curve, x) {
  if (!total.approx) return 0;
  let weight;
  if (curve === "above") {
    const passed = points.findLast(point => point.value.approx <= x);
    weight = passed ? passed.above.approx : measured.approx;
  } else {
    weight = points.find(point => point.value.approx >= x)?.at_or_above.approx ?? 0;
  }
  return weight / total.approx;
}

export function curveDomain(series, display, limit) {
  const values = series.flatMap(item => item.points.length
    ? [item.points[0].value.approx, item.points.at(-1).value.approx] : []);
  if (limit !== undefined) values.push(limit);
  if (display === "percent") values.push(1);
  if (!values.length) return null;
  let low = Math.min(...values);
  let high = Math.max(...values);
  if (low === high) {
    low -= Math.abs(low) / 10 || 1;
    if (display !== "percent") high += Math.abs(high) / 10 || 1;
  }
  const tick = niceStep((high - low) / 4);
  return { low: Math.floor(low / tick + 1e-9) * tick, high: Math.ceil(high / tick - 1e-9) * tick, tick,
    step: niceStep((high - low) / 60) };
}

const decimals = step => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));

// The exact value of a limit typed in the shown form: percent for a share, otherwise the metric's own unit.
export function typedLimit(text, display) {
  const exact = exactDecimal(text.replace(/[%×]\s*$/, ""));
  return exact && display === "percent" ? `${exact}00` : exact;
}

export function limitText(value, display) {
  return String(Number((display === "percent" ? 100 * value : value).toPrecision(10)));
}

// series: the curves to draw, each with a tone (baseline, selected, other) and thin for one seed.
// onLimit receives the exact limit, or null when the person removes it.
export function distributionChart({ distribution, series, limit, onLimit }) {
  const { display, curve, unit, label } = distribution;
  const domain = curveDomain(series, display, limit);
  if (!domain) return element("p", { class: "screen-note" }, "No draw has this reading.");
  const { low, high, tick, step } = domain;
  const x = value => frame.left + (value - low) / (high - low) * (width - frame.left - frame.right);
  const floor = Math.min(...series.map(item => shareAt(item, curve, curve === "above" ? high : Math.min(high, item.points.at(-1)?.value.approx ?? high))));
  const bottom = Math.min(0.9, Math.floor(floor * 10) / 10);
  const y = share => frame.top + (1 - share) / (1 - bottom) * (height - frame.top - frame.bottom);
  const show = value => `${limitText(value, display)}${{ percent: "%", ratio: "×" }[display] ?? ""}`;
  const text = (attributes, content) => svgElement("text", attributes, content);

  const shapes = [];
  const rise = bottom >= 0.5 ? 0.1 : 0.2;
  for (let share = 1; share >= bottom - 1e-9; share -= rise) {
    shapes.push(svgElement("path", { class: "curve-grid", d: `M${frame.left},${y(share)}H${width - frame.right}` }),
      text({ x: frame.left - 8, y: y(share) + 4, "text-anchor": "end" }, `${Math.round(100 * share)}%`));
  }
  for (let index = 0; low + index * tick <= high + tick / 1e6; index += 1) {
    const value = low + index * tick;
    shapes.push(text({ x: x(value), y: height - frame.bottom + 18, "text-anchor": "middle" }, show(value)));
  }
  shapes.push(text({ x: (frame.left + width - frame.right) / 2, y: height - 4, "text-anchor": "middle" },
    unit ? `${label}, ${unitText(unit)}` : label));

  function path(item) {
    let line = `M${x(low)},${y(shareAt(item, curve, low - 1))}`;
    item.points.forEach((point, index) => {
      line += `H${x(point.value.approx).toFixed(1)}`;
      const next = curve === "above" ? point.above : item.points[index + 1]?.at_or_above;
      if (next) line += `V${y(next.approx / item.total_weight.approx).toFixed(1)}`;
    });
    // Past the last value a curve of "above" stays where it is; one of "at or above" has nothing left to count.
    return curve === "above" ? `${line}H${x(high)}` : line;
  }
  const order = item => ["other", "baseline", "selected"].indexOf(item.tone) + (item.thin ? 0 : 0.5);
  for (const item of [...series].filter(item => item.total_weight.approx).sort((a, b) => order(a) - order(b))) {
    shapes.push(svgElement("path", { class: "curve-line", "data-tone": item.tone, "data-thin": item.thin ? "" : null, d: path(item) }));
  }

  const marker = svgElement("g", { class: "curve-limit" });
  const figure = svgElement("svg", { class: "curve", viewBox: `0 0 ${width} ${height}`, "data-focus": "limit",
    tabindex: "0", role: "slider", "aria-label": `Limit on ${label}`, "aria-valuemin": low, "aria-valuemax": high },
  ...shapes, marker);
  let current = limit;

  function place(value) {
    current = value;
    figure.setAttribute("aria-valuenow", value ?? low);
    figure.setAttribute("aria-valuetext", value === undefined ? "No limit" : show(value));
    marker.replaceChildren();
    if (value === undefined) return;
    marker.append(svgElement("path", { d: `M${x(value)},${frame.top}V${height - frame.bottom}` }));
    for (const item of series) {
      if (item.thin || item.tone === "other") continue;
      marker.append(svgElement("circle", { "data-tone": item.tone, cx: x(value), cy: y(shareAt(item, curve, value)), r: 5 }));
    }
  }
  const snap = value => Number(Math.min(high, Math.max(low, Math.round(value / step) * step)).toFixed(decimals(step)));
  const commit = () => { if (current !== limit) onLimit(exactDecimal(current.toFixed(decimals(step)))); };
  const pick = event => {
    const box = figure.getBoundingClientRect();
    const at = (event.clientX - box.left) / box.width * width;
    place(snap(low + (at - frame.left) / (width - frame.left - frame.right) * (high - low)));
  };
  figure.addEventListener("pointerdown", event => {
    figure.setPointerCapture(event.pointerId);
    pick(event);
    figure.addEventListener("pointermove", pick);
  });
  figure.addEventListener("lostpointercapture", () => {
    figure.removeEventListener("pointermove", pick);
    commit();
  });
  let settled;
  figure.addEventListener("keydown", event => {
    const from = current ?? (curve === "above" ? high : low);
    const target = { ArrowLeft: from - step, ArrowDown: from - step, ArrowRight: from + step, ArrowUp: from + step,
      PageDown: from - 10 * step, PageUp: from + 10 * step, Home: low, End: high }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    place(snap(target));
    window.clearTimeout(settled);
    settled = window.setTimeout(commit, 250);
  });
  place(limit);
  return figure;
}
