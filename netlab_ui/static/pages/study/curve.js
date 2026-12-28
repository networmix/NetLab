// How much bandwidth is left in at least a given share of the cases. The answer has the curve as steps, and the drawing
// keeps them: a value holds up to the share where the next one begins.
import { svgElement as svg } from "../../dom.js";
import { element } from "../../frame/controls.js";
import { quantityReadingText, quantityReadingTexts } from "../../quantity.js";
import { hue } from "./names.js";
import { text } from "./text.js";

const high = 264, right = 12, top = 12, base = top + high;
/** A round share on an axis. */
export const percent = (share, digits = 6) => `${Number((100 * share).toPrecision(digits))}%`;
const nines = share => -Math.log10(1 - share);

const holds = (step, share) => step[0] >= share - 1e-12;
/** The step [cases, low, median, high] that holds at a share of the cases. */
export const stepAt = (steps, share) => steps.find(step => holds(step, share)) ?? steps.at(-1);

/** Round marks between two values. */
function marks(low, upper) {
  const magnitude = Math.max(Math.abs(low), Math.abs(upper));
  const span = upper - low || Math.max(1, magnitude / 10);
  const size = 10 ** Math.floor(Math.log10(span / 4));
  const step = Math.max(Number.MIN_VALUE, magnitude * Number.EPSILON,
    [1, 2, 2.5, 5, 10].map(one => one * size).find(one => span / one <= 5) ?? 0);
  const from = Math.floor(low / step + 1e-9);
  return [...new Set(Array.from({ length: Math.max(2, Math.ceil(upper / step - 1e-9) - from + 1) }, (_, i) => (from + i) * step))];
}

export function tickLabels(values, format) {
  for (let digits = 6; digits <= 17; digits += 1) {
    const labels = values.map(value => format(value, digits));
    if (new Set(labels).size === values.length) return labels;
  }
  return values.map(value => String(value));
}

function axisWidth(labels) {
  const measure = document.createElement("canvas").getContext?.("2d");
  if (!measure) return 48;
  const style = getComputedStyle(document.documentElement);
  measure.font = `${style.getPropertyValue("--text-small").trim()} ${style.fontFamily}`;
  return Math.max(48, 12 + Math.ceil(Math.max(...labels.map(label => measure.measureText(label).width))));
}

/**
 * Curves are { name, at (the place of the variant), steps, chosen, other, shared }. One that is `shared` stands beside
 * several variants, so it has the color of none. `levels` are the shares that the report
 * names, `number` writes a value and `tick` a round one, and `limit` is a value with a line of its own. `thin` are the
 * curves { at, steps } of single seeds.
 */
export function curves(lines, levels, width, { title = text.curve.title, number = null, tick = percent, limit = null, thin = [] } = {}) {
  const known = lines.filter(line => line.steps.length);
  // The scale begins where the first curve falls, and each nine has the same room.
  const full = Math.min(...known.map(({ steps }) => { const at = steps.findIndex(step => Math.abs(step[1] - steps[0][1]) > 1e-9); return at > 0 ? steps[at - 1][0] : at < 0 ? 0.95 : 0; }));
  const start = [0.95, 0.9, 0.8, 0.5, 0].find(share => share <= full + 1e-9) ?? 0, end = Math.max(0.999, ...levels.filter(level => level < 1));
  const values = [...known, ...thin].flatMap(({ steps }) => steps.filter((step, i) => step[0] >= start && !(i && holds(steps[i - 1], end))).flatMap(step => step.slice(1))).concat(limit ?? []);
  const scale = marks(Math.min(...values), Math.max(...values)), y = value => base - (value - scale[0]) / (scale.at(-1) - scale[0]) * high;
  const labels = tickLabels(scale, tick), left = axisWidth(labels), inner = width - left - right;
  const x = share => left + (nines(Math.min(end, Math.max(start, share))) - nines(start)) / (nines(end) - nines(start)) * inner;
  const path = (steps, column) => steps.reduce((made, step, i) => {
    const from = i ? steps[i - 1][0] : 0;
    // The curve ends with the value at the right edge. A step that begins there belongs to more cases.
    if (step[0] < start || i && holds(steps[i - 1], end)) return made;
    return [...made, `${x(from).toFixed(1)} ${y(step[column]).toFixed(1)}`, `${x(step[0]).toFixed(1)} ${y(step[column]).toFixed(1)}`];
  }, []);
  const words = text.curve;
  const root = svg("svg", { class: "curves", viewBox: `0 0 ${width} ${base + 44}`, width, height: base + 44, role: "img", "aria-label": `${title}, ${known.map(one => one.name).join(", ")}` });
  for (const [i, mark] of scale.entries()) root.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: y(mark), y2: y(mark) }), svg("text", { class: "axis", x: left - 8, y: y(mark) + 4 }, labels[i]));
  let last = -Infinity;
  const shares = [...new Set([start, 0.5, 0.9, 0.95, 0.99, 0.999, end])].filter(one => one >= start && one <= end).sort((a, b) => a - b);
  const shareLabels = tickLabels(shares, percent);
  for (const [i, share] of shares.entries()) {
    root.append(svg("line", { class: "grid", x1: x(share), x2: x(share), y1: top, y2: base }));
    if (x(share) - last < 40) continue;
    last = x(share);
    root.append(svg("text", { class: `under ${share === start ? "first" : share === end ? "last" : ""}`, x: x(share), y: base + 18 }, shareLabels[i]));
  }
  root.append(svg("text", { class: "under", x: left + inner / 2, y: base + 38 }, words.cases));
  for (const line of thin) if (line.steps.length) root.append(svg("path", { class: "curve thin", stroke: hue(line.at), d: `M${path(line.steps, 2).join("L")}` }));
  for (const line of known.filter(one => one.chosen && !one.other)) root.append(svg("path", { class: "band", fill: hue(line.at), d: `M${path(line.steps, 3).join("L")}L${path(line.steps, 1).reverse().join("L")}Z` }));
  // Curves that lie on each other are drawn one inside the other, so that every color is seen.
  const order = known.filter(one => !one.other).sort((a, b) => Boolean(a.chosen) - Boolean(b.chosen)), alike = (a, b) => a.steps.filter(([cases,, median]) => Math.abs(median - stepAt(b.steps, cases)[2]) < 0.005 * (scale.at(-1) - scale[0])).length > a.steps.length / 2;
  for (const line of known.filter(one => one.other)) root.append(svg("path", { class: `curve other${line.shared ? " shared" : ""}`, stroke: line.shared ? null : hue(line.at), d: `M${path(line.steps, 2).join("L")}` }));
  for (const [i, line] of order.entries()) root.append(svg("path", { class: "curve", stroke: hue(line.at), "stroke-width": (line.baseline ? 3 : 2) + 3 * order.slice(i + 1).filter(one => alike(line, one)).length, d: `M${path(line.steps, 2).join("L")}` }));
  if (limit !== null) root.append(svg("line", { class: "limit", x1: left, x2: width - right, y1: y(limit), y2: y(limit) }));

  const cross = svg("line", { class: "ruler", y1: top, y2: base, visibility: "hidden" }), box = element("div", { class: "reading", hidden: "" }), host = element("div", { class: "chart" }, root, box);
  root.append(cross);
  const show = event => {
    const at = Math.max(left, Math.min(width - right, event.clientX - root.getBoundingClientRect().left)), share = 1 - 10 ** -(nines(start) + (at - left) / inner * (nines(end) - nines(start)));
    for (const [name, value] of [["x1", at], ["x2", at], ["visibility", "visible"]]) cross.setAttribute(name, value);
    const values = known.map(line => stepAt(line.steps, share)[2]);
    const shown = number ? values.map(value => number(Number(value.toPrecision(4)))) : quantityReadingTexts(values.map(value => ({ value })), { display: "percent" });
    box.replaceChildren(element("strong", {}, words.at(quantityReadingText({ value: share, bound: "at_least" }, { display: "percent" }))), ...known.map((line, i) => element("span", {}, `${line.other ? words.other(line.name) : line.name} `, element("b", {}, shown[i]))));
    box.hidden = false;
    box.style.left = `${at > width / 2 ? Math.max(0, at - box.offsetWidth - 12) : at + 12}px`;
  };
  const hide = () => { cross.setAttribute("visibility", "hidden"); box.hidden = true; };
  root.addEventListener("pointermove", show);
  root.addEventListener("pointerdown", show);
  root.addEventListener("pointerleave", hide);
  return host;
}
