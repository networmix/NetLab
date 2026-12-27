import { element, exactText, svgElement } from "../../../dom.js";
import { quantityText, timeText, timeTexts } from "../../../quantity.js";
import { text } from "./text.js";

const loss = quantity => quantityText(quantity, "number", true);

export function lossChart({ chart, start, end, instant }, zoom) {
  const { samples, peak, cuts, causes } = chart, width = samples.length, height = 100;
  const paths = Object.fromEntries(causes.map(({ cause }) => [cause, []]));
  if (peak.approx > 0) samples.forEach((sample, index) => {
    let bottom = height;
    for (const [cause, path] of Object.entries(paths)) {
      const amount = height * (sample?.[cause]?.approx ?? 0) / peak.approx;
      if (amount > 0) path.push(`M${index},${bottom}v${-amount}h1v${amount}z`);
      bottom -= amount;
    }
  });
  const drag = svgElement("rect", { y: 0, height, class: "run-selection" });
  const at = instant && instant.position.approx * width;
  const plot = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", role: "img",
    "aria-label": text.causes, "aria-describedby": instant ? "run-chart-help run-chart-at" : "run-chart-help",
  }, ...Object.entries(paths).map(([cause, path]) => svgElement("path", {
    "data-cause": cause, d: path.join(" "),
  })), drag, ...instant ? [svgElement("line", { x1: at, x2: at, y1: 0, y2: height, class: "run-cursor" })] : []);
  let origin = null;
  const position = event => {
    const box = plot.getBoundingClientRect();
    return Math.max(0, Math.min(width, width * (event.clientX - box.left) / box.width));
  };
  plot.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary) return;
    origin = position(event);
    plot.setPointerCapture(event.pointerId);
  });
  plot.addEventListener("pointermove", event => {
    if (origin === null) return;
    const at = position(event);
    drag.setAttribute("x", String(Math.min(at, origin)));
    drag.setAttribute("width", String(Math.abs(at - origin)));
  });
  const clear = () => { origin = null; drag.setAttribute("width", "0"); };
  plot.addEventListener("pointerup", event => {
    if (origin === null) return;
    const at = position(event);
    if (Math.abs(at - origin) >= 3) zoom(cuts[Math.floor(Math.min(at, origin))], cuts[Math.ceil(Math.max(at, origin))]);
    clear();
  });
  plot.addEventListener("lostpointercapture", clear);
  const [first, last] = timeTexts([start, end]);
  return element("figure", { class: "run-chart" },
    element("figcaption", {}, element("h2", {}, text.causes), element("small", {}, `${text.peak} ${loss(peak)}`),
      instant ? element("small", { id: "run-chart-at", class: "run-at", title: exactText(instant.at) }, text.at(timeText(instant.at))) : ""),
    plot, element("div", { class: "run-axis" }, element("span", {}, first), element("span", {}, last)),
    element("small", { id: "run-chart-help" }, text.drag),
    element("ul", { class: "run-legend" }, ...causes.map(({ cause, volume }) => element("li", {},
      element("i", { "data-cause": cause, "aria-hidden": "true" }), `${text.cause[cause] ?? cause} ${loss(volume)}`))));
}
