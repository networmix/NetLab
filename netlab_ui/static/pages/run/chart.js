import { element, exactText, svgElement } from "../../dom.js";
import { isLong, timeText, timeTexts } from "../../quantity.js";
import { ticks } from "../../metrics/values.js";
import { text } from "./text.js";

const percent = share => `${Number((share * 100).toPrecision(3))}%`;
const clockSeconds = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

export function timeOnAxis({ ticks }) {
  const first = ticks[0]?.at, last = ticks.at(-1)?.at;
  const seconds = first?.unit === "ms" && last.approx - first.approx >= 10000 && !isLong(last);
  const quantity = tick => {
    if (!seconds) return tick;
    const [n, d = "1"] = tick.exact.split("/");
    return { ...tick, exact: `${n}/${1000n * BigInt(d)}`, approx: tick.approx / 1000, unit: "s" };
  };
  return {
    ticks: timeTexts(ticks.map(one => quantity(one.at))),
    clock(at) {
      if (at.approx === 0) return "0";
      if (last && isLong(last)) {
        const total = Math.floor(at.approx / (at.unit === "ms" ? 1000 : 1));
        const days = Math.floor(total / 86400);
        const clock = new Date(total % 86400 * 1000).toISOString().slice(11, 19);
        return days ? `${days} d ${clock}` : clock;
      }
      const shown = quantity(at);
      return shown.unit === "s" ? `${clockSeconds.format(shown.approx)} s` : timeText(shown);
    },
  };
}

export function lossChart({ chart, instant, traffic_saved: saved, variant, work }, zoom, choose, axis, showVolume) {
  const { sample_shares: samples, peak_share: peak, cuts, causes, positions, quiet, deadline } = chart;
  const width = samples.length, height = 100;
  const marks = saved ? ticks(peak.approx || 0.001, 4).filter(one => one <= 1) : [];
  const ceiling = Math.max(peak.approx, marks.at(-1) ?? 0);
  const paths = Object.fromEntries(causes.map(({ cause }) => [cause, []]));
  if (saved && peak.approx > 0) samples.forEach((sample, index) => {
    let bottom = height;
    for (const [cause, path] of Object.entries(paths)) {
      const amount = height * (sample?.[cause]?.approx ?? 0) / ceiling;
      if (amount > 0) path.push(`M${index},${bottom}v${-amount}h1v${amount}z`);
      bottom -= amount;
    }
  });
  const drag = svgElement("rect", { y: 0, height, class: "run-selection" });
  const at = instant && instant.position.approx * width;
  const selected = instant?.span_positions?.map(position => position.approx);
  const line = (x, className) => svgElement("line", { x1: x, x2: x, y1: 0, y2: height, class: className });
  const help = variant === "schedule" ? text.chooseTime : text.drag;
  const plot = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", role: "slider", tabindex: "0",
    "aria-label": text.chart, "aria-describedby": saved ? "run-chart-help" : "run-chart-help run-no-traffic",
    "aria-valuemin": 0, "aria-valuemax": Math.max(1, positions.length - 1),
    "aria-valuenow": Math.max(0, positions.findIndex(one => one.at.exact === instant?.at.exact)),
    "aria-valuetext": instant ? exactText(instant.at) : text.whole,
  }, svgElement("title", { id: "run-chart-help" }, help), ...marks.map(mark => svgElement("line", {
    x1: 0, x2: width, y1: height * (1 - mark / ceiling), y2: height * (1 - mark / ceiling), class: "run-grid",
  })), ...Object.entries(paths).map(([cause, path]) => svgElement("path", {
    "data-cause": cause, d: path.join(" "),
  })), ...selected ? [svgElement("rect", { x: selected[0] * width, y: 0, width: (selected[1] - selected[0]) * width,
    height, class: "run-selection" })] : [], drag, ...instant ? [line(at, "run-cursor")] : [],
  ...deadline ? [line(deadline.approx * width, "run-deadline")] : []);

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
    else if (variant === "schedule") choose(cuts[Math.floor(at)]);
    clear();
  });
  plot.addEventListener("lostpointercapture", clear);
  plot.addEventListener("keydown", event => {
    const here = instant?.position.approx ?? -1;
    const next = event.key === "ArrowRight" ? positions.find(one => one.position.approx > here)
      : event.key === "ArrowLeft" ? positions.findLast(one => one.position.approx < here)
      : event.key === "Home" ? positions[0] : event.key === "End" ? positions.at(-1) : null;
    if (next) { event.preventDefault(); choose(next.at.exact, true); }
  });

  const labels = axis.ticks;
  const mark = (label, position, axis, className, title) => {
    const node = element("span", { class: className, title }, label);
    node.style[axis] = `${100 * position}%`;
    return node;
  };
  return element("figure", { class: `run-chart${saved ? "" : " no-traffic"}` },
    saved ? element("span", { class: "run-axis-title", "aria-hidden": "true" }, text.share)
      : element("p", { class: "note", id: "run-no-traffic" }, text.noTraffic),
    element("div", { class: "run-plot" }, saved ? element("div", { class: "run-y-axis", "aria-hidden": "true" },
      ...marks.map(value => mark(percent(value), 1 - value / ceiling, "top"))) : "", plot),
    element("div", { class: "run-x-axis" },
      ...chart.ticks.map((one, index) => mark(one.at.approx === 0 ? "0" : labels[index], one.position.approx, "left",
        `run-tick${index === chart.ticks.length - 1 ? " run-tick-end" : ""}`, exactText(one.at))),
      ...quiet.map(([from, to]) => mark("//", (from.approx + to.approx) / 2, "left", "run-quiet", text.quiet))),
    work.finish && deadline ? element("small", { class: "run-finish", title: exactText(work.finish.deadline) }, `${text.by} ${timeTexts([work.finish.deadline])[0]}`) : "",
    variant === "schedule" ? lossLegend(chart, showVolume) : "");
}

export function lossLegend(chart, showVolume, downtime = false) {
  const { causes } = chart;
  if (!causes.length && !downtime) return "";
  return element("ul", { class: "run-legend" },
    ...causes.map(({ cause, volume }) => element("li", { title: exactText(volume) },
      element("i", { "data-cause": cause, "aria-hidden": "true" }), `${text.cause[cause] ?? cause} ${showVolume(volume)}`)),
    downtime ? element("li", {}, element("i", { "data-kind": "downtime", "aria-hidden": "true" }), text.down) : "");
}
