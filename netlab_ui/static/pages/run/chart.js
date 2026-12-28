import { notRecorded } from "../../metrics/text.js";
import { element, svgElement } from "../../dom.js";
import { axisPercent, runClock, tooltipQuantityText } from "../../quantity.js";
import { tip } from "../../frame/tips.js";

import { ticks } from "../../metrics/values.js";
import { causeName } from "../case/timeline.js";
import { text } from "./text.js";

export function timeOnAxis({ covered, start, end, chart, instant, events, tracks, work, stable_from: stableFrom }, most) {
  const [first, last] = covered;
  const clock = runClock({ approx: last.approx - first.approx, unit: first.unit }, [
    ...covered, start, end, instant?.at, ...instant?.span ?? [], instant?.span_loss?.peak_at,
    stableFrom, work.finish?.deadline,
    ...chart.positions.map(point => point.at),
    ...events.ended.map(event => event.at),
    ...events.rows.flatMap(row => [row.start, row.end, ...row.events.map(event => event.at)]),
    ...tracks.flatMap(track => track.bars.flatMap(bar => [bar.start, bar.stop])),
  ].filter(Boolean), [...events.rows.map(row => row.start), ...events.ended.map(event => event.at)]);
  const points = [
    [start.approx, 0], ...chart.axis_breaks.map(({ at, position }) => [at.approx, position.approx]), [end.approx, 1],
  ];
  const global = clock.ticks(start.approx, end.approx, most);
  const local = points.slice(1).flatMap(([end, right], index) => {
    const [start, left] = points[index], count = Math.floor(most * (right - left));
    return count && points.length > 2 ? clock.ticks(start, end, count) : [];
  });
  const unique = new Map([...global, ...local].map(mark => [mark.at, mark]));
  const marks = [...unique.values()].sort((a, b) => a.at - b.at).map(mark => {
    const index = points.findIndex(([at]) => at >= mark.at);
    if (index === 0) return { ...mark, position: 0 };
    if (index < 0) return { ...mark, position: 1 };
    const [from, left] = points[index - 1], [to, right] = points[index];
    return { ...mark, position: left + (mark.at - from) / (to - from) * (right - left) };
  }).filter(({ position }) => !chart.quiet.some(([left, right]) => left.approx < position && position < right.approx));
  return { ...clock, marks };
}

export function lossChart({ chart, instant, traffic_saved: saved, variant }, zoom, choose, axis, signal) {
  const { sample_shares: samples, peak_share: peak, cuts, causes, positions, quiet, deadline } = chart;
  const width = samples.length, height = 100;
  const marks = saved ? ticks(peak.approx || 0.001, variant === "schedule" ? 3 : 4).filter(one => one <= 1) : [];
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
  const drawn = Object.entries(paths).filter(([, path]) => path.length);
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
    "aria-valuetext": instant ? axis.text(instant.at) : text.whole,
  }, svgElement("title", { id: "run-chart-help" }, help), ...marks.map(mark => svgElement("line", {
    x1: 0, x2: width, y1: height * (1 - mark / ceiling), y2: height * (1 - mark / ceiling), class: "run-grid",
  })), ...drawn.map(([cause, path]) => svgElement("path", {
    "data-cause": cause, d: path.join(" "),
  })), ...selected && variant !== "schedule" ? [svgElement("rect", { x: selected[0] * width, y: 0, width: (selected[1] - selected[0]) * width,
    height, class: "run-selection" })] : [], drag, ...instant ? [line(at, "run-cursor")] : [],
  ...deadline && variant !== "schedule" ? [line(deadline.approx * width, "run-deadline")] : []);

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

  const mark = (label, position, axis, className, title) => {
    const node = element("span", { class: className, title }, label);
    node.style[axis] = `${100 * position}%`;
    return node;
  };
  const timeTicks = axis.marks.map(one => mark(one.at === 0 ? "0" : one.text, one.position, "left",
    `run-tick${one.position === 0 ? " run-tick-start" : one.position === 1 ? " run-tick-end" : ""}`));
  const timeAxis = element("div", { class: "run-x-axis" }, ...timeTicks,
    ...quiet.map(([from, to]) => mark("//", (from.approx + to.approx) / 2, "left", "run-quiet", text.quiet)));
  if (timeTicks.length > 2) {
    const observer = new ResizeObserver(() => {
      const bounds = timeTicks.map(tick => tick.getBoundingClientRect());
      const end = bounds.at(-1).left;
      let previous = bounds[0].right;
      const candidates = bounds.slice(1, -1).map(({ left, right }, index) => ({ left, right, tick: timeTicks[index + 1] }));
      candidates.sort((a, b) => a.right - b.right);
      for (const { left, right, tick } of candidates) {
        const fits = left >= previous + 8 && right + 8 <= end;
        tick.style.visibility = fits ? "" : "hidden";
        if (fits) previous = right;
      }
    });
    observer.observe(timeAxis);
    signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  }
  return element("figure", { class: `run-chart${saved ? "" : " no-traffic"}` },
    saved ? element("span", { class: "run-axis-title", "aria-hidden": "true" }, text.share)
      : element("p", { class: "note", id: "run-no-traffic" }, tip(element("span", {}, notRecorded), text.noTrafficHelp)),
    element("div", { class: "run-plot" }, saved ? element("div", { class: "run-y-axis", "aria-hidden": "true" },
      ...marks.map(value => mark(axisPercent(value), 1 - value / ceiling, "top"))) : "", plot),
    element("div", { class: "run-time-unit" },
      element("span", { class: "run-axis-title" }, text.withUnit(text.time, axis.unit)), timeAxis));
}

export function lossLegend(chart, showVolume, downtime = false) {
  const causes = chart.causes.filter(({ volume }) => volume.approx > 0);
  if (!causes.length && !downtime) return "";
  return element("p", { class: "key run-loss-key" },
    ...causes.map(({ cause, volume }) => element("span", { title: tooltipQuantityText(volume) },
      element("i", { "data-cause": cause, "aria-hidden": "true" }), `${causeName(cause)} ${showVolume(volume)}`)),
    downtime ? element("span", {}, element("i", { "data-kind": "downtime", "aria-hidden": "true" }), text.down) : "");
}
