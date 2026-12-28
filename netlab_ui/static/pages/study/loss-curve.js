import { element, exactText, svgElement as svg } from "../../dom.js";
import { numberFormat, quantityReadingTexts, quantityText, readableReadingFormatter, unitText } from "../../quantity.js";
import { tickLabels } from "./curve.js";
import { hue } from "./names.js";
import { text } from "./text.js";

const words = text.lossCurve;

function exactOrder(a, b) {
  const [an, ad] = a.exact.split("/").map(BigInt), [bn, bd] = b.exact.split("/").map(BigInt);
  const difference = an * bd - bn * ad;
  return difference > 0n ? 1 : difference < 0n ? -1 : 0;
}

function atVolume(points, volume) {
  let low = 0, high = points.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (exactOrder(points[mid].value, volume) <= 0) low = mid + 1;
    else high = mid;
  }
  return points[low - 1];
}

/** Each variant has its own area on the same pair of axes. */
export function lossCurves(lines, seeds, width, limit) {
  const amounts = new Map(lines.flatMap(line => line.points.map(({ value }) => [value.exact, value])));
  const volumes = [...amounts.values()].sort(exactOrder);
  const format = readableReadingFormatter([...volumes, ...seeds.flatMap(line => line.points.map(point => point.value))]);
  const key = side => element("span", {}, element("i", { class: `loss-key ${side}`, "aria-hidden": "true" }), words[side]);
  return element("div", {},
    element("p", { class: "keys loss-keys" }, key("lower"), key("upper"), seeds.length ? element("span", {}, words.seeds) : ""),
    ...lines.map(line => element("section", { "aria-label": line.name },
      lines.length > 1 ? element("h3", {}, line.name) : "",
      lossCurve(line, seeds.filter(seed => seed.at === line.at), volumes, width, limit, format))));
}

/** Step bounds on the share of cases at or below a lost volume. */
function lossCurve(pooled, seeds, volumes, width, limit, format) {
  const unit = volumes[0].unit;
  const converted = approx => format.convert({ value: { approx, unit } }).value;
  const shownUnit = unitText(converted(0).unit);
  const last = volumes.at(-1).approx || 1, end = last * 1.08;
  const left = 64, right = 18, top = 14, bottom = 216, inner = width - left - right;
  const x = value => left + value / end * inner, y = share => bottom - share * (bottom - top);
  const chart = svg("svg", { class: "curves loss-bounds", viewBox: `0 0 ${width} ${bottom + 44}`,
    width, height: bottom + 44, role: "img", tabindex: 0, "aria-label": `${pooled.name} · ${words.chart(shownUnit)}` });
  for (const share of [0, .25, .5, .75, 1]) chart.append(
    svg("line", { class: "grid", x1: left, x2: width - right, y1: y(share), y2: y(share) }),
    svg("text", { class: "axis", x: left - 7, y: y(share) + 4 }, `${share * 100}%`));
  chart.append(svg("text", { transform: `translate(13 ${y(.5)}) rotate(-90)` }, text.curve.cases));
  const ticks = Array.from({ length: 5 }, (_, i) => last * i / 4);
  const labels = tickLabels(ticks, (value, digits) => numberFormat({ maximumSignificantDigits: digits })(converted(value).approx));
  ticks.forEach((value, i) => chart.append(svg("text", { x: x(value), y: bottom + 18 }, labels[i])));
  chart.append(svg("text", { x: left + inner / 2, y: bottom + 39 }, words.volume(shownUnit)));

  const path = (points, side) => points.flatMap((point, i) => [
    ...i ? [[x(point.value.approx), y(points[i - 1][side].approx)]] : [],
    [x(point.value.approx), y(point[side].approx)],
  ]).concat([[x(end), y(points.at(-1)[side].approx)]]);
  const coordinates = points => points.map(([left, top]) => `${left} ${top}`).join("L");
  for (const line of [...seeds, pooled]) {
    const stroke = hue(line.at), low = path(line.points, "lower");
    if (line.points.some(point => point.lower.exact !== point.upper.exact)) {
      const high = path(line.points, "upper");
      if (!line.thin) chart.append(svg("path", { class: "band", fill: stroke,
        d: `M${coordinates(low)}L${coordinates(high.toReversed())}Z` }));
      chart.append(svg("path", { class: `curve upper${line.thin ? " thin" : ""}`, stroke, "stroke-dasharray": "4 3", d: `M${coordinates(high)}` }));
    }
    chart.append(svg("path", { class: `curve lower${line.thin ? " thin" : ""}`, stroke, "stroke-width": 2, d: `M${coordinates(low)}` }));
  }
  if (limit != null && limit >= 0) chart.append(svg("line", { class: "limit", x1: x(limit), x2: x(limit), y1: top, y2: bottom }));

  const ruler = svg("line", { class: "ruler", y1: top, y2: bottom, visibility: "hidden" });
  const box = element("div", { class: "reading", hidden: "" });
  chart.append(ruler);
  let selected = 0;
  function show(index) {
    selected = index;
    const volume = volumes[index], position = x(volume.approx);
    ruler.setAttribute("x1", position);
    ruler.setAttribute("x2", position);
    ruler.setAttribute("visibility", "visible");
    const { lower, upper } = atVolume(pooled.points, volume);
    const share = lower.exact === upper.exact ? quantityText(lower, "percent") : words.range(...quantityReadingTexts([
      { value: lower, bound: "at_least" }, { value: upper, bound: "at_most" },
    ], { display: "percent" }));
    const [label] = format([{ value: volume }]);
    box.replaceChildren(element("strong", {}, words.at(label)), element("span", {}, exactText(volume)),
      element("span", {}, `${pooled.name} ${share}`));
    box.hidden = false;
    box.style.left = `${Math.max(0, Math.min(position + 10, width - box.offsetWidth))}px`;
  }
  function point(event) {
    const rect = chart.getBoundingClientRect(), at = (event.clientX - rect.left) * width / rect.width;
    let low = 0, high = volumes.length - 1;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (at <= (x(volumes[mid].approx) + x(volumes[mid + 1].approx)) / 2) high = mid;
      else low = mid + 1;
    }
    show(low);
  }
  function hide() {
    ruler.setAttribute("visibility", "hidden");
    box.hidden = true;
  }
  chart.addEventListener("pointermove", point);
  chart.addEventListener("pointerdown", point);
  chart.addEventListener("pointerleave", hide);
  chart.addEventListener("focus", () => show(selected));
  chart.addEventListener("blur", hide);
  chart.addEventListener("keydown", event => {
    const next = { ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: volumes.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    show(Math.max(0, Math.min(volumes.length - 1, next)));
  });
  return element("div", { class: "chart" }, chart, box);
}

/** Export the same right-continuous bounds and case weights as the chart. */
export function saveLossCurve(record, selection, lines) {
  const rows = [["record", "question", "failure_set", "axis", "variant", "seed", "selected_coordinates", "weight_kind",
    "case_weight_excluding_no_traffic_exact", "measured_case_weight_exact", "volume_unit", "loss_at_most_exact",
    "share_at_most_lower_exact", "share_at_most_upper_exact"]];
  const coordinates = JSON.stringify(selection.coordinate_values ?? selection.coordinates ?? {});
  for (const { name, series, seed, points } of lines) {
    const selectedSeed = seed ?? selection.seed_keys?.map(key => JSON.parse(key)).join(", ") ?? selection.seeds?.join(", ");
    for (const { value, lower, upper } of points) rows.push([record, selection.question, selection.study, selection.axis,
      name, selectedSeed, coordinates, series.weight_kind, series.total_weight.exact, series.measured_weight.exact,
      unitText(value.unit), value.exact, lower.exact, upper.exact]);
  }
  const cell = value => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const blob = new Blob([rows.map(row => row.map(cell).join(",")).join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  element("a", { href: url, download: "loss-distribution.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
