// What loses the traffic of one variant. Every failed element has the whole loss of its cases, and beside it the part
// in which nothing else had failed.
import { button, element } from "../../frame/controls.js";
import { svgElement as svg } from "../../dom.js";
import { tip, tipRow } from "../../frame/tips.js";
import { metric, metricName } from "../../metrics/metric.js";
import { ticks } from "../../metrics/values.js";
import { axisPercent, quantityText } from "../../quantity.js";
import { tickLabels } from "./curve.js";
import { bar } from "./marks.js";
import { elementName, over, same, stateTip, variantHeading } from "./names.js";
import { text } from "./text.js";

const words = text.loss;
const share = value => quantityText(value, "percent"), some = value => value?.approx > 0;

/** A column for every loss of a variant: as high as the share of its own traffic that was lost, as wide as its weight. */
export function profile(answer, variant, width) {
  const found = answer.sources.find(one => same(one.variant, variant.variant)), data = found?.profile;
  if (!data) return "";
  const { limit } = data, labels = text.profile, across = Math.min(width, 940), margin = 52, to = across - 12;
  const title = labels.title(variantHeading(answer.axis, variant)), bottom = 164, range = bottom - 15;
  const marks = ticks(Math.max(...data.bars.map(one => one.height.approx), limit?.value.approx ?? 0), 3).filter(one => one <= 1);
  const markLabels = tickLabels(marks, axisPercent);
  const max = Math.max(marks.at(-1), ...data.bars.map(one => one.height.approx));
  const y = value => bottom - value * range / max;
  const x = value => margin + value * (to - margin);
  let at = 0;
  const bars = data.bars.map(one => {
    const start = x(at), base = one.path?.approx ?? 0;
    at += one.width.approx;
    const size = x(at) - start, value = one.height.approx;
    const label = labels.bar(one.failure_label ?? one.kinds.join(", "), share(one.width), share(one.height));
    const detail = one.traffic_ratio.approx !== 1 ? labels.counts(quantityText(one.offered, "number", true), quantityText(one.traffic_ratio, "ratio")) : "";
    return tip(svg("g", { "aria-label": label },
      svg("rect", { class: one.path ? "capacity" : "undivided", x: start, y: y(value), width: size, height: y(base) - y(value) }),
      ...base ? [svg("rect", { class: "no-path", x: start, y: y(base), width: size, height: bottom - y(base) })] : []),
    [label, detail].filter(Boolean).join("\n"));
  });
  const tick = (value, label) => svg("g", {}, svg("line", { x1: margin, x2: to, y1: y(value), y2: y(value) }),
    svg("text", { x: margin - 6, y: y(value) + 3, "text-anchor": "end" }, label));
  const parts = [...marks.map((one, i) => tick(one, markLabels[i])), ...bars];
  if (limit) {
    const at = y(limit.value.approx);
    parts.push(svg("line", { class: "limit", x1: margin, x2: to, y1: at, y2: at }, svg("title", {}, limit.text)));
  }
  if (data.unanswered.approx > 0) {
    const start = x(1 - data.unanswered.approx);
    parts.push(svg("rect", { class: "unknown", x: start, y: y(max), width: to - start, height: range }));
  }
  return element("section", { class: "loss-profile" }, element("h2", {}, title),
    svg("svg", { role: "img", "aria-label": title, viewBox: `0 0 ${across} 193`, width: across, height: 193 },
      ...parts, svg("text", { x: (margin + to) / 2, y: 189, "text-anchor": "middle" }, text.curve.cases),
      svg("text", { x: margin, y: 179 }, "0%"), svg("text", { x: to, y: 179, "text-anchor": "end" }, "100%")),
    element("p", { class: "keys" }, ...[
      ["capacity", labels.capacity], ["no-path", labels.path], ...data.bars.some(one => !one.path) ? [["undivided", labels.undivided]] : [],
      ...data.unanswered.approx ? [["unknown", tip(element("span", {}, labels.unanswered(share(data.unanswered))), labels.unansweredTip)]] : [],
      ...limit ? [["limit", limit.text]] : [],
    ].map(([kind, label]) => element("span", {}, element("i", { class: kind }), label))),
    element("p", { class: "note" }, data.unanswered.approx
      ? tip(element("span", {}, labels.answered(share(data.total), share(data.answered))), labels.answeredTip)
      : tip(element("span", {}, labels.area(share(data.total), found.runs.used)), labels.areaTip)), over(found.runs));
}

/** `caseLink` gives the address of a case from its reference, and `all` asks for every failed element. */
export function sources(answer, variant, caseLink, all) {
  const found = answer.sources.find(one => same(one.variant, variant.variant));
  if (!found) return "";
  if (found.reason === "no-offered-traffic") {
    return element("section", { class: "sources" }, element("h2", {}, words.title),
      over(found.runs), element("p", {}, stateTip(found)));
  }
  const { used, planned } = found.runs, together = planned > 1 && used === planned ? words.together(answer.point_label) : null;
  const figure = (name, value) => element("div", { class: "metric" }, element("div", { class: "metric-name" }, name), element("div", { class: "metric-value" }, value));
  const head = element("div", { class: "figures" }, metric("lost_volume_ratio", share(found.lost_share), { below: words.whole(quantityText(found.lost), quantityText(found.offered, "number", true), together) }),
    found.path && some(found.lost_share) ? metric("lost_path", share(found.path)) : "", some(found.no_failure) ? figure(tip(element("span", {}, words.noFailure), words.noFailureTip), share(found.no_failure)) : "",
    some(found.unknown) ? figure(tip(element("span", {}, words.unknown), words.noCauseTip), share(found.unknown)) : "", some(found.unanswered) ? figure(tip(element("span", {}, words.unanswered), words.unansweredTip), share(found.unanswered)) : "");
  const runs = new Map(answer.variants.flatMap(one => one.rows).map(run => [run.revision, run]));
  const worst = row => {
    const point = runs.get(row.worst.ref?.record_revision)?.point;
    const href = caseLink(row.worst.ref), shown = share(row.worst.value);
    const value = href ? element("a", { href, "aria-label": `${shown}, ${words.open(row.label)}` }, shown) : shown;
    return point ? element("span", {}, value, element("small", {}, ` ${point}`)) : value;
  };
  const names = [words.failed, metricName("cause_share"), metricName("sole"), tip(element("span", { class: "metric-label" }, words.cases), words.casesTip), words.worst];
  return element("section", { class: "sources" }, element("h2", {}, words.title), over(found.runs), head, found.rows.length ? element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.title },
    element("thead", {}, element("tr", {}, ...names.map((one, i) => element("th", { scope: "col", class: i ? "number" : null }, one)))),
    element("tbody", {}, ...found.rows.map(row => element("tr", {}, element("th", { scope: "row" }, ...elementName(row, found.rows)),
      element("td", { class: "number" }, share(row.share), bar(row.share.approx, row.alone.approx)), element("td", { class: "number" }, share(row.alone)), element("td", { class: "number" }, share(row.cases)), element("td", { class: "number" }, worst(row)))))))
    : element("p", {}, some(found.lost) ? some(found.unknown) ? tip(element("span", {}, words.unknown), words.noCauseTip)
        : tip(element("span", {}, words.noFailure), words.noFailureTip)
      : some(found.unanswered) ? tip(element("span", {}, words.answered(found.case_coverage.used, found.case_coverage.total)), words.answeredTip)
        : tip(element("span", {}, words.none), words.noneTip)), found.count > found.rows.length ? element("p", { class: "note" }, `${words.first(found.rows.length, found.count)} `, button(words.every, all, { class: "quiet", "data-action": "sources" })) : "");
}

/** How often every variant loses traffic and breaks a limit, by the priority of the traffic. */
export function often({ draw_losses: found, point_count: points, point_label: label, axis }) {
  if (!found) return "";
  // The shares of satisfied demand and the bandwidth of all traffic are in the comparison.
  const columns = [...found.columns.filter(one => found.priorities.length > 1 || ["losing", "volume"].includes(one.key)).map(one => ({ ...one, of: line => line.cells?.[one.key] })), ...found.limits.map(one => ({ key: one.key, label: one.text, note: "", of: (line, row) => line.priority == null ? row.limits?.[one.key] : null }))];
  const lines = found.rows.flatMap(row => row.reason ? [{ row, line: null }] : row.classes.map(line => ({ row, line })));
  const used = columns.filter(one => lines.some(({ row, line }) => line && one.of(line, row)));
  // Some records of a variant can lack a limit, and their draws are not in its share.
  const part = (one, row) => one.value?.draws < row.draws ? element("small", {}, ` ${words.draws(one.value.draws, row.draws)}`) : "";
  // The runs of a row stand beside its name, and those of a number only where it has fewer.
  const fewer = (one, row) => one.runs && one.runs.used < row.runs.used && !(one.value?.draws < row.draws) ? over(one.runs) : "";
  const cell = (one, row) => one ? tip(element("span", {}, one.value ? share(one.value) : one.text, part(one, row), fewer(one, row)), one.note) : "–";
  const level = ({ key }) => key.startsWith("satisfied:") ? ` ${words.level(`${Number((100 * key.slice(10)).toPrecision(6))}%`)}` : "";
  const head = one => element("th", { scope: "col", class: "number" }, one.note ? tip(element("span", { class: "metric-label" }, one.label, level(one)), one.note) : one.label, one.over && points > 1 ? element("small", {}, ` ${text.taken[one.over](label)}`) : "");
  const { draws, confidence } = found.sample ?? {};
  const sample = [draws == null ? "" : words.countDraws(draws), confidence ? words.intervals(confidence) : ""].filter(Boolean).join(" · ");
  return element("section", { class: "often" },
    element("h2", {}, tip(element("span", {}, words.often), found.explanations?.join("\n"), { scroll: true })),
    sample ? element("p", { class: "note" }, sample) : "", element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.often },
    element("thead", {}, element("tr", {}, element("th", { scope: "col" }, text.variant), ...used.map(head))),
    element("tbody", {}, ...lines.map(({ row, line }) => tipRow(element("tr", {}, element("th", { scope: "row" }, variantHeading(axis, row), line?.priority == null ? "" : element("small", {}, ` ${words.priority(line.priority)}`), line ? over(row.runs) : "",
      line && draws == null && row.draws != null ? element("small", {}, ` ${words.countDraws(row.draws)}`) : ""),
      ...line ? used.map(one => element("td", { class: "number" }, cell(one.of(line, row), row))) : [element("td", { colspan: Math.max(1, used.length) }, stateTip(row))])))))),
    ...found.findings?.map(finding => element("p", { class: "note" }, finding)) ?? []);
}
