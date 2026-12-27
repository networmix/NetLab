// What loses the traffic of one variant. Every failed element has the whole loss of its cases, and beside it the part
// in which nothing else had failed.
import { button, element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metric, metricName } from "../../metrics/metric.js";
import { quantityText } from "../../../quantity.js";
import { bar } from "./marks.js";
import { elementName, over, same } from "./names.js";
import { text } from "./text.js";

const words = text.loss;
const share = value => quantityText(value, "percent"), some = value => value?.approx > 0;

/** `caseLink` gives the address of a case from its reference, and `all` asks for every failed element. */
export function sources(answer, variant, caseLink, all) {
  const found = answer.sources.find(one => same(one.variant, variant.variant));
  if (!found) return "";
  const { used, planned } = found.runs, together = planned > 1 && used === planned ? words.together(answer.point_label) : null;
  const figure = (name, value) => element("div", { class: "metric" }, element("div", { class: "metric-name" }, name), element("div", { class: "metric-value" }, value));
  const head = element("div", { class: "figures" }, metric("lost_volume_ratio", share(found.lost_share), { below: words.whole(quantityText(found.lost), quantityText(found.offered, "number", true), together) }),
    found.path && some(found.lost_share) ? metric("lost_path", share(found.path)) : "", some(found.no_failure) ? figure(words.noFailure, share(found.no_failure)) : "",
    some(found.unknown) ? figure(words.unknown, share(found.unknown)) : "", some(found.unanswered) ? figure(words.unanswered, share(found.unanswered)) : "");
  const worst = row => {
    const href = caseLink(row.worst.ref), shown = share(row.worst.value);
    return href ? element("a", { href, "aria-label": `${shown}, ${words.open(row.label)}` }, shown) : shown;
  };
  const names = [words.failed, metricName("cause_share"), metricName("sole"), tip(element("span", { class: "metric-label" }, words.cases), words.casesTip), words.worst];
  return element("section", { class: "sources" }, element("h2", {}, words.title), over(found.runs), head, found.rows.length ? element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.title },
    element("thead", {}, element("tr", {}, ...names.map((one, i) => element("th", { scope: "col", class: i ? "number" : null }, one)))),
    element("tbody", {}, ...found.rows.map(row => element("tr", {}, element("th", { scope: "row" }, ...elementName(row, found.rows)),
      element("td", { class: "number" }, share(row.share), bar(row.share.approx, row.alone.approx)), element("td", { class: "number" }, share(row.alone)), element("td", { class: "number" }, share(row.cases)), element("td", { class: "number" }, worst(row)))))))
    : element("p", {}, some(found.lost) ? words.noCause : some(found.unanswered) ? words.answered : words.none), found.count > found.rows.length ? element("p", { class: "note" }, `${words.first(found.rows.length, found.count)} `, button(words.every, all, { class: "quiet", "data-action": "sources" })) : "");
}

/** How often every variant loses traffic and breaks a limit, by the priority of the traffic. */
export function often({ draw_losses: found, point_count: points, point_label: label }) {
  if (!found) return "";
  // The shares of satisfied demand and the bandwidth of all traffic are in the comparison.
  const columns = [...found.columns.filter(one => found.priorities.length > 1 || ["losing", "volume"].includes(one.key)).map(one => ({ ...one, of: line => line.cells?.[one.key] })), ...found.limits.map(one => ({ key: one.key, label: one.text, note: "", of: (line, row) => line.priority == null ? row.limits?.[one.key] : null }))];
  const lines = found.rows.flatMap(row => row.reason ? [{ row, line: null }] : row.classes.map(line => ({ row, line })));
  const used = columns.filter(one => lines.some(({ row, line }) => line && one.of(line, row)));
  // Some records of a variant can lack a limit, and their draws are not in its share.
  const part = (one, row) => one.value?.draws < row.draws ? element("small", {}, ` ${words.draws(one.value.draws, row.draws)}`) : "";
  // The runs of a row stand beside its name, and those of a number only where it has fewer.
  const fewer = (one, row) => one.runs.used < row.runs.used && !(one.value?.draws < row.draws) ? over(one.runs) : "";
  const cell = (one, row) => one ? tip(element("span", {}, one.text, part(one, row), fewer(one, row)), one.note) : "–";
  const level = ({ key }) => key.startsWith("satisfied:") ? ` ${words.level(`${Number((100 * key.slice(10)).toPrecision(6))}%`)}` : "";
  const head = one => element("th", { scope: "col", class: "number" }, one.note ? tip(element("span", { class: "metric-label" }, one.label, level(one)), one.note) : one.label, one.over && points > 1 ? element("small", {}, ` ${text.taken[one.over](label)}`) : "");
  return element("section", { class: "often" }, element("h2", {}, words.often), element("p", { class: "note" }, found.notes.join(" · ")), element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.often },
    element("thead", {}, element("tr", {}, element("th", { scope: "col" }, text.variant), ...used.map(head))),
    element("tbody", {}, ...lines.map(({ row, line }) => element("tr", {}, element("th", { scope: "row" }, row.label, line?.priority == null ? "" : element("small", {}, ` ${words.priority(line.priority)}`), line ? over(row.runs) : ""),
      ...line ? used.map(one => element("td", { class: "number" }, cell(one.of(line, row), row))) : [element("td", { colspan: used.length }, row.reason)]))))));
}
