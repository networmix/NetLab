// A metric is shown with its name, value and unit. Its explanation is the tooltip of the name.
import { element } from "../frame/controls.js";
import { tip } from "../frame/tips.js";
import { metricText } from "./text.js";

/** The name of a metric. `share` is the share of cases or of traffic that the report has chosen, where a metric has one. */
export function metricName(id, { share, label, tag = "span", description } = {}) {
  const { name, shows, computed } = metricText(id, share);
  return tip(element(tag, { class: "metric-label" }, label ?? name), description ?? `${shows} ${computed}`, { topic: "metrics" });
}

/** One figure: the name, the value with its unit, and what stands below it. */
export function metric(id, value, { share, label, below, description } = {}) {
  return element("div", { class: "metric", role: "group", "aria-label": label ?? metricText(id, share).name, "data-metric": id }, element("div", { class: "metric-name" }, metricName(id, { share, label, description })),
    element("output", { class: "metric-value" }, value), below ? element("small", {}, below) : "");
}
