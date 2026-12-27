// A report uses one binding for each kind of question across the whole study.
// NetLab supplies the compatible bindings of each metric and which ones to suggest by default.
import { settle } from "./vary.js";
import { equal } from "./yaml.js";

export const studyMetrics = ["bac", "draw_losses", "alpha_star", "cost_power", "latency_stretch", "delivered", "time_metrics", "finish_by", "campaigns", "maintenance", "health"];
export const reportBindings = ["placement", "failure_study", "max_scale", "max_scale_study", "loss_over_time", "time_study"];
export function chosenMetrics(draft) {
  const said = draft.value(["study", "metrics"]);
  return Array.isArray(said) ? said : typeof said === "string" ? [said] : [];
}
const studyPath = name => ["study", name];
const questionName = name => typeof name === "string" ? name.replace(/^\//, "") : name;
const matches = (settings, { question, failure }, [name, part]) =>
  (!settings[question] || questionName(settings[question]) === name) && (!settings[failure] || settings[failure] === part);
const common = (left, right) => left.filter(one => right.some(other => equal(one, other)));
const inferFailures = choices => choices.filter(([name, part]) =>
  part == null || !choices.some(([question, failure]) => question === name && failure == null));

/** A metric may share the existing question, or need a different question for the entire group. */
export function metricChoices(draft, available, metric) {
  const item = available[metric], settings = draft.value(["study"]) ?? {};
  if (!item) return { fit: [], alternatives: [] };
  let alternatives = item.choices;
  for (const active of chosenMetrics(draft)) {
    const other = available[active];
    if (other?.question === item.question) alternatives = common(alternatives, other.choices);
  }
  return { fit: inferFailures(alternatives.filter(one => matches(settings, item, one))), alternatives: inferFailures(alternatives) };
}

export function bindMetric(draft, { question, failure }, [name, part]) {
  if (questionName(draft.value(studyPath(question))) !== name) draft.put(studyPath(question), name);
  if (part != null) draft.put(studyPath(failure), part); else draft.remove(studyPath(failure));
}

/** Prepares one edit that adds the compatible defaults from the visible row. */
export function suggestMetrics(draft, available) {
  const selected = chosenMetrics(draft), added = new Map();
  for (const metric of studyMetrics) {
    if (selected.includes(metric) || !available[metric]?.defaults.length) continue;
    const { fit } = metricChoices(draft, available, metric);
    const [binding] = common(fit, available[metric].defaults);
    if (!binding) continue;
    bindMetric(draft, available[metric], binding);
    added.set(metric, binding);
  }
  if (added.size) setMetrics(draft, [...selected, ...added.keys()]);
  return added;
}

/** Keep the related report settings together with the metric list. */
export function setMetrics(draft, metrics) {
  if (metrics.length) draft.put(studyPath("metrics"), studyMetrics.filter(one => metrics.includes(one)));
  else draft.remove(studyPath("metrics"));
  const set = (key, value) => { if (!draft.pair(studyPath(key))) draft.put(studyPath(key), value); };
  const only = (key, needed) => { if (!needed) draft.remove(studyPath(key)); };
  if (metrics.includes("bac")) set("bw_levels", [0.9, 0.95, 0.99, 0.999]);
  only("bw_levels", metrics.includes("bac") || metrics.includes("draw_losses"));
  if (metrics.includes("cost_power")) set("reliable_bw_level", 0.999);
  only("reliable_bw_level", metrics.includes("cost_power"));
  for (const [metric, fields] of [["campaigns", ["campaign", "campaign_field"]], ["maintenance", ["maintenance_plan"]], ["health", ["health_policy"]]]) {
    for (const field of fields) only(field, metrics.includes(metric));
  }
  settle(draft);
}

/** Removes bindings of groups whose last metric became unavailable. */
export function dropUnusedBindings(draft, available, previous, selected) {
  const involved = new Set(selected.map(metric => available[metric]?.question));
  for (const metric of previous) {
    const item = available[metric];
    if (!item || involved.has(item.question)) continue;
    draft.remove(studyPath(item.question));
    draft.remove(studyPath(item.failure));
  }
}
