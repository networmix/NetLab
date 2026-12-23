import { element, exactText, issueDetails } from "./dom.js";

const labels = {
  delivered: "Healthy delivered",
  alpha_star: "Healthy scale",
  bac: "Bandwidth availability",
  area: "Area",
  placement: "Placement question",
  failure_study: "Failure study",
  time_metrics: "Time measurements",
  cost_power: "Equipment cost and power",
  latency_stretch: "Latency stretch",
  planned: "Planned pairs",
  usable: "Pairs with usable values",
  n: "n",
  missing_seeds: "Missing pairs",
  unusable_seeds: "Unusable pairs",
  ci_low: "Interval lower bound (approx.)",
  ci_high: "Interval upper bound (approx.)",
  p: "p-value",
  p_adj: "Adjusted p-value",
  significance: "Significance level",
  exact_estimate: "Exact estimate",
  estimate: "Estimate (approx.)",
  median: "Median (approx.)",
};

function label(name) {
  return Object.hasOwn(labels, name) ? labels[name] : name.replaceAll("_", " ");
}

function coordinate(value) {
  if (value.type === "str") return `${value.value} (text)`;
  if (value.type === "null") return "null";
  const type = { int: "integer", float: "float", bool: "boolean" }[value.type];
  return `${value.value} (${type})`;
}

function valueNode(value) {
  if (value == null) return "Unavailable";
  if (typeof value !== "object") return String(value);
  if (typeof value.exact === "string") return exactText(value);
  if (typeof value.approx === "number" && Object.hasOwn(value, "unit")) {
    return [value.approx, Array.isArray(value.unit) ? value.unit.join(" × ") : value.unit].filter(part => part != null).join(" ");
  }
  if (Array.isArray(value)) {
    if (!value.length) return "None recorded";
    return element("ul", { class: "compare-values" },
      ...value.map(item => element("li", {}, valueNode(item))));
  }
  if (Object.hasOwn(value, "type") && Object.hasOwn(value, "value")) return coordinate(value);
  if (Object.hasOwn(value, "status")) return readingNode(value);
  return definitionList(Object.entries(value).map(([key, item]) => [label(key), valueNode(item)]));
}

function definitionList(entries) {
  return element("dl", { class: "compare-facts" }, ...entries.map(([term, value]) =>
    element("div", {}, element("dt", {}, term), element("dd", { class: "value" }, value))));
}

function bandwidthAvailability(value) {
  const { area, healthy, curve, bandwidth_shares: levels } = value;
  return element("div", { class: "compare-bac" },
    definitionList([["Area", valueNode(area)], ["Healthy reference", valueNode(healthy)],
      ...(curve.draw_count == null ? [] : [["Draws", curve.draw_count]])]),
    levels.length ? definitionList(levels.map(({ probability, share }) =>
      [`Bandwidth share at probability ${probability}`, valueNode(share)])) : "");
}

function readingNode(reading, metric) {
  if (!reading) return "Unavailable";
  const { status, value, reason, reasons } = reading;
  const statusText = label(status);
  const componentReasons = Object.entries(reasons ?? {});
  let content = "";
  if (value != null && metric === "cost_power") {
    content = definitionList(Object.entries(value).map(([field, amount]) => {
      if (amount && typeof amount === "object" && Object.hasOwn(amount, "status")) {
        const { reason: componentReason, ...component } = amount;
        componentReasons.push([field, componentReason]);
        return [label(field), readingNode(component)];
      }
      return [label(field), valueNode(amount)];
    }));
  } else if (value != null) {
    content = metric === "bac" ? bandwidthAvailability(value) : valueNode(value);
  }
  const affected = new Map();
  for (const [component, message] of componentReasons) {
    if (!message) continue;
    if (!affected.has(message)) affected.set(message, new Set());
    affected.get(message).add(label(component));
  }
  return element("div", {},
    element("span", { class: "compare-reading-status" }, statusText), content,
    reason && reason !== status && reason !== statusText && !affected.has(reason)
      ? element("p", { class: "compare-reason" }, reason) : "",
    affected.size ? element("div", { class: "compare-reason" }, definitionList(Array.from(affected,
      ([message, components]) => [[...components].join(", "), message]))) : "");
}

function metricLabel(metric) {
  const dot = metric.indexOf(".");
  return dot < 0 ? label(metric) : `${label(metric.slice(0, dot))} · ${label(metric.slice(dot + 1))}`;
}

function pairValue({ status, value, reason }) {
  if (status === "observed") return valueNode(value);
  return element("div", {}, element("span", { class: "compare-reading-status" }, label(status)),
    reason ? element("p", { class: "compare-reason" }, reason) : "");
}

function usability({ usable, reason, message }) {
  if (usable) return "Usable";
  return element("div", {}, `Not usable · ${label(reason)}`, element("p", { class: "compare-reason" }, message));
}

function pairValues(pair) {
  const metrics = Object.entries(pair.metrics);
  const heading = name => element("th", { scope: "col" }, name);
  const table = element("table", { class: "data-table" },
    element("thead", {}, element("tr", {}, heading("Metric"), heading(pair.baseline), heading(pair.variant),
      heading("Variant − baseline"), heading("Difference usable"))),
    element("tbody", {}, ...metrics.map(([metric, entry]) => element("tr", {},
      element("th", { scope: "row" }, metricLabel(metric)),
      element("td", { class: "value" }, pairValue(entry.baseline)),
      element("td", { class: "value" }, pairValue(entry.variant)),
      element("td", { class: "value" }, entry.delta == null ? "Unavailable" : valueNode(entry.delta)),
      element("td", {}, usability(entry))))));
  return element("div", {},
    element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": "Paired values" }, table),
    definitionList(Object.entries(pair.claims).map(([name, claim]) => [`Pair for claim ${name}`, usability(claim)])));
}

function readingTable(rows, claimMetrics) {
  const metrics = [...new Set(rows.flatMap(row => Object.keys(row.readings)))];
  if (!metrics.length) return element("p", {}, "No measurements were returned.");
  const ordered = [metrics.filter(metric => claimMetrics.has(metric)),
    metrics.filter(metric => !claimMetrics.has(metric))].flat();
  const rowHeaders = rows.map(row => element("th", { scope: "col" }, row.row,
    definitionList(Object.entries(row.coordinates).map(([key, value]) => [key, coordinate(value)]))));
  const measurements = ordered.map(metric => element("tr", {},
    element("th", { scope: "row" }, label(metric)),
    ...rows.map(row => element("td", { class: "value" }, readingNode(row.readings[metric], metric)))));
  const table = element("table", { class: "data-table" },
    element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "Metric"), ...rowHeaders)),
    element("tbody", {}, ...measurements));
  return element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": "Measurements" }, table);
}

function claimSection(name, claim) {
  const { status, reason } = claim;
  const conclusion = claim.conclusion ?? status;
  const { effect_unit: unit } = claim;
  const unitText = Array.isArray(unit) ? unit.join(" × ") : unit;
  function claimValue(field) {
    const value = claim[field];
    if (field === "metric") return label(value);
    if (unitText && typeof value === "number" && ["estimate", "median", "ci_low", "ci_high"].includes(field)) {
      return `${value} ${unitText}`;
    }
    return valueNode(value);
  }
  const headline = ["metric", "planned", "usable", claim.exact_estimate == null ? "estimate" : "exact_estimate"];
  const fields = ["variant", "normalization", "n", "equivalence_margin", "estimate", "median",
    "ci_low", "ci_high", "p", "p_adj", "significance"];
  const displayed = new Set([status, conclusion, reason]);
  function diagnostic(field) {
    const value = claim[field];
    if (!value || displayed.has(value) || (Array.isArray(value) && !value.length) ||
        (typeof value === "string" && reason?.includes(value))) return [];
    displayed.add(value);
    return [[label(field), valueNode(value)]];
  }
  const diagnostics = ["missing_seeds", "unusable_seeds"].flatMap(diagnostic);
  const details = fields.filter(field => Object.hasOwn(claim, field) && !headline.includes(field))
    .map(field => [label(field), claimValue(field)]);
  details.push(...diagnostic("assumption"));
  return element("article", { class: "compare-claim", "data-status": status },
    element("h3", {}, name),
    element("p", { class: "compare-conclusion" }, conclusion),
    status !== conclusion ? element("p", { class: "compare-claim-status" }, "Status ", status) : "",
    reason && reason !== conclusion && reason !== status
      ? element("p", { class: "compare-claim-reason" }, reason) : "",
    definitionList(headline.filter(field => Object.hasOwn(claim, field)).map(field => [label(field), claimValue(field)])),
    diagnostics.length ? element("div", { class: "compare-reason" }, definitionList(diagnostics)) : "",
    details.length ? element("details", { class: "compare-claim-details" },
      element("summary", {}, "Inference details"), definitionList(details)) : "");
}

function comparisonView(result, planName, recordCount, inputCount) {
  const claims = Object.entries(result.claims);
  const claimMetrics = new Set(claims.map(([, claim]) => claim.metric.split(".", 1)[0]));
  const pairs = result.pairs.map(pair => element("section", { class: "compare-pair" },
    element("h3", {}, `${pair.baseline} → ${pair.variant}`), pairValues(pair)));
  const files = `${recordCount} run record${recordCount === 1 ? "" : "s"} · ${inputCount} original input${inputCount === 1 ? "" : "s"}`;
  return element("div", {},
    element("header", { class: "compare-result-header" },
      element("h2", {}, "Study comparison"),
      definitionList([["Axis", result.axis], ["Baseline", coordinate(result.baseline)],
        ...Object.entries(result.selectors ?? {}).map(([key, value]) => [label(key), valueNode(value)])]),
      element("p", { class: "compare-provenance" }, element("span", {}, "Plan ", planName), " ", element("span", {}, files))),
    element("div", { class: "compare-workbench" },
      element("div", { class: "compare-claims" }, element("h2", {}, "Claims"),
        claims.length ? "" : element("p", {}, "The plan declares no claims."),
        ...claims.map(([name, claim]) => claimSection(name, claim))),
      element("div", { class: "compare-measurements" }, element("h2", {}, "Paired measurements"),
        element("div", { class: "compare-pairs" }, ...pairs),
        element("section", { class: "compare-pair" }, element("h2", {}, "Row readings"),
          readingTable(result.rows, claimMetrics)))));
}

function planStructure(plan) {
  const { summary } = plan;
  return element("section", { class: "compare-plan-structure" },
    element("h2", {}, "Opened plan"),
    element("p", { class: "value" }, plan.name),
    definitionList([
      ["Plan status", plan.status],
      ["Files consistent with this plan", plan.files_consistent ? "Confirmed" : "Unconfirmed"],
      ["Independent SHA-256", plan.independent_sha256_matched === true ? "Matched"
        : plan.independent_sha256_matched === false ? "Mismatch" : "Unchecked"],
      ...(summary ? [
      ["Declared axis", summary.axis], ["Declared baseline", coordinate(summary.baseline)],
      ["Planned rows", valueNode(summary.rows)], ["Declared metrics", valueNode(summary.metrics)],
    ] : [])]),
    plan.reason ? element("p", { class: "compare-reason" }, plan.reason) : "");
}

export function mount(root, context) {
  const { signal } = context;
  root.classList.add("compare-view");
  const controls = element("div", { class: "compare-controls" });
  const result = element("div", { class: "compare-result", role: "region", "aria-label": "Comparison result" });
  root.replaceChildren(element("h1", {}, "Compare designs"), controls, result);

  let project;
  let request;
  let planSelect;
  let digest;
  let submit;
  let cancel;
  let planCard;

  function renderPlan() {
    const plan = project?.plan;
    const selected = plan && plan.plan_id === planSelect.value;
    planCard.replaceChildren(...(selected ? [planStructure(plan)] : []));
    planCard.hidden = !selected;
  }

  function clearResult() {
    request?.abort();
    request = null;
    result.replaceChildren();
    context.status("");
  }

  function refresh() {
    if (project === context.project && controls.hasChildNodes()) return;
    const previous = project?.location === context.project?.location ? planSelect?.value : undefined;
    project = context.project;
    clearResult();
    const plans = (project?.inventory ?? []).filter(file => file.kind === "plan");
    if (!plans.length) {
      controls.replaceChildren(element("p", {}, "Open a study plan from Project files."));
      return;
    }
    const plan = project.plan;
    planSelect = element("select", { name: "plan_id", required: "" },
      ...plans.map(file => element("option", { value: file.id }, file.name)));
    const chosen = previous ?? plan?.plan_id;
    if (plans.some(file => file.id === chosen)) planSelect.value = chosen;
    digest = element("input", { type: "text", autocomplete: "off", spellcheck: "false",
      autocapitalize: "none", pattern: "[0-9a-f]{64}" });
    submit = element("button", { class: "action action--primary", type: "submit" }, "Compare study");
    cancel = element("button", { class: "action", type: "button", hidden: true }, "Cancel comparison");
    cancel.addEventListener("click", () => {
      request?.abort();
      result.replaceChildren(element("p", { role: "status" }, "Comparison cancelled."));
      context.status("Comparison cancelled.");
    }, { signal });
    planCard = element("div", { class: "compare-plan-card" });
    planSelect.addEventListener("change", () => {
      clearResult();
      digest.value = "";
      renderPlan();
    }, { signal });
    renderPlan();
    controls.replaceChildren(element("form", { class: "compare-form" },
      element("div", { class: "compare-plan" },
        element("label", { class: "field-label" }, "Study plan", planSelect),
        element("details", {}, element("summary", {}, "Verify a plan received from elsewhere"),
          element("label", { class: "field-label" }, "Independent plan SHA-256", digest))),
      element("div", { class: "compare-submit" }, submit, cancel),
      planCard));
  }

  controls.addEventListener("submit", async event => {
    event.preventDefault();
    if (request) return;
    clearResult();
    const body = { plan_id: planSelect.value };
    if (digest.value) body.expected_sha256 = digest.value;
    const planName = planSelect.selectedOptions[0].textContent;
    context.command();
    const current = new AbortController();
    request = current;
    submit.disabled = planSelect.disabled = digest.disabled = true;
    cancel.hidden = false;
    planCard.hidden = true;
    context.status("Checking the study…");
    result.append(element("p", { role: "status" }, "Checking the plan, records and original inputs…"));
    try {
      const comparison = await context.request("/compare", body, { signal: current.signal });
      if (request !== current || signal.aborted || current.signal.aborted) return;
      result.replaceChildren(
        element("pre", { class: "compare-summary", "aria-label": "Study summary" }, comparison.text),
        comparisonView(comparison, planName, comparison.record_count, comparison.input_count));
      context.status("Comparison ready");
    } catch (error) {
      if (request !== current || signal.aborted || current.signal.aborted) return;
      result.replaceChildren(element("div", { role: "alert" },
        element("h2", {}, "Comparison unavailable"),
        element("p", {}, error.message), issueDetails(error.issues)));
      context.status("Comparison failed", { error: true });
    } finally {
      if (request === current) {
        const previous = project;
        if (!signal.aborted && !current.signal.aborted) {
          const updated = await context.request("/project", undefined, { signal }).catch(() => null);
          if (request === current && updated && project === previous && updated.location === previous.location) {
            project = updated;
            context.setProject(updated, { preserveSelection: true });
          }
        }
        if (request === current) {
          request = null;
          submit.disabled = planSelect.disabled = digest.disabled = false;
          cancel.hidden = true;
          renderPlan();
        }
      }
    }
  }, { signal });
  context.onSelectionChange(refresh);
  refresh();
  return () => request?.abort();
}
