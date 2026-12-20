import { element, exactText, issueDetails } from "./dom.js";
import { shortLabel } from "./topology.js";

export function timeText(quantity) {
  const [numerator, denominator] = quantity.exact.split("/").map(BigInt);
  let remainder = numerator % denominator;
  let digits = "";
  while (remainder && digits.length < 6) {
    remainder *= 10n;
    digits += String(remainder / denominator);
    remainder %= denominator;
  }
  return remainder ? quantity.exact : `${numerator / denominator}${digits ? `.${digits}` : ""}`;
}

export const timeRange = ([from, to]) => `[${timeText(from)}, ${timeText(to)}) ${to.unit}`;
export const flowName = ({ demand, expansion }) => expansion == null ? demand : `${demand} · expansion ${expansion}`;

function focusRequest(record, operation, selection) {
  const body = { row_id: record.id, record_revision: record.record_revision, operation, selection };
  const limit = 32 * 1024;
  if ((typeof selection === "string" && selection.length > limit) ||
      new TextEncoder().encode(JSON.stringify(body)).length > limit) {
    throw new Error("Focus text exceeds the request size limit.");
  }
  return body;
}

function caption(full, short = full) {
  return short === full ? element("span", { class: "focus-caption" }, full)
    : element("details", { class: "focus-caption" },
      element("summary", {}, short), element("p", { class: "value" }, full));
}

function lossText(amount) {
  const [rate, time] = amount.unit;
  return rate.endsWith(`/${time}`)
    ? `${exactText(amount, false)} ${rate.slice(0, -time.length - 1)}`
    : exactText(amount);
}

function levelDuration([from, to]) {
  const [a, b] = from.exact.split("/").map(BigInt);
  const [c, d] = to.exact.split("/").map(BigInt);
  const numerator = c * b - a * d;
  const denominator = b * d;
  if (to.unit === "s" && numerator * 1000n % denominator === 0n) {
    return ` · ${numerator * 1000n / denominator} ms`;
  }
  return "";
}

function reading(rates) {
  return `${exactText(rates.delivered, false)} / ${exactText(rates.offered)}`;
}

export function missingSimulation(row) {
  return [row, ...(row.questions ?? [])].flatMap(item => item.issues ?? [])
    .find(issue => issue.rule === "missing-sim")?.message;
}

function comparisonFacts({ selection, comparison: c }) {
  const [exact, unit] = selection.time.instant.split(" ");
  const at = `${timeText({ exact })} ${unit}`;
  const facts = [
    ["Recorded interval", timeRange(c.sample)],
    ["Delivery at this level", `${timeRange(c.level)}${levelDuration(c.level)}`],
    ...(c.recovery ? [["Recorded recovery",
      `${exactText(c.recovery.delivered)} from ${timeText(c.recovery.interval[0])} ${unit}`]] : []),
    ["Loss over window", `${lossText(c.loss.window.amount)} · ${timeRange(c.loss.window.interval)}`],
  ];
  const details = [
    ["Matched conditions", timeRange(c.regime)],
    ["Excused in static case", exactText(c.static.excused)],
    ["Excused at this instant", exactText(c.observed.excused)],
    ...[["Loss during matched conditions", c.loss.regime], ["Loss in following unaffected period", c.loss.after],
      ["Selected flow loss over window", c.loss.flow_window]].filter(([, part]) => part).map(([label, part]) =>
      [label, `${lossText(part.amount)} · ${timeRange(part.interval)}`]),
  ];
  const list = rows => element("dl", { class: "focus-facts" }, ...rows.flatMap(([label, value]) =>
    [element("dt", {}, label), element("dd", { class: "value" }, value)]));
  return element("div", {},
    element("dl", { class: "focus-delivery" },
      ...[["Static delivery", reading(c.static)], [`At ${at}`, reading(c.observed)],
        ["Difference", exactText(c.delivered_delta)]].map(([label, value]) => element("div", {},
        element("dt", {}, label), element("dd", { class: "value" }, value)))),
    list(facts),
    element("details", {}, element("summary", {}, "Comparison details"), list(details)));
}

export function mountFocus(root, context, { current, compare, restore, beforeApply, timeline, flowControls }) {
  const action = (label, type = "button") => element("button", { class: "action", type }, label);
  const heading = element("h2", { tabindex: "-1" }, "Static case");
  const selection = element("div", { class: "focus-selection" });
  const noTime = element("p", { class: "case-muted", hidden: "" });
  const instant = element("input", { id: "focus-instant", type: "text" });
  const instantLabel = element("label", { for: instant.id }, "Time instant");
  const unit = element("span", { id: "focus-unit" });
  instant.setAttribute("aria-describedby", unit.id);
  const compareButton = action("Compare with time", "submit");
  const form = element("form", { class: "focus-actions" }, instantLabel, instant, unit, compareButton);
  const copy = action("Copy focus");
  const paste = action("Restore focus");
  paste.setAttribute("data-focus-draft", "");
  const open = action("Open full timeline");
  const another = action("Choose another observation");
  const status = element("div", { class: "focus-status", role: "status" });
  const picture = element("div");
  const observations = element("div", { class: "focus-observations" });
  const transfer = element("form", { class: "focus-transfer", "data-focus-draft": "", hidden: "" });
  const field = element("textarea", { id: "focus-text", rows: 5, spellcheck: "false" });
  const accept = action("Apply focus", "submit");
  const close = action("Close focus text");
  const controls = element("div", { class: "focus-actions" }, flowControls, form,
    element("div", { class: "focus-actions" }, open, another, copy));
  transfer.append(element("label", { for: field.id }, "Focus text"), field,
    element("div", { class: "focus-actions" }, accept, close));
  root.append(element("div", { class: "focus-heading" }, heading, paste), selection, picture, noTime,
    controls, transfer, status, observations);
  let operation;
  let confirmed;
  let target;
  let origin;
  let captionKey;

  function message(text = "", issues, code) {
    status.dataset.code = code ?? "";
    status.replaceChildren(text, issueDetails(issues));
  }

  function cancel() {
    operation?.abort();
    operation = undefined;
    root.removeAttribute("aria-busy");
    message();
  }

  function closeText(refocus = false) {
    transfer.hidden = true;
    field.value = "";
    if (refocus) origin?.focus();
  }

  function render() {
    const state = current();
    root.hidden = !state;
    const hasCase = Boolean(state?.base);
    heading.textContent = !hasCase ? "Saved focus" : confirmed ? "Static and time comparison" : "Static case";
    controls.hidden = !hasCase;
    if (!hasCase) {
      selection.replaceChildren();
      picture.replaceChildren();
      captionKey = undefined;
      noTime.hidden = true;
      return;
    }
    noTime.hidden = !state.unavailable;
    noTime.textContent = state.unavailable?.reason ?? "";
    form.hidden = Boolean(state.unavailable);
    unit.textContent = state.unit ?? "";
    unit.hidden = instant.hidden = instantLabel.hidden = !state.unit;
    instant.disabled = !state.unit;
    instant.value = instant.disabled ? "" : instant.value;
    const { full, short } = state.objectCaption;
    const flow = state.flow;
    const demandName = flow ? flowName(flow) : "None";
    const demandShort = flow ? flowName({ ...flow, demand: shortLabel(flow.demand, 34) }) : "None";
    const key = JSON.stringify([full, short, demandName]);
    if (key !== captionKey) {
      selection.replaceChildren(caption(full, short), caption(`Demand ${demandName}`, `Demand ${demandShort}`));
      captionKey = key;
    }
    open.hidden = !state.hasTime;
    another.hidden = !target;
    picture.replaceChildren(confirmed ? comparisonFacts(confirmed) : "");
  }

  function intent({ clearTime = false, reset = false } = {}) {
    cancel();
    if (origin === copy) closeText();
    observations.replaceChildren();
    if (clearTime || reset) confirmed = undefined;
    if (reset) {
      target = undefined;
      instant.value = "";
      closeText();
    }
    render();
  }

  async function run(kind, input, trigger, apply) {
    cancel();
    const state = current();
    if (!state) return;
    context.command();
    const controller = new AbortController();
    operation = controller;
    const signal = AbortSignal.any([controller.signal, context.signal]);
    const opening = state.record;
    const isCurrent = () => !signal.aborted && operation === controller &&
      current()?.record === opening && context.isCaseOpening(opening);
    root.setAttribute("aria-busy", "true");
    message("Checking focus…");
    try {
      const body = focusRequest(opening, kind, input);
      const reply = await context.request("/focus", body, { signal, opening });
      if (!isCurrent()) return;
      if (reply.row_id !== opening.id || reply.record_revision !== opening.record_revision ||
          reply.content_sha256 !== opening.content_sha256) {
        throw new Error("The returned focus belongs to a different opening.");
      }
      if (reply.status === "rejected" || reply.status === "unavailable") {
        message(`${reply.field ? `${reply.field} · ` : ""}${reply.reason}`, null, reply.code);
        return;
      }
      if (reply.status !== "accepted" && (kind !== "find_time" || reply.status !== "candidates")) {
        throw new Error("The focus response has an unknown status.");
      }
      await apply(reply, { opening, signal, isCurrent, trigger });
    } catch (error) {
      if (isCurrent()) {
        const detail = error.code === "invalid_run" && !error.openingLost ? "Unable to check focus. Try the action again."
          : error.code === "invalid_focus" ? `Focus text · ${error.message}` : error.message;
        message(detail, error.issues, error.code);
      }
    } finally {
      if (operation === controller) root.removeAttribute("aria-busy");
    }
  }

  function showTime(reply, input) {
    confirmed = reply?.comparison ? reply : undefined;
    const time = confirmed?.selection.time;
    target = time ? { time_question: confirmed.selection.time_question,
      time_run: { study_index: time.study_index, run_index: time.run_index } } : undefined;
    instant.value = input ?? (time ? timeText({ exact: time.instant.split(" ")[0] }) : "");
    render();
  }

  function find(candidate, trigger) {
    const state = current();
    if (!state || state.unavailable) return;
    closeText();
    const value = instant.value.trim();
    const filter = candidate ? {
      flow: candidate.flow, instant: candidate.time.instant, time_question: candidate.time_question,
      time_run: { study_index: candidate.time.study_index, run_index: candidate.time.run_index },
    } : { ...target, ...(state.flow ? { flow: state.flow } : {}), ...(value ? { instant: `${value} ${state.unit}` } : {}) };
    run("find_time", { ...state.base, ...filter }, trigger, reply => {
      if (reply.status === "candidates") {
        const descriptions = reply.candidates.map(item => {
          const [exact, unit] = item.time.instant.split(" ");
          const moment = `${timeText({ exact })} ${unit}`;
          const regime = timeRange(item.regime);
          const interval = timeRange(item.sample);
          const coordinates = `study ${item.time.study_index + 1}, run ${item.time.run_index + 1}`;
          const flow = flowName(item.flow);
          return {
            full: `At ${moment} · matched conditions ${regime} · recorded ${interval} · ${item.time_question} · ${coordinates} · ${flow}`,
            short: `At ${shortLabel(moment, 24)} · matched ${shortLabel(regime, 24)} · recorded ${shortLabel(interval, 24)} · ${shortLabel(item.time_question, 26)} · ${coordinates} · ${shortLabel(flow, 30)}`,
          };
        });
        const picker = element("select", { id: "focus-observation", class: "case-picker" },
          element("option", { value: "" }, "Choose an observation"),
          ...descriptions.map(({ short }, index) => element("option", { value: index }, `${index + 1}. ${short}`)));
        picker.addEventListener("change", () => {
          if (picker.value !== "") find(reply.candidates[picker.value], picker);
        });
        observations.replaceChildren(element("label", { for: picker.id }, "Recorded observation"), picker,
          element("details", {}, element("summary", {}, "Observation descriptions"),
            element("ol", {}, ...descriptions.map(({ full }) => element("li", {}, full)))));
        message("Choose a recorded observation.");
        if (document.activeElement === trigger) picker.focus();
        return;
      }
      const moveFocus = document.activeElement === trigger;
      observations.replaceChildren();
      compare(reply);
      showTime(reply);
      message("Recorded observation confirmed.");
      if (moveFocus) heading.focus();
    });
  }

  form.addEventListener("submit", event => { event.preventDefault(); find(null, document.activeElement); });
  instant.addEventListener("input", () => intent({ clearTime: true }));
  another.addEventListener("click", () => {
    target = undefined;
    intent({ clearTime: true });
    instant.focus();
  });
  open.addEventListener("click", () => { cancel(); timeline(confirmed, instant.value); });
  copy.addEventListener("click", () => {
    closeText();
    observations.replaceChildren();
    const { base, object, view, flow } = current();
    if (!object) {
      cancel();
      message("object · Select a topology object before copying focus.");
      return;
    }
    const timed = confirmed?.selection;
    const block = { ...base, object, view, ...(flow ? { flow } : {}),
      ...(timed ? { time_question: timed.time_question, time: timed.time } : {}) };
    run("restore", JSON.stringify(block), copy, reply => {
      const text = JSON.stringify(reply.selection);
      focusRequest(current().record, "restore", text);
      origin = copy;
      field.readOnly = true;
      field.value = text;
      accept.hidden = true;
      transfer.hidden = false;
      message("Focus text ready to copy.");
      if (document.activeElement === copy) { field.focus(); field.select(); }
    });
  });
  paste.addEventListener("click", () => {
    cancel();
    observations.replaceChildren();
    origin = paste;
    field.readOnly = false;
    field.value = "";
    accept.hidden = false;
    transfer.hidden = false;
    field.focus();
  });
  transfer.addEventListener("input", cancel);
  transfer.addEventListener("submit", event => {
    event.preventDefault();
    if (field.readOnly) return;
    beforeApply();
    run("restore", field.value, document.activeElement, async (reply, gate) => {
      if (!await restore(reply, gate) || !gate.isCurrent()) return;
      const moveFocus = transfer.contains(document.activeElement);
      closeText();
      observations.replaceChildren();
      instant.value = "";
      showTime(reply);
      message("Focus restored.");
      if (moveFocus) {
        paste.focus({ preventScroll: true });
        root.scrollIntoView({ block: "start" });
      }
    });
  });
  function dismiss() { cancel(); closeText(true); }
  close.addEventListener("click", dismiss);
  transfer.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    dismiss();
  });
  render();
  return { cancel, intent, render, showTime, focusTimeline: () => open.focus() };
}
