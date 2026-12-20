import { element, exactText, issueDetails } from "./dom.js";

const pageLimit = 16;
const sections = [
  ["segments", "Route segments", "physical"],
  ["carriers", "Link carriers", "wire"],
  ["causes", "Causes"],
  ["down", "Down elements"],
  ["drop", "Dropped elements"],
  ["drained", "Drained elements"],
  ["violations", "Violations"],
  ["circuits", "Circuit losses"],
  ["demand_readings", "Demand readings"],
  ["leaves", "Demand expansions"],
  ["load_scopes", "Load scopes"],
  ["load_directions", "Directional loads"],
  ["delay_within", "Delay readings"],
  ["pairs", "Maximum flow pairs"],
];

function join(...parts) {
  return parts.filter(part => part != null && part !== "").join(" · ");
}

function address(value) {
  if (Array.isArray(value)) return value.map(address).join(" / ");
  if (value && typeof value === "object") {
    return reference({ address: value.link, ends: value.ends, from: value.from, to: value.to });
  }
  return value;
}

function reference({ kind, address: name, ends, from, to }) {
  const direction = from != null && to != null ? `${from} → ${to}`
    : from != null ? `from ${from}` : to != null ? `to ${to}` : "";
  return join(kind ? `${kind} ${address(name)}` : address(name), ends?.join(" ↔ "), direction);
}

function endpoints({ sources, destinations }) {
  return `${sources.join(", ")} → ${destinations.join(", ")}`;
}

function maintenance(state) {
  return state?.map(([task, kind, target]) => join(task, `${kind} ${address(target)}`)).join(" · ");
}

function witness(item) {
  const label = {
    max_loss: "Loss",
    max_utilization: "Utilization",
    max_delay: "Offered share outside delay target",
  }[item.bound];
  const scope = item.demands ?? (item.edge ? reference(item.edge) : "Aggregate");
  return join(item.study, item.case == null ? "" : `Case ${item.case}`, maintenance(item.state),
    scope, `${label} ${exactText(item.value)}`,
    `${item.bound === "max_delay" ? "Allowed share" : "Limit"} ${exactText(item.limit)}`);
}

function fact(section, item, ordinal) {
  switch (section) {
    case "segments":
      return join(`Segment ${ordinal}`, item.address);
    case "carriers":
      return join(`Carrier ${ordinal}`, item.address, `Configured circuits ${item.circuits ?? "Unavailable"}`);
    case "causes":
      return join(item.failure, item.effect, reference(item.element));
    case "down":
    case "drop":
      return reference(item);
    case "drained":
      return join(item.drain, reference(item));
    case "violations":
      return witness(item);
    case "circuits":
      return join(reference({ address: item.link.link, ends: item.link.ends }), item.carrier, `Circuits down ${item.down}`);
    case "demand_readings":
      return join(item.demand, `Offered ${exactText(item.offered)}`,
        `Delivered ${exactText(item.delivered)}`, `Excused ${exactText(item.excused)}`,
        ...[["Lost to capacity", item.lost_capacity], ["Lost without a path", item.lost_path]]
          .filter(([, reading]) => reading.status === "observed")
          .map(([label, reading]) => `${label} ${exactText(reading.value)}`));
    case "leaves":
      return join(item.demand, `Expansion ${item.expansion}`, endpoints(item), `Delivered ${exactText(item.delivered)}`);
    case "load_scopes":
      return join(reference(item.scope), `Directions with load in this frame ${item.nonzero}`);
    case "load_directions": {
      const [link, from, to] = item.direction;
      const { utilization: share } = item;
      return join(reference(share.scope), reference({ address: link, from, to }), `Load ${exactText(item.amount)}`,
        share.status === "observed" ? `Utilization ${exactText(share.value)} of configured capacity`
          : `Utilization ${share.reason ?? share.status}`);
    }
    case "delay_within":
      return join(item.key ?? "Aggregate", `Limit ${exactText(item.limit)}`,
        ...(item.refusal ? ["Refused", item.refusal.demand, item.refusal.message]
          : [`Within ${exactText(item.within)}`, `Offered ${exactText(item.offered)}`,
            `Delivered ${exactText(item.delivered)}`, `Share ${exactText(item.share)}`]));
    case "pairs":
      return join(endpoints(item), `Flow ${exactText(item.flow)}`);
  }
}

function button(label) {
  return element("button", { class: "action", type: "button" }, label);
}

export function caseFacts(context, opening, detail, lifetime, chooseScope) {
  const { focus, focus_details: focusDetails, omitted } = detail.navigation ?? {};
  const { loads } = detail;
  // The scope page continues the case's scope list with the case's own frame focus, null included.
  // The direction page lists every direction of the selected scope and starts where the case reply stopped.
  const loadPages = loads?.status !== "observed" ? {} : {
    load_scopes: loads.scopes.continuation,
    load_directions: loads.scope && (loads.continuation ?? { section: "load_directions", scope: loads.scope, offset: 0 }),
  };
  const options = sections.filter(([id, , kind]) => kind ? focus?.kind === kind && focusDetails?.[id] > 0
    : Object.hasOwn(loadPages, id) ? Boolean(loadPages[id]) : omitted?.[id] > 0);
  if (!options.length) return document.createDocumentFragment();

  const picker = element("select", { class: "object-picker" },
    ...options.map(([id, label]) => element("option", { value: id }, label)));
  const previous = button("Previous evidence");
  const next = button("Next evidence");
  const status = element("p", { class: "case-page-status case-muted", role: "status" });
  const result = element("div", { class: "object-results" });
  const disclosure = element("details", { class: "case-provenance" },
    element("summary", {}, "More case evidence"),
    element("label", {}, element("span", { class: "field-label" }, "Evidence section"), picker),
    element("div", { class: "case-page-actions" }, previous, next), status, result);
  const { question, offset: caseIndex } = detail.ref;
  let pending;
  let page;
  let back = [];
  previous.disabled = next.disabled = true;

  function source(section) {
    if (loadPages[section]) return loadPages[section];
    const route = options.some(([id, , kind]) => id === section && kind);
    return { section, ...(route ? { focus } : {}), offset: 0 };
  }

  disclosure.addEventListener("toggle", () => {
    if (disclosure.open) load(page?.offset ?? source(picker.value).offset, back);
    else pending?.abort();
  });
  picker.addEventListener("change", () => {
    page = undefined;
    back = [];
    if (disclosure.open) load(source(picker.value).offset, back);
  });
  // A page opened at a continuation has no trail; earlier entries are a page limit back.
  previous.addEventListener("click", () => load(back.length ? back.at(-1) : Math.max(0, page.offset - pageLimit),
    back.slice(0, -1), previous));
  next.addEventListener("click", () => load(page.offset + page.items.length, [...back, page.offset], next));

  function scopeAction(scope) {
    if (scope.kind === loads.scope?.kind && scope.address === loads.scope.address) return " · Selected";
    const read = button("Read loads");
    read.setAttribute("aria-label", `Read loads in ${scope.kind} / ${scope.address}`);
    read.addEventListener("click", () => {
      if (disclosure.isConnected && !lifetime.aborted) chooseScope(scope);
    });
    return read;
  }

  async function load(offset, trail, trigger) {
    if (!disclosure.isConnected || context.signal.aborted) return;
    pending?.abort();
    const operation = new AbortController();
    pending = operation;
    const signal = AbortSignal.any([operation.signal, lifetime]);
    const section = picker.value;
    const restoreFocus = trigger && document.activeElement === trigger;
    const current = () => !signal.aborted && !context.signal.aborted && disclosure.open && disclosure.isConnected;
    previous.disabled = next.disabled = true;
    status.textContent = "Reading case evidence…";
    result.replaceChildren();
    result.setAttribute("aria-busy", "true");
    try {
      const received = await context.request("/facts", {
        row_id: opening.id, question, case_index: caseIndex, ...source(section), offset, limit: pageLimit,
      }, { signal, opening });
      if (!current()) return;
      page = received;
      back = trail;
      const end = page.offset + page.items.length;
      previous.disabled = page.offset === 0;
      next.disabled = !page.items.length || end >= page.total;
      status.textContent = page.items.length
        ? `Evidence ${page.offset + 1}–${end} of ${page.total}` : `Evidence 0 of ${page.total}`;
      if (page.items.length) result.append(element("ul", {
        class: "object-results-list", tabindex: "0", "aria-label": "Case evidence records",
      }, ...page.items.map((item, index) => element("li", { class: "case-page-selection value" },
        fact(section, item, page.offset + index), section === "load_scopes" ? scopeAction(item.scope) : ""))));
    } catch (error) {
      if (!current()) return;
      status.textContent = "Unable to read case evidence";
      const retry = button("Retry evidence");
      retry.addEventListener("click", () => load(offset, trail, retry));
      result.append(element("div", { class: "case-diagnostic" },
        element("p", { role: "alert" }, error.message), issueDetails(error.issues), retry));
    } finally {
      if (pending === operation) {
        result.removeAttribute("aria-busy");
        if (current() && restoreFocus && (document.activeElement === trigger || document.activeElement === document.body)) {
          (trigger.disabled || !trigger.isConnected ? picker : trigger).focus();
        }
      }
    }
  }

  return disclosure;
}
