import { caseFacts } from "./case-facts.js";
import { element, exactText, issueDetails } from "./dom.js";
import { mountTopology, objectKey, physicalDrawingFocus, projectDrawing, shortLabel, wireDisplayLabels } from "./topology.js";

export function createCaseLayout(root, { signal }) {
  root.classList.add("case-view");
  const rail = element("aside", { class: "case-rail", "aria-label": "Questions and cases" });
  const result = element("header", { class: "case-result" });
  const diagrams = element("div", { class: "case-diagrams", "data-mode": "logical" });
  const inspector = element("aside", { class: "case-inspector", "aria-label": "Case details" });
  const mode = element("div", { class: "case-mode", role: "group", "aria-label": "Topology layer" });
  const modeButtons = new Map();
  for (const [id, label] of [["logical", "Logical"], ["physical", "Physical"]]) {
    const button = element("button", { class: "action", type: "button" }, label);
    button.addEventListener("click", () => diagramMode(id), { signal });
    modeButtons.set(id, button);
    mode.append(button);
  }

  function diagramMode(id) {
    diagrams.dataset.mode = id;
    for (const [layer, button] of modeButtons) {
      button.setAttribute("aria-pressed", String(layer === id));
    }
  }

  diagramMode("logical");
  diagrams.append(mode);
  const content = element("div", { class: "case-content" }, result,
    element("div", { class: "case-workbench" }, diagrams, inspector),
  );
  root.append(rail, content);
  return { rail, result, diagrams, inspector, diagramMode };
}


const readingLabel = {
  not_requested: "Not requested",
  unavailable: "Unavailable",
  inapplicable: "Not applicable",
  refused: "Refused",
  unbounded: "Unbounded",
};

function presentReading(reading, observed, empty = "No entries recorded.") {
  if (reading.status === "observed") {
    return observed(reading.value) || element("p", { class: "case-muted" }, empty);
  }
  return element("p", { class: "case-muted" },
    readingLabel[reading.status], reading.reason ? ` · ${reading.reason}` : "",
  );
}

function canonical(value) {
  return JSON.stringify(value, (_key, item) => item && typeof item === "object" && !Array.isArray(item)
    ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]]))
    : item);
}

export function correspondingCase(cases, previous) {
  if (!previous?.ref || previous.causes_omitted) return null;
  const identity = ({ question, study, state, index }) => canonical([question, study, state, index]);
  const scope = identity(previous.ref);
  const candidates = cases.filter(({ ref }) => identity(ref) === scope);
  if (candidates.some(item => item.causes_omitted)) return null;
  const causes = canonical(previous.causes);
  const matches = candidates.filter(item => canonical(item.causes) === causes);
  return matches.length === 1 ? matches[0] : null;
}

function stateName(state) {
  return state.length ? state.map(([task, kind, target]) => {
    const name = typeof target === "object" ? Object.values(target).join(" → ") : target;
    return `${task} · ${kind} ${name}`;
  }).join(" · ") : "No maintenance";
}

function caseDescription({ ref, causes }) {
  return causes.length ? causes.map(({ element }) => element.address).join(", ")
    : ref.state.length ? "No additional failure" : "No failure";
}

function caseName(item) {
  return `Case ${item.ref.index} · ${caseDescription(item)}`;
}

export function pageRange({ offset, total, items }) {
  return items.length ? `${offset + 1}–${offset + items.length} of ${total}` : `0 of ${total}`;
}

function caseOffsetRange({ offset, total, items }) {
  const count = `${total} ${total === 1 ? "case" : "cases"}`;
  if (!items.length) return `No offsets shown · ${count}`;
  if (items.length === 1) return `Offset ${offset} · ${count}`;
  return `Offsets ${offset}–${offset + items.length - 1} · ${count}`;
}

function causePreview(item) {
  const addresses = item.causes.slice(0, 2).map(({ element }) => shortLabel(element.address, 24));
  const remaining = item.causes.length - addresses.length + (item.causes_omitted ?? 0);
  return addresses.length ? `${addresses.join(", ")}${remaining ? ` · ${remaining} more` : ""}`
    : remaining ? `${remaining} causes` : caseDescription(item);
}

function captions(labels, limit) {
  const shortened = labels.map(label => shortLabel(label, limit));
  const counts = new Map();
  const positions = new Map();
  for (const caption of shortened) counts.set(caption, (counts.get(caption) ?? 0) + 1);
  return shortened.map(caption => {
    if (counts.get(caption) === 1) return caption;
    const position = (positions.get(caption) ?? 0) + 1;
    positions.set(caption, position);
    return `${caption} · ${position}`;
  });
}

function refKey(ref) {
  return ref.kind === "wire" ? objectKey(ref.kind, ...ref.id) : objectKey(ref.kind, ref.id);
}

function keyRef(key) {
  const [kind, ...id] = JSON.parse(key);
  return { kind, id: kind === "wire" ? id : id[0] };
}

function staleEvidence(error) {
  return error.code === "conflict" || error.code === "not_found";
}

export function matchingCauseWires(wires, target) {
  const directed = target.from != null || target.to != null;
  return wires.filter(({ identity, directions }) => identity[0] === target.address
    && (!target.ends || canonical(identity.slice(1)) === canonical(target.ends))
    && (!directed || directions.some(({ identity: [, from, to] }) =>
      (target.from == null || from === target.from) && (target.to == null || to === target.to))));
}

function causeDirectionLabel({ address, from, to }) {
  const direction = from != null && to != null ? `${from} → ${to}`
    : from != null ? `from ${from}` : `to ${to}`;
  return `${address} · ${direction}`;
}


export function objectIndex(topology, bounded = false) {
  const objects = new Map();
  const physicalByWire = new Map();
  const wireLabels = wireDisplayLabels(topology.wires, bounded);
  function add(kind, id, label, value, related) {
    objects.set(id, { id, kind, label, value, related: related.filter(Boolean) });
  }
  const physical = address => address == null ? null : objectKey("physical", address);
  const wire = identity => objectKey("wire", ...identity);
  const node = address => objectKey("node", address);
  const demand = address => objectKey("demand", address);
  for (const item of topology.physical) {
    const id = physical(item.address);
    const incident = item.wires.map(wire);
    for (const link of incident) {
      if (!physicalByWire.has(link)) physicalByWire.set(link, []);
      physicalByWire.get(link).push(id);
    }
    add("Physical", id, item.address, item, [
      ...(item.ends ?? []).map(physical), ...item.nodes.map(node),
      ...item.segments.map(physical), ...item.segment_of.map(physical),
      ...item.children.map(physical), physical(item.holder), ...incident,
    ]);
  }
  for (const item of topology.nodes) {
    add("Node", node(item.address), item.address, item, [
      physical(item.site), ...item.wires.map(wire), ...item.demands.map(demand),
    ]);
  }
  for (const item of topology.wires) {
    const [address, a, b] = item.identity;
    const id = wire(item.identity);
    add("Link", id, wireLabels.get(id) ?? address, item, [
      node(a), node(b), ...(physicalByWire.get(id) ?? []),
    ]);
  }
  for (const item of topology.demands) {
    add("Demand", demand(item.address), item.address, item, [
      ...item.sources.map(node), ...item.destinations.map(node),
    ]);
  }
  return { objects, wireLabels };
}

function facts(entries) {
  return element("dl", { class: "case-facts" }, ...entries.flatMap(([label, amount]) =>
    [element("dt", {}, label), element("dd", { class: "value" }, amount)]));
}

function section(title, content) {
  return element("section", { class: "inspector-section" }, element("h3", {}, title), content);
}

function caseError(heading, detail, issues) {
  return element("section", { class: "case-diagnostic" },
    element("h1", {}, heading), element("p", {}, detail), issueDetails(issues));
}

function demandFacts(row) {
  return facts([
    ["Offered", exactText(row.offered)],
    ["Delivered", exactText(row.delivered)],
    ["Excused", exactText(row.excused)],
  ]);
}

export function violationText(item) {
  const { address, ends, from, to } = item.edge ?? {};
  const direction = from != null && to != null ? `${from} → ${to}`
    : from != null ? `from ${from}` : to != null ? `to ${to}` : ends?.join(" ↔ ");
  const scope = item.demands ?? (address == null ? "Aggregate"
    : direction ? `${address} (${direction})` : address);
  const label = {
    max_loss: "Loss",
    max_utilization: "Utilization",
    max_delay: "Offered share outside delay target",
  }[item.bound];
  const limitLabel = item.bound === "max_delay" ? "Allowed share" : "Limit";
  return `${label} · ${scope}: ${exactText(item.value)} · ${limitLabel} ${exactText(item.limit)}`;
}

export function targetFacts(targets) {
  const rows = [];
  for (const [label, limits] of [["Loss limit", targets.max_loss], ["Delay deadline", targets.max_delay]]) {
    if (limits === null) continue;
    if (!limits.length) rows.push([label, "No limits configured"]);
    for (const { demands, limit } of limits) {
      rows.push([`${label} · ${demands ?? "Aggregate"}`, exactText(limit)]);
    }
  }
  if (targets.max_utilization !== null) rows.push(["Utilization limit", exactText(targets.max_utilization)]);
  if (targets.delay_percentile !== null) rows.push(["Required percentile", exactText(targets.delay_percentile)]);
  return rows;
}

export function scaleFacts(scale) {
  const capped = scale.stop_reason === "up_to" || scale.stop_reason === "offer_range";
  const factor = scale.stop_reason === "unbounded" ? "Every multiple fits"
    : scale.factor === null ? "No scale fits"
    : capped ? `At least ${exactText(scale.factor)}` : exactText(scale.factor);
  const rows = [["Factor", factor]];
  if (scale.bound !== null) rows.push(["Search bound", exactText(scale.bound)]);
  rows.push(["Stop reason", scale.stop_reason]);
  return rows;
}

export function recordedSources(provenance) {
  return [
    ...(provenance?.input_files ?? []),
    ...(provenance?.build?.input_files ?? []),
  ];
}

function directionalEvidence(detail, wire) {
  const { effects } = detail.topology;
  const omitted = detail.navigation?.omitted;
  const missingLoad = omitted?.load_scopes || omitted?.load_directions
    ? "No load shown for this direction. Open More case evidence for additional load readings."
    : "No load recorded in this direction.";
  const itemKey = canonical(wire.identity);
  const layers = [
    ["down", "Down"], ["drop", "Drop"], ["hard_drain", "Hard drain"], ["soft_drain", "Soft drain"],
  ];
  return element("div", { class: "wire-directions" }, ...wire.directions.map(direction => {
    const [, from, to] = direction.identity;
    const directionKey = canonical(direction.identity);
    const status = effects ? layers.filter(([key]) => {
      const bucket = effects[key];
      return bucket.wires.some(identity => canonical(identity) === itemKey)
        || bucket.directions.some(identity => canonical(identity) === directionKey);
    }).map(([, label]) => label).join(" · ") : "";
    const loads = presentReading(detail.loads, scopes => {
      const loaded = scopes.flatMap(({ scope, directions }) => directions
        .filter(row => canonical(row.load_key) === canonical(direction.load_key))
        .map(row => [`Load · ${scope.kind} / ${scope.address}`, exactText(row.amount)]));
      return loaded.length ? facts(loaded) : null;
    }, missingLoad);
    return element("div", { class: "wire-direction" },
      element("h4", {}, `${from} → ${to}`),
      status ? element("p", { class: "wire-effect" }, status) : "",
      facts([["Capacity", exactText(direction.capacity)],
        ["Delay", direction.delay_status === "deferred" ? "Not requested" : exactText(direction.delay)]]),
      loads,
    );
  }));
}

export function mount(root, context) {
  const layout = createCaseLayout(root, context);
  const { rail, result, diagrams, inspector } = layout;
  const logical = mountTopology(diagrams, {
    layer: "logical", title: "Logical topology", signal: context.signal, onSelect: selectObject,
  });
  const physical = mountTopology(diagrams, {
    layer: "physical", title: "Physical topology", signal: context.signal,
    onSelect: selectObject,
  });
  const controls = diagrams.querySelector(".case-mode");
  const noPhysical = element("p", { class: "topology-empty case-muted", "data-layer": "physical" },
    "This model has no physical topology.");
  const legend = element("p", { class: "topology-legend case-muted" });
  diagrams.append(noPhysical, legend);
  let project;
  let rowId;
  let row;
  let outcome;
  let pending;
  let casePageRequest;
  let casePage;
  let casePageError;
  let selectedCase;
  let objectRequest;
  let objectBrowser;
  let objectScope = "all";
  let detail;
  let factsDetail;
  let factsPane;
  let objects;
  let chosenDemand;
  let currentOffset;
  let drawingReady = false;
  let focusOrigin;
  let objectPicker;
  let objectDetails;
  let notice;

  function selectObject(id, trigger = document.activeElement) {
    const fromDetails = objectDetails?.contains(trigger);
    if (!fromDetails) focusOrigin = trigger;
    if (detail?.navigation) {
      loadCase(context.selection, selectedCase, { focus: keyRef(id) }, true);
      return;
    }
    context.select({ object: id });
    if (fromDetails) objectDetails.querySelector("h3")?.focus({ preventScroll: true });
  }

  function relationLinks(ids, name = "related objects", labels = new Map()) {
    const known = Array.from(new Set(ids), id => ({
      id, label: objects.get(id)?.label ?? labels.get(id),
    })).filter(item => item.label);
    return objectLinks(known, name);
  }

  function objectLinks(known, name) {
    if (!known.length) return "";
    const visible = captions(known.map(item => item.label), detail.navigation ? 42 : Infinity);
    const buttons = known.map(({ id, label }, index) => {
      if (!id) return element("span", { class: "case-muted", title: label }, visible[index]);
      const button = element("button", {
        class: "object-link", type: "button", title: label, "aria-label": label,
      }, visible[index]);
      button.addEventListener("click", () => selectObject(id, button));
      return button;
    });
    const list = element("div", { class: "link-list" }, ...buttons);
    return buttons.length <= 8 ? list
      : element("details", { class: "link-disclosure" },
        element("summary", {}, `${buttons.length} ${name}`), list);
  }

  function orderedPhysical(entries) {
    return element("ol", { class: "object-results-list" }, ...entries.map(entry => {
      const { address, circuits } = entry;
      const id = objectKey("physical", address);
      const target = objects.has(id)
        ? element("button", { class: "object-link", type: "button", title: address, "aria-label": address },
          shortLabel(address, 42))
        : element("span", { class: "value" }, address);
      if (objects.has(id)) target.addEventListener("click", () => selectObject(id, target));
      return element("li", {}, target, Object.hasOwn(entry, "circuits")
        ? element("p", { class: "value" }, `Configured circuits: ${circuits ?? "Not specified"}`) : "");
    }));
  }

  function collectionDefaults(scope) {
    if (scope === "all") {
      objectBrowser.search.value = objectBrowser.global.query;
      objectBrowser.kind.value = objectBrowser.global.kind;
    } else {
      objectBrowser.search.value = "";
      const focus = detail.navigation.focus?.kind;
      objectBrowser.kind.value = scope === "affected" || focus === "node" || focus === "physical" ? "wire"
        : focus === "wire" ? "physical" : "all";
    }
  }

  function enterObjectScope(scope) {
    if (scope !== objectScope) {
      if (objectScope === "all") {
        objectBrowser.global = { query: objectBrowser.query, kind: objectBrowser.kindValue };
      }
      objectScope = scope;
      collectionDefaults(scope);
    }
    loadObjects();
  }

  function buildObjectBrowser() {
    const search = element("input", { id: "object-query", type: "search", maxlength: 1024 });
    const kind = element("select", { id: "object-kind", class: "object-picker" },
      ...[["all", "All objects"], ["node", "Nodes"], ["wire", "Links"], ["physical", "Physical"], ["demand", "Demands"]]
        .map(([value, name]) => element("option", { value }, name)));
    const form = element("form", { class: "object-search" },
      element("label", { class: "field-label", for: "object-query" }, "Find topology objects"), search,
      element("label", { class: "field-label", for: "object-kind" }, "Object type"), kind,
      element("button", { class: "action", type: "submit" }, "Find"));
    form.addEventListener("submit", event => { event.preventDefault(); loadObjects(); });
    kind.addEventListener("change", () => loadObjects());
    const scopes = new Map([
      ["all", "All objects"], ["related", "Related objects"], ["affected", "Affected links"],
    ].map(([scope, name]) => {
      const button = element("button", { class: "action", type: "button" }, name);
      button.addEventListener("click", () => enterObjectScope(scope));
      return [scope, button];
    }));
    const response = element("div", { class: "object-results" });
    const root = element("div", { class: "object-browser" }, form,
      element("div", { class: "case-page-actions" }, ...scopes.values()));
    return { root, search, kind, scopes, response, global: { query: "", kind: "all" } };
  }

  async function loadObjects(offset = 0, restoreFocus = false) {
    if (!detail?.navigation || !objectBrowser) return;
    objectRequest?.abort();
    objectRequest = new AbortController();
    const { signal } = objectRequest;
    const { search, kind, scopes, response } = objectBrowser;
    if (!restoreFocus) {
      objectBrowser.query = search.value;
      objectBrowser.kindValue = kind.value;
    }
    const { actionId } = document.activeElement?.dataset ?? {};
    const focus = detail.navigation.focus;
    const related = objectScope === "related" && focus;
    scopes.get("related").disabled = !focus;
    for (const [mode, button] of scopes) button.setAttribute("aria-pressed", String(mode === objectScope));
    response.setAttribute("aria-busy", "true");
    response.replaceChildren(element("p", { class: "case-muted", role: "status" }, "Finding objects…"));
    try {
      const page = await context.request("/objects", {
        row_id: rowId, question: detail.ref.question, case_index: detail.ref.offset,
        kind: objectBrowser.kindValue, query: objectBrowser.query, offset, limit: 32,
        ...(related ? { focus } : {}),
        ...(objectScope === "affected" ? { affected: true } : {}),
      }, { signal });
      if (signal.aborted) return;
      const previous = element("button", {
        class: "action", type: "button", "data-action-id": "previous",
      }, "Previous objects");
      const next = element("button", {
        class: "action", type: "button", "data-action-id": "next",
      }, "Next objects");
      previous.disabled = page.offset === 0;
      next.disabled = page.offset + page.items.length >= page.total;
      previous.addEventListener("click", () => loadObjects(Math.max(0, page.offset - 32), true));
      next.addEventListener("click", () => loadObjects(page.offset + page.items.length, true));
      const subject = related ? "Related objects" : objectScope === "affected" ? "Affected objects" : "Objects";
      const names = captions(page.items.map(({ label }) => label), 52);
      response.replaceChildren(element("p", { role: "status", class: "case-muted" }, `${subject} ${pageRange(page)}`),
        element("div", { class: "case-page-actions" }, previous, next),
        element("ul", { class: "object-results-list" }, ...page.items.map(({ ref, label }, index) => {
          const id = refKey(ref);
          const button = element("button", {
            class: "object-link", type: "button", title: label, "aria-label": label,
          }, names[index]);
          button.addEventListener("click", () => selectObject(id, button));
          return element("li", {}, button);
        })));
      if (restoreFocus) (actionId === "previous" && !previous.disabled ? previous
        : actionId === "next" && !next.disabled ? next : search).focus();
    } catch (error) {
      if (signal.aborted) return;
      if (staleEvidence(error)) {
        invalidateEvidence("Unable to find objects", error);
      } else {
        response.replaceChildren(caseError("Unable to find objects", error.message, error.issues));
      }
    } finally {
      if (!signal.aborted) response.removeAttribute("aria-busy");
    }
  }

  function drawInspector() {
    const selected = objects.get(context.selection.object);
    const highlighted = new Set(selected?.related ?? []);
    const seen = new Set();
    function routeParts(address) {
      if (seen.has(address)) return;
      seen.add(address);
      const key = objectKey("physical", address);
      highlighted.add(key);
      const route = objects.get(key);
      for (const segment of route?.value.segments ?? []) routeParts(segment);
    }
    if (selected?.kind === "Physical") routeParts(selected.value.address);
    const demand = objects.get(objectKey("demand", chosenDemand))?.value;
    const demandEnds = demand ? [...demand.sources, ...demand.destinations] : [];
    logical.highlight(selected?.id, highlighted, new Set(demandEnds.map(address => objectKey("node", address))));
    physical.highlight(selected?.id, highlighted);
    if (objectPicker) objectPicker.value = selected?.id ?? "";
    objectDetails.replaceChildren();
    if (!selected) return;

    const { kind, label, value, related } = selected;
    const close = detail.navigation
      ? element("button", { class: "action return-to-case", type: "button" }, "Return to case")
      : element("button", { class: "action detail-close", type: "button", "aria-label": "Clear object selection" }, "×");
    close.addEventListener("click", clearObject);
    objectDetails.append(element("div", { class: "object-heading" },
      element("div", {}, element("span", { class: "case-muted" }, kind), element("h3", { tabindex: "-1" }, label)),
      close));
    const focusDetails = detail.navigation?.focus_details;
    if (kind === "Physical") {
      if (value.length) objectDetails.append(facts([["Length", exactText(value.length)]]));
      if (focusDetails?.segments > 0) {
        objectDetails.append(section("Route segments", element("p", {},
          `${focusDetails.segments} configured segments. Open More case evidence for the full route in order.`)));
      } else if (!detail.navigation && value.segments.length) {
        objectDetails.append(section("Route segments", orderedPhysical(value.segments.map(address => ({ address })))));
      }
      if (value.wires.length) {
        objectDetails.append(section("Links using this route",
          relationLinks(value.wires.map(identity => objectKey("wire", ...identity)), "links")));
      }
    }
    if (kind === "Link") {
      objectDetails.append(directionalEvidence(detail, value));
      if (value.directions.some(direction => direction.delay_status === "deferred")) {
        const resolve = element("button", { class: "action", type: "button" }, "Resolve delay");
        resolve.addEventListener("click", () => loadCase(context.selection, selectedCase, {
          focus: keyRef(selected.id), resolve_delay: true,
        }, true), { once: true });
        objectDetails.append(resolve);
      }
      if (focusDetails?.carriers > 0) {
        objectDetails.append(section("Link carriers", element("p", {},
          `${focusDetails.carriers} configured carriers. Open More case evidence for the full list and circuit counts.`)));
      } else if (!detail.navigation && value.carriers.length) {
        objectDetails.append(section("Link carriers", orderedPhysical(value.carriers)));
      } else if (focusDetails?.carriers === 0 || !detail.navigation && !value.carriers.length) {
        objectDetails.append(element("p", { class: "case-muted" }, "No physical route assigned."));
      }
      const id = canonical(value.identity);
      const lost = detail.topology.effects?.circuit_losses
        .filter(loss => canonical(loss.wire) === id) ?? [];
      if (lost.length) objectDetails.append(section("Circuits down",
        facts(lost.map(entry => [entry.carrier ?? "Link", String(entry.down)]))));
    }
    if (kind === "Node" && !value.site) {
      objectDetails.append(element("p", { class: "case-muted" }, "No physical location assigned."));
    }
    if (kind === "Demand" && detail.demands.status === "observed") {
      const measurement = detail.demands.value.find(reading => reading.demand === value.address);
      if (measurement) {
        objectDetails.append(demandFacts(measurement), ...measurement.leaves.map(leaf =>
          element("p", { class: "value" }, `${leaf.sources.join(", ")} → ${leaf.destinations.join(", ")} · ${exactText(leaf.delivered)}`)));
      }
    }
    if (!detail.navigation) {
      const links = relationLinks(related);
      if (links) objectDetails.append(section("Related objects", links));
    }
  }

  function clearObject() {
    if (detail?.navigation) {
      objectRequest?.abort();
      if (objectScope !== "all") {
        objectScope = "all";
        collectionDefaults("all");
      }
      loadCase(context.selection, selectedCase, {}, true);
      return;
    }
    context.select({ object: null });
    const target = focusOrigin?.isConnected ? focusOrigin : objectPicker;
    target?.focus({ preventScroll: true });
    focusOrigin = null;
  }

  function drawCase() {
    const selected = detail.demands.value?.find(demand => demand.demand === chosenDemand);
    const demand = objects.get(objectKey("demand", chosenDemand))?.value;
    const endpoint = demand ? `${demand.sources.join(", ")} → ${demand.destinations.join(", ")}` : outcome.name;
    const heading = detail.navigation && selected ? `Demand ${selected.demand}` : endpoint;
    const headingText = detail.navigation ? shortLabel(heading, 54) : heading;
    const measure = selected ? element("p", { class: "case-measure" },
      exactText(selected.delivered, false), element("span", {}, ` of ${exactText(selected.offered)} delivered`)) : "";
    const verdict = outcome.verdict ? element("span", { class: `case-verdict${outcome.verdict === "violated" ? " case-tone-danger" : ""}` },
      `Question ${outcome.verdict}`) : "";
    result.replaceChildren(element("div", { class: "case-context" }, outcome.name, verdict),
      element("div", { class: "case-hero-line" },
        element("h1", { title: headingText === heading ? null : heading }, headingText), measure),
    );
    if (notice) result.append(element("p", { class: "case-muted" }, notice));
    if (detail.failure) result.append(element("p", { class: "case-tone-danger" }, detail.failure.message));
    if (detail.violations.length) {
      result.append(element("ul", { class: "case-witnesses", "aria-label": "Selected case violations" }, ...detail.violations.map(item =>
        element("li", {}, violationText(item)))));
    }
    const shownCauses = detail.navigation ? detail.causes.slice(0, 2) : detail.causes;
    const hiddenCauses = detail.causes.length - shownCauses.length;
    const causeLabels = new Map();
    const directions = new Map();
    const causeObjects = shownCauses.flatMap(({ element: target }) => {
      if (target.kind === "physical" || target.kind === "node") {
        const id = objectKey(target.kind, target.address);
        if (detail.navigation) causeLabels.set(id, target.address);
        return [id];
      }
      if (target.kind !== "link") return [];
      const matches = matchingCauseWires(detail.topology.wires, target);
      if (target.from == null && target.to == null) {
        return matches.map(({ identity }) => objectKey("wire", ...identity));
      }
      const label = causeDirectionLabel(target);
      const id = matches.length === 1 ? objectKey("wire", ...matches[0].identity) : null;
      directions.set(canonical([id, label]), { id, label });
      return [];
    });
    const effects = detail.topology.effects;
    const glyphs = ["down", "drop", "hard_drain", "soft_drain"].flatMap(kind => {
      if (!effects) return [];
      const links = effects[kind].wires.map(identity => objectKey("wire", ...identity));
      const directionLinks = effects[kind].directions.flatMap(([address, from, to]) =>
        detail.topology.wires.filter(({ identity }) => identity[0] === address
          && (identity[1] === from && identity[2] === to || identity[1] === to && identity[2] === from))
          .map(({ identity }) => objectKey("wire", ...identity)));
      return [...links, ...directionLinks];
    });
    const affectedIds = new Set(glyphs);
    const affected = detail.navigation ? "" : relationLinks(affectedIds, "affected links");
    const causesOmitted = hiddenCauses + (detail.navigation?.omitted.causes ?? 0);
    if (shownCauses.length || causesOmitted || detail.navigation?.affected_wires) {
      const causes = new Set(shownCauses.map(cause => `${cause.failure} · ${cause.effect}`));
      result.append(element("div", { class: "case-cause-row" },
        causes.size ? element("strong", {}, "Cause") : "",
        ...Array.from(causes, cause => element("span", {}, cause)),
        causesOmitted ? element("span", { class: "case-muted" },
          `${causesOmitted} more ${causesOmitted === 1 ? "cause" : "causes"} in More case evidence`) : "",
        relationLinks(causeObjects.filter(id => !affectedIds.has(id)), "cause objects", causeLabels),
        objectLinks([...directions.values()], "cause directions"),
        affected?.tagName === "DIV" ? element("strong", {}, "Affected links") : "",
        affected,
        detail.navigation?.affected_wires ? element("span", { class: "case-muted" },
          `Links with an outage: ${detail.navigation.affected_wires}`) : "",
      ));
    }

    inspector.replaceChildren(element("h2", {}, "Case details"));
    if (selected) {
      if (detail.demands.value.length > 1) {
        const picker = element("select", { class: "case-picker", "aria-label": "Demand" },
          ...detail.demands.value.map(row => element("option", { value: row.demand }, row.demand)));
        picker.value = selected.demand;
        picker.addEventListener("change", () => {
          chosenDemand = picker.value;
          drawCase();
          inspector.querySelector("select[aria-label='Demand']").focus();
        });
        inspector.append(picker);
      }
      inspector.append(section(selected.demand, demandFacts(selected)));
    } else if (detail.kind === "max_flow") {
      inspector.append(section("Maximum flow", presentReading(detail.pairs, pairs => pairs.length
        ? facts(pairs.map(pair => [`${pair.sources.join(", ")} → ${pair.destinations.join(", ")}`, exactText(pair.flow)])) : null)));
    } else if (detail.kind === "max_scale") {
      inspector.append(section("Scale", presentReading(detail.scale, scale => facts(scaleFacts(scale)))));
    } else {
      inspector.append(section("Delivery", presentReading(detail.demands, () => null, "No demand readings.")));
    }
    if (detail.targets) {
      const targets = targetFacts(detail.targets);
      if (targets.length) inspector.append(section("Configured targets", facts(targets)));
    }
    if (detail.delay_within.status !== "inapplicable") inspector.append(section("Delay bound", presentReading(detail.delay_within, groups => groups.length
      ? element("div", {}, ...groups.map(group => element("p", { class: "value" }, group.refusal?.message
        ?? `${group.key ? `${group.key} · ` : ""}${exactText(group.within)} within ${exactText(group.limit)} · ${exactText(group.offered)} offered`)))
      : null)));
    if (detail.navigation) {
      objectPicker = null;
      objectDetails = element("div", { class: "object-details" });
      inspector.append(objectBrowser.root, objectDetails, objectBrowser.response);
    } else {
      const groups = new Map();
      for (const item of objects.values()) {
        if (!groups.has(item.kind)) groups.set(item.kind, []);
        groups.get(item.kind).push(element("option", { value: item.id }, item.label));
      }
      objectPicker = element("select", { class: "object-picker", id: "case-object" },
        element("option", { value: "" }, "Select an object"),
        ...Array.from(groups, ([label, options]) => element("optgroup", { label }, ...options)));
      objectPicker.addEventListener("change", () => selectObject(objectPicker.value || null, objectPicker));
      objectDetails = element("div", { class: "object-details" });
      inspector.append(element("label", { class: "field-label", for: "case-object" }, "Topology objects"),
        objectPicker, objectDetails);
    }
    if (factsDetail !== detail) {
      factsDetail = detail;
      const rendered = detail;
      const evidence = hiddenCauses ? {
        ...detail, navigation: {
          ...detail.navigation, omitted: { ...detail.navigation.omitted, causes: causesOmitted },
        },
      } : detail;
      factsPane = caseFacts(context, rowId, evidence, error => {
        if (detail !== rendered) return;
        invalidateEvidence("Unable to read case evidence", error);
      });
    }
    inspector.append(factsPane);
    const metadata = [[detail.weight_kind === "occurrences" ? "Occurrences" : "Chance", exactText(detail.weight)]];
    if (detail.ref.state.length) metadata.push(["Maintenance", stateName(detail.ref.state)]);
    inspector.append(element("details", { class: "case-provenance" },
      element("summary", {}, "Case metadata"), facts(metadata)));
    const provenance = row.provenance;
    if (provenance || row.content_sha256 || row.reuse_refusal) {
      const files = recordedSources(provenance).map(file => element("li", {},
        element("span", {}, `${file.kind} · ${file.path}`),
        element("small", { class: "value" }, file.sha256)));
      inspector.append(element("details", { class: "case-provenance" },
        element("summary", {}, "Recorded sources"),
        files.length ? element("ul", {}, ...files) : "",
        row.content_sha256 ? facts([["Run digest", row.content_sha256]]) : "",
        row.reuse_refusal ? element("p", { class: "case-muted" }, row.reuse_refusal) : "",
      ));
    }
    drawInspector();
  }

  function clearCase() {
    objectRequest?.abort();
    objectBrowser = null;
    objectScope = "all";
    diagrams.hidden = true;
    inspector.hidden = true;
    inspector.replaceChildren();
    detail = null;
    factsDetail = null;
    factsPane = null;
    objectPicker = null;
    objectDetails = null;
  }

  function invalidateEvidence(heading, error) {
    pending?.abort();
    casePageRequest?.abort();
    casePageRequest = null;
    clearCase();
    row = null;
    outcome = null;
    casePage = null;
    selectedCase = null;
    currentOffset = null;
    drawingReady = false;
    chosenDemand = null;
    objects = null;
    focusOrigin = null;
    notice = null;
    rail.replaceChildren();
    context.select({ case: null, time: null, object: null });
    result.replaceChildren(caseError(heading, error.message, error.issues));
    context.status("Run open failed", { error: true });
  }

  function chooseCase(item) {
    casePageRequest?.abort();
    context.select({ case: item ? { row: rowId, ...item } : { row: rowId }, time: null, object: null });
  }

  async function loadCasePage(offset, jump = false) {
    const question = outcome;
    casePageRequest?.abort();
    const operation = new AbortController();
    casePageRequest = operation;
    casePageError = null;
    const { signal } = operation;
    try {
      const page = await context.request("/cases", {
        row_id: rowId, question: question.name, offset,
      }, { signal });
      if (signal.aborted) return;
      const chosen = jump ? page.items.find(item => item.ref.offset === offset) : page.items[0];
      if (!chosen) throw new Error("The requested case was not returned.");
      casePage = page;
      casePageRequest = null;
      if (chosen.ref.offset === currentOffset) drawRail(question, chosen);
      chooseCase(chosen);
    } catch (error) {
      if (signal.aborted) return;
      casePageRequest = null;
      casePageError = error;
      if (staleEvidence(error)) {
        invalidateEvidence("Unable to open cases", error);
        return;
      }
      drawRail(question, selectedCase);
    }
  }

  function drawPagedCaseRail(selected) {
    const page = casePage;
    const picks = element("select", { id: "case-selection", class: "case-picker" },
      element("option", { value: "" }, "Choose a case"),
      ...page.items.map(item => {
        const study = item.ref.study ?? "Default study";
        const cause = causePreview(item);
        const more = item.causes_omitted ? ` · ${item.causes_omitted} more causes` : "";
        return element("option", {
          value: item.ref.offset,
          title: `${item.ref.offset} · ${study} · ${caseName(item)}${more}`,
        }, `${item.ref.offset} · ${shortLabel(study, 28)} · Case ${item.ref.index} · ${cause}`);
      }));
    picks.value = selected?.ref.offset ?? "";
    picks.addEventListener("change", () => {
      const item = page.items.find(item => String(item.ref.offset) === picks.value);
      if (item) chooseCase(item);
    });

    const offset = element("input", {
      id: "case-offset", type: "number", min: 0, max: page.total - 1, step: 1, required: "",
    });
    offset.value = selected?.ref.offset ?? page.offset;
    const go = element("button", { id: "case-go", type: "submit", class: "action" }, "Go to case");
    const jump = element("form", { class: "case-jump" },
      element("label", { class: "field-label", for: "case-offset" }, "Case offset"), offset, go);
    jump.addEventListener("submit", event => {
      event.preventDefault();
      loadCasePage(offset.valueAsNumber, true);
    });

    const previous = element("button", { id: "case-previous", type: "button", class: "action" }, "Previous cases");
    const next = element("button", { id: "case-next", type: "button", class: "action" }, "Next cases");
    previous.disabled = page.offset === 0;
    next.disabled = page.offset + page.items.length >= page.total;
    previous.addEventListener("click", () => loadCasePage(Math.max(0, page.offset - 32)));
    next.addEventListener("click", () => loadCasePage(page.offset + page.items.length));
    rail.append(
      element("label", { class: "field-label", for: "case-selection" }, "Case"), picks,
      selected ? element("p", { class: "case-page-selection" },
        `Selected offset ${selected.ref.offset}`,
        selected.ref.index !== selected.ref.offset ? ` · Case ${selected.ref.index}` : "",
        ` · ${causePreview(selected)}`,
        selected.ref.study ? ` · ${shortLabel(selected.ref.study, 26)}` : "",
        selected.ref.state.length ? ` · ${shortLabel(stateName(selected.ref.state), 38)}` : "") : "",
      element("p", { class: "case-muted case-page-status", role: "status" }, caseOffsetRange(page)),
      element("div", { class: "case-page-actions" }, previous, next), jump,
    );
    if (casePageError) rail.append(element("div", { class: "case-page-status", role: "alert" },
      element("p", {}, casePageError.message), issueDetails(casePageError.issues)));
  }

  function drawRail(question, selected) {
    const focused = document.activeElement?.id;
    const previousList = rail.querySelector(".case-list-rows");
    const scrollTop = previousList?.dataset.question === question.name ? previousList.scrollTop : 0;
    const questions = element("select", { id: "case-question", class: "case-picker" },
      ...row.questions.map(item => element("option", { value: item.name }, item.name)));
    questions.value = question.name;
    questions.addEventListener("change", () => context.select({ question: questions.value, case: null, time: null, object: null }));
    rail.replaceChildren(element("h2", {}, "Evidence"),
      element("label", { class: "field-label", for: "case-question" }, "Question"),
      questions,
    );
    if (question.cases_paged) {
      rail.toggleAttribute("data-paged", true);
      drawPagedCaseRail(selected);
      const control = focused && document.getElementById(focused);
      if (control && rail.contains(control) && !control.disabled) control.focus();
      else if (focused?.startsWith("case-")) (rail.querySelector("#case-selection") ?? questions).focus();
      return;
    }
    rail.removeAttribute("data-paged");
    const studies = new Map();
    for (const item of question.cases) {
      const group = canonical([item.ref.study, item.ref.state]);
      if (!studies.has(group)) studies.set(group, []);
      studies.get(group).push(item);
    }

    if (studies.size) {
      const groups = element("div", { class: "case-list-rows" });
      const picker = element("select", { id: "case-selection", class: "case-picker case-narrow-picker" },
        element("option", { value: "" }, "Choose a case"));
      for (const items of studies.values()) {
        const { study, state } = items[0].ref;
        const name = study ?? "Default study";
        const studyId = `case-study-${items[0].ref.offset}`;
        const stateId = `${studyId}-state`;
        const description = state.length ? `${studyId} ${stateId}` : studyId;
        const options = element("optgroup", { label: `${name} · ${stateName(state)}` });
        const list = element("ul", { class: "case-options" });
        for (const item of items) {
          const id = `case-option-${item.ref.offset}`;
          const choice = element("input", {
            id, type: "radio", name: "evidence-case", "aria-label": caseName(item), class: "visually-hidden",
            "aria-describedby": description,
          });
          choice.checked = selected?.ref.offset === item.ref.offset;
          choice.addEventListener("change", () => chooseCase(item));
          list.append(element("li", {},
            element("label", { class: "case-option", for: id }, choice,
              element("span", { class: "case-option-name" }, caseDescription(item)),
              element("span", { class: "case-option-index", "aria-hidden": "true" }, `#${item.ref.index}`),
            )));
          options.append(element("option", { value: item.ref.offset }, caseName(item)));
        }
        groups.append(element("div", { class: "case-study" },
          element("h3", { id: studyId }, name),
          state.length ? element("p", { id: stateId }, stateName(state)) : "", list));
        picker.append(options);
      }
      picker.value = selected?.ref.offset ?? "";
      picker.addEventListener("change", () => chooseCase(
        question.cases.find(item => String(item.ref.offset) === picker.value)));
      rail.append(
        element("fieldset", { class: "case-list" },
          element("legend", { class: "field-label" }, "Case"), groups),
        element("label", { class: "field-label case-narrow-label", for: "case-selection" }, "Case"),
        picker,
      );
      groups.scrollTop = scrollTop;
      groups.dataset.question = question.name;
    }
    if (focused === "case-question" || focused === "case-selection" || focused?.startsWith("case-option-")) {
      (document.getElementById(focused) ?? questions).focus();
    }
  }

  function stopRequest() {
    pending?.abort();
    pending = new AbortController();
    return pending.signal;
  }

  async function loadCase(selection, selected, options = {}, keepBrowser = false) {
    const signal = stopRequest();
    const oldFocus = detail?.navigation?.focus;
    if (!keepBrowser) clearCase();
    else if (objectScope === "related" && canonical(options.focus) !== canonical(oldFocus)) objectRequest?.abort();
    result.replaceChildren(element("h1", {}, outcome.name),
      element("p", { class: "case-muted", role: "status" }, "Opening case…"));
    try {
      const payload = await context.request("/case", {
        row_id: rowId, question: outcome.name, case_index: selected.ref.offset, ...options,
      }, { signal });
      if (signal.aborted) return;
      if (canonical(payload.ref) !== canonical(selected.ref)) {
        throw new Error("The returned case has a different identity.");
      }
      if (options.focus && canonical(options.focus) !== canonical(payload.navigation?.focus)) {
        throw new Error("The returned object has a different identity.");
      }
      detail = payload;
      const index = objectIndex(payload.topology, Boolean(payload.navigation));
      objects = index.objects;
      const focus = payload.navigation?.focus;
      if (focus?.kind === "demand" && detail.demands.value?.some(demand => demand.demand === focus.id)) {
        chosenDemand = focus.id;
      }
      if (!detail.demands.value?.some(demand => demand.demand === chosenDemand)) {
        chosenDemand = detail.demands.value?.[0]?.demand ?? null;
      }
      const start = objects.get(objectKey("demand", chosenDemand))?.value.sources[0];
      const graph = projectDrawing(detail.topology, detail.causes, start, detail.loads, index.wireLabels);
      const focusId = focus ? refKey(focus) : null;
      const anchors = focusId ? [focusId, ...(objects.get(focusId)?.related ?? [])] : [];
      const physicalGraph = payload.navigation ? physicalDrawingFocus(graph.physical, anchors) : graph.physical;
      const outsideDrawing = graph.physical.nodes.length + graph.physical.edges.length -
        physicalGraph.nodes.length - physicalGraph.edges.length;
      legend.replaceChildren(
        ...(payload.topology.effects === null ? [element("span", { class: "legend-unavailable" }, "Case effects unavailable")] : []),
        ...(graph.scope ? [element("span", { class: "legend-load" }, `Observed load · ${graph.scope.kind} / ${graph.scope.address}`)] : []),
        ...([...graph.logical.edges, ...graph.physical.edges].some(edge => edge.cuts.length)
          ? [element("span", { class: "legend-cut" }, "Down")] : []),
      );
      if (payload.navigation) {
        const labels = { nodes: "nodes", wires: "wires", physical: "physical objects", demands: "demands" };
        const counts = Object.entries(payload.navigation.omitted).filter(([, omitted]) => omitted > 0)
          .map(([name, omitted]) => `${omitted} ${labels[name] ?? name.replaceAll("_", " ")} omitted`);
        legend.append(element("span", { class: "topology-coverage" },
          ["Focused topology", ...counts,
            ...(outsideDrawing ? [`${outsideDrawing} physical graph objects outside the drawing`] : [])].join(" · ")));
      }
      legend.hidden = !legend.childElementCount;
      const focusChanged = canonical(oldFocus) !== canonical(focus);
      const reset = !drawingReady || Boolean(payload.navigation && focusChanged);
      diagrams.hidden = false;
      inspector.hidden = false;
      const hasPhysical = physicalGraph.nodes.length > 0;
      const physicalElsewhere = !hasPhysical && Boolean(payload.navigation?.counts.physical || payload.navigation?.omitted.physical);
      noPhysical.textContent = physicalElsewhere ? "No physical objects in this neighborhood."
        : "This model has no physical topology.";
      const hasLogical = graph.logical.nodes.length > 0;
      diagrams.querySelector(".topology[data-layer='physical']").hidden = !hasPhysical;
      diagrams.querySelector(".topology[data-layer='logical']").hidden = !hasLogical;
      controls.hidden = !hasLogical;
      noPhysical.hidden = hasPhysical;
      if (!hasLogical || focusChanged && focus?.kind === "physical" && hasPhysical) {
        layout.diagramMode("physical");
      } else if (focusChanged && focus) {
        layout.diagramMode("logical");
      }
      const focused = Boolean(payload.navigation);
      logical.render(graph.logical, graph.logicalStart, { reset, focused });
      physical.render(physicalGraph, graph.physicalStart, { reset, focused });
      drawingReady = true;
      const initializeObjects = Boolean(payload.navigation && !objectBrowser);
      if (initializeObjects) objectBrowser = buildObjectBrowser();
      drawCase();
      const resolved = Object.freeze({ row: rowId, ...selected });
      const initialPhysical = payload.causes.find(cause => cause.element.kind === "physical")?.element.address;
      const initialObject = initialPhysical == null ? null : objectKey("physical", initialPhysical);
      const object = payload.navigation ? focus ? refKey(focus) : null
        : objects.has(selection.object) ? selection.object : initialObject;
      context.select({ question: outcome.name, case: resolved, time: null, object });
      const changedRelated = objectScope === "related" && focusChanged;
      if (changedRelated) collectionDefaults("related");
      if (initializeObjects || keepBrowser && !options.focus || changedRelated) loadObjects();
      if (keepBrowser) {
        const target = options.focus ? objectDetails.querySelector("h3") : objectBrowser?.search;
        target?.focus({ preventScroll: true });
      }
      context.status("");
    } catch (error) {
      if (signal.aborted) return;
      if (staleEvidence(error)) {
        invalidateEvidence("Unable to open case", error);
        return;
      }
      clearCase();
      result.replaceChildren(caseError("Unable to open case", error.message, error.issues));
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", () => loadCase(context.selection, selected, options, keepBrowser), { once: true });
      result.append(retry);
      context.status("Case open failed", { error: true });
    }
  }

  function showQuestion(selection) {
    const priorOutcome = outcome;
    outcome = row.questions.find(question => question.name === selection.question) ?? row.questions[0];
    if (!outcome) {
      stopRequest();
      clearCase();
      rail.replaceChildren();
      result.replaceChildren(caseError(row.row ?? "No questions", row.reason ?? "No questions were recorded.", row.issues));
      return;
    }
    if (priorOutcome !== outcome) {
      casePageRequest?.abort();
      casePageRequest = null;
      casePageError = null;
      casePage = outcome.cases_paged
        ? { offset: 0, total: outcome.case_count, items: outcome.cases } : null;
    }
    let selected;
    const requested = selection.case;
    if (requested?.row === rowId && requested.ref?.question === outcome.name) {
      selected = casePage ? requested
        : outcome.cases.find(item => canonical(item.ref) === canonical(requested.ref));
    } else if (requested?.row === rowId && requested.question === outcome.name) {
      selected = (casePage?.items ?? outcome.cases).find(item => item.ref.offset === requested.offset);
      if (!selected && casePage && !casePageRequest && priorOutcome !== outcome) {
        if (requested.offset >= 0 && requested.offset < casePage.total) loadCasePage(requested.offset, true);
      }
    } else if (requested?.ref) {
      selected = !casePage && correspondingCase(outcome.cases, requested);
      if (!selected) notice = "The selected case has no unique match in this variant. Choose a case.";
    } else if (!requested) {
      selected = outcome.cases[0];
    }
    selectedCase = selected;
    if (!selected || priorOutcome !== outcome || currentOffset !== selected.ref.offset) {
      drawRail(outcome, selected);
    }
    if (selected) {
      notice = null;
      if (priorOutcome === outcome && currentOffset === selected.ref.offset) {
        if (detail) drawInspector();
        return;
      }
      currentOffset = selected.ref.offset;
      loadCase(selection, selected);
      return;
    }
    currentOffset = null;
    stopRequest();
    clearCase();
    const text = outcome.reason ?? notice ?? (outcome.time_studies.length
      ? "This question records a time study." : "Choose a case to open its evidence.");
    result.replaceChildren(caseError(outcome.name, text, outcome.issues));
    const firstTimeRun = outcome.time_studies.find(study => study.runs.length)?.runs[0];
    if (firstTimeRun && context.hasView("timeline")) {
      const { study_index, run_index } = firstTimeRun.ref;
      const timeline = element("button", { class: "action", type: "button" }, "Open timeline");
      timeline.addEventListener("click", () => context.navigate("timeline", {
        question: outcome.name, case: null, time: { study_index, run_index }, object: null,
      }));
      result.append(timeline);
    }
  }

  async function update(selection) {
    if (context.project === project && selection.row === rowId) {
      if (row) showQuestion(selection);
      return;
    }
    project = context.project;
    rowId = selection.row;
    row = null;
    outcome = null;
    casePageRequest?.abort();
    casePageRequest = null;
    selectedCase = null;
    casePage = null;
    currentOffset = null;
    drawingReady = false;
    chosenDemand = null;
    notice = null;
    const signal = stopRequest();
    clearCase();
    rail.replaceChildren();
    if (!rowId) {
      if (project?.job?.status === "running" || project?.job?.status === "cancelling") {
        result.replaceChildren(
          element("h1", {}, "Preparing evidence"),
          element("p", { class: "case-muted" }, "Results appear after publication."),
        );
      } else {
        result.replaceChildren(caseError("No runs open", "Open a published run in Project."));
      }
      context.status("");
      return;
    }
    result.replaceChildren(element("p", { class: "case-muted", role: "status" }, "Opening run…"));
    try {
      const payload = await context.request(`/rows/${encodeURIComponent(rowId)}`, undefined, { signal });
      if (signal.aborted) return;
      const announced = context.project.rows.find(item => item.id === rowId);
      if (payload.id !== rowId || announced?.content_sha256 && announced.content_sha256 !== payload.content_sha256) {
        throw new Error("The returned run is a different checked publication. Reopen the run.");
      }
      row = payload;
      showQuestion(context.selection);
    } catch (error) {
      if (signal.aborted) return;
      if (staleEvidence(error)) {
        invalidateEvidence("Unable to open run", error);
        return;
      }
      result.replaceChildren(caseError("Unable to open run", error.message, error.issues));
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", () => { rowId = undefined; update(context.selection); }, { once: true });
      result.append(retry);
      context.status("Run open failed", { error: true });
    }
  }

  root.addEventListener("keydown", event => {
    if (event.key === "Escape" && context.selection.object) {
      clearObject();
      event.preventDefault();
    }
  }, { signal: context.signal });
  context.onSelectionChange(update);
  update(context.selection);
  return () => {
    pending?.abort();
    casePageRequest?.abort();
    objectRequest?.abort();
  };
}
