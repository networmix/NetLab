import { element, exactText, issueDetails } from "./dom.js";
import { mountTopology, objectKey, projectDrawing, wireDisplayLabels } from "./topology.js";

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
  if (!previous?.ref) return null;
  const { question, study, state, index } = previous.ref;
  const identity = canonical([question, study, state, index, previous.causes]);
  const matches = cases.filter(({ ref, causes }) =>
    canonical([ref.question, ref.study, ref.state, ref.index, causes]) === identity);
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

export function objectIndex(topology) {
  const objects = new Map();
  const physicalByWire = new Map();
  const wireLabels = wireDisplayLabels(topology.wires);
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
    }, "No load recorded in this direction.");
    return element("div", { class: "wire-direction" },
      element("h4", {}, `${from} → ${to}`),
      status ? element("p", { class: "wire-effect" }, status) : "",
      facts([["Capacity", exactText(direction.capacity)], ["Delay", exactText(direction.delay)]]),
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
  let detail;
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
    context.select({ object: id });
    if (fromDetails) objectDetails.querySelector("h3")?.focus({ preventScroll: true });
  }

  function relationLinks(ids, name = "related objects") {
    const buttons = [];
    for (const id of new Set(ids)) {
      if (!objects.has(id)) continue;
      const item = objects.get(id);
      const button = element("button", { class: "object-link", type: "button", title: item.kind }, item.label);
      button.addEventListener("click", () => selectObject(id, button));
      buttons.push(button);
    }
    if (!buttons.length) return "";
    const list = element("div", { class: "link-list" }, ...buttons);
    return buttons.length <= 8 ? list
      : element("details", { class: "link-disclosure" },
        element("summary", {}, `${buttons.length} ${name}`), list);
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
    objectPicker.value = selected?.id ?? "";
    objectDetails.replaceChildren();
    if (!selected) return;

    const { kind, label, value, related } = selected;
    const close = element("button", { class: "action detail-close", type: "button", "aria-label": "Clear object selection" }, "×");
    close.addEventListener("click", clearObject);
    objectDetails.append(element("div", { class: "object-heading" },
      element("div", {}, element("span", { class: "case-muted" }, kind), element("h3", { tabindex: "-1" }, label)),
      close));
    if (kind === "Physical") {
      if (value.length) objectDetails.append(facts([["Length", exactText(value.length)]]));
      if (value.segments.length) {
        objectDetails.append(section("Route segments", relationLinks(value.segments.map(address => objectKey("physical", address)))));
      }
      if (value.wires.length) {
        objectDetails.append(section("Links using this route",
          relationLinks(value.wires.map(identity => objectKey("wire", ...identity)), "links")));
      }
    }
    if (kind === "Link") {
      objectDetails.append(directionalEvidence(detail, value));
      if (!value.carriers.length) objectDetails.append(element("p", { class: "case-muted" }, "No physical route assigned."));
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
    const links = relationLinks(related);
    if (links) objectDetails.append(section("Related objects", links));
  }

  function clearObject() {
    context.select({ object: null });
    const target = focusOrigin?.isConnected ? focusOrigin : objectPicker;
    target?.focus({ preventScroll: true });
    focusOrigin = null;
  }

  function drawCase() {
    const selected = detail.demands.value?.find(demand => demand.demand === chosenDemand);
    const demand = objects.get(objectKey("demand", chosenDemand))?.value;
    const endpoint = demand ? `${demand.sources.join(", ")} → ${demand.destinations.join(", ")}` : outcome.name;
    const measure = selected ? element("p", { class: "case-measure" },
      exactText(selected.delivered, false), element("span", {}, ` of ${exactText(selected.offered)} delivered`)) : "";
    const verdict = outcome.verdict ? element("span", { class: `case-verdict${outcome.verdict === "violated" ? " case-tone-danger" : ""}` },
      `Question ${outcome.verdict}`) : "";
    result.replaceChildren(element("div", { class: "case-context" }, outcome.name, verdict),
      element("div", { class: "case-hero-line" }, element("h1", {}, endpoint), measure),
    );
    if (notice) result.append(element("p", { class: "case-muted" }, notice));
    if (detail.failure) result.append(element("p", { class: "case-tone-danger" }, detail.failure.message));
    if (detail.violations.length) {
      result.append(element("ul", { class: "case-witnesses", "aria-label": "Selected case violations" }, ...detail.violations.map(item =>
        element("li", {}, violationText(item)))));
    }
    const causeObjects = detail.causes.flatMap(({ element: target }) => {
      if (target.kind === "physical" || target.kind === "node") return [objectKey(target.kind, target.address)];
      if (target.kind !== "link") return [];
      return detail.topology.wires.filter(({ identity }) => identity[0] === target.address
        && (!target.ends || canonical(identity.slice(1)) === canonical(target.ends)))
        .map(({ identity }) => objectKey("wire", ...identity));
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
    const affected = relationLinks(affectedIds, "affected links");
    if (detail.causes.length) {
      const causes = new Set(detail.causes.map(cause => `${cause.failure} · ${cause.effect}`));
      result.append(element("div", { class: "case-cause-row" },
        element("strong", {}, "Cause"),
        ...Array.from(causes, cause => element("span", {}, cause)),
        relationLinks(causeObjects.filter(id => !affectedIds.has(id)), "cause objects"),
        affected?.tagName === "DIV" ? element("strong", {}, "Affected links") : "",
        affected,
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
    const caseFacts = [[detail.weight_kind === "occurrences" ? "Occurrences" : "Chance", exactText(detail.weight)]];
    if (detail.ref.state.length) caseFacts.push(["Maintenance", stateName(detail.ref.state)]);
    inspector.append(element("details", { class: "case-provenance" },
      element("summary", {}, "Case metadata"), facts(caseFacts)));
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
    diagrams.hidden = true;
    inspector.hidden = true;
    inspector.replaceChildren();
    detail = null;
    objectPicker = null;
    objectDetails = null;
  }

  function drawRail(question, selected) {
    const focused = document.activeElement?.id;
    const previousList = rail.querySelector(".case-list-rows");
    const scrollTop = previousList?.dataset.question === question.name ? previousList.scrollTop : 0;
    const questions = element("select", { id: "case-question", class: "case-picker" },
      ...row.questions.map(item => element("option", { value: item.name }, item.name)));
    questions.value = question.name;
    questions.addEventListener("change", () => context.select({ question: questions.value, case: null, time: null, object: null }));
    const studies = new Map();
    for (const item of question.cases) {
      const group = canonical([item.ref.study, item.ref.state]);
      if (!studies.has(group)) studies.set(group, []);
      studies.get(group).push(item);
    }

    function choose(item) {
      context.select({ case: item ? { row: rowId, ...item } : { row: rowId }, time: null, object: null });
    }

    rail.replaceChildren(element("h2", {}, "Evidence"),
      element("label", { class: "field-label", for: "case-question" }, "Question"),
      questions,
    );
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
          choice.addEventListener("change", () => choose(item));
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
      picker.addEventListener("change", () => choose(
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

  async function loadCase(selection, selected) {
    const signal = stopRequest();
    clearCase();
    result.replaceChildren(element("h1", {}, outcome.name),
      element("p", { class: "case-muted", role: "status" }, "Opening case…"));
    try {
      const payload = await context.request("/case", {
        row_id: rowId, question: outcome.name, case_index: selected.ref.offset,
      }, { signal });
      if (signal.aborted) return;
      if (canonical(payload.ref) !== canonical(selected.ref)) {
        throw new Error("The returned case has a different identity.");
      }
      detail = payload;
      const index = objectIndex(payload.topology);
      objects = index.objects;
      if (!detail.demands.value?.some(demand => demand.demand === chosenDemand)) {
        chosenDemand = detail.demands.value?.[0]?.demand ?? null;
      }
      const start = objects.get(objectKey("demand", chosenDemand))?.value.sources[0];
      const graph = projectDrawing(detail.topology, detail.causes, start, detail.loads, index.wireLabels);
      legend.replaceChildren(
        ...(payload.topology.effects === null ? [element("span", { class: "legend-unavailable" }, "Case effects unavailable")] : []),
        ...(graph.scope ? [element("span", { class: "legend-load" }, `Observed load · ${graph.scope.kind} / ${graph.scope.address}`)] : []),
        ...([...graph.logical.edges, ...graph.physical.edges].some(edge => edge.cuts.length)
          ? [element("span", { class: "legend-cut" }, "Down")] : []),
      );
      legend.hidden = !legend.childElementCount;
      const reset = !drawingReady;
      diagrams.hidden = false;
      inspector.hidden = false;
      const hasPhysical = graph.physical.nodes.length > 0;
      const hasLogical = graph.logical.nodes.length > 0;
      diagrams.querySelector(".topology[data-layer='physical']").hidden = !hasPhysical;
      diagrams.querySelector(".topology[data-layer='logical']").hidden = !hasLogical;
      controls.hidden = !hasLogical;
      noPhysical.hidden = hasPhysical;
      if (!hasLogical) layout.diagramMode("physical");
      logical.render(graph.logical, graph.logicalStart, { reset });
      physical.render(graph.physical, graph.physicalStart, { reset });
      drawingReady = true;
      drawCase();
      const resolved = Object.freeze({ row: rowId, ...selected });
      const initialPhysical = payload.causes.find(cause => cause.element.kind === "physical")?.element.address;
      const initialObject = initialPhysical == null ? null : objectKey("physical", initialPhysical);
      const object = objects.has(selection.object) ? selection.object : initialObject;
      context.select({ question: outcome.name, case: resolved, time: null, object });
      context.status("");
    } catch (error) {
      if (signal.aborted) return;
      clearCase();
      result.replaceChildren(caseError("Unable to open case", error.message, error.issues));
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", () => loadCase(context.selection, selected), { once: true });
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
    let selected;
    const requested = selection.case;
    if (requested?.row === rowId && requested.ref?.question === outcome.name) {
      selected = outcome.cases.find(item => canonical(item.ref) === canonical(requested.ref));
    } else if (requested?.row === rowId && requested.question === outcome.name) {
      selected = outcome.cases.find(item => item.ref.offset === requested.offset);
    } else if (requested?.ref) {
      selected = correspondingCase(outcome.cases, requested);
      if (!selected) notice = "The selected case has no unique match in this variant. Choose a case.";
    } else if (!requested) {
      selected = outcome.cases[0];
    }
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
  return () => pending?.abort();
}
