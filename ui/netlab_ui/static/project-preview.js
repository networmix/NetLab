import { objectIndex } from "./cases.js";
import { element, exactText } from "./dom.js";
import { sameInputs } from "./project-evidence.js";
import { mountTopology, objectKey, projectDrawing } from "./topology.js";

const countLabels = { nodes: "Nodes", wires: "Links", demands: "Demands", physical: "Physical objects" };
const objectLabels = { nodes: "Node", wires: "Link", demands: "Demand", physical: "Physical object" };
const objects = Object.keys(objectLabels);
const exact = value => value == null ? null : [value.exact, value.unit];
const equal = (left, right) => JSON.stringify(left) === JSON.stringify(right);
const wireName = ([name, from, to]) => `${name} · ${from} ↔ ${to}`;
const list = (items, display) => items.map(display).join(", ") || "None";

function change(changes, object, label, before, after, format = String) {
  if (!equal(before, after)) changes.push(`${object} · ${label}: ${format(before)} → ${format(after)}`);
}

export function previewDelta(previous, current) {
  if (!previous) return { state: "no-baseline", changes: [], scope: "First accepted preview." };
  if (!sameInputs(previous.provenance, current.provenance)) {
    return { state: "incomparable", changes: [], scope: "Incomparable because the selected inputs changed." };
  }
  const complete = previous.navigation.mode === "full" && current.navigation.mode === "full";
  const changes = [];
  const routes = new Map();
  const countChanges = Object.fromEntries(objects.map(key =>
    [key, current.navigation.counts[key] - previous.navigation.counts[key]]));
  for (const group of objects) {
    const identity = item => group === "wires" ? JSON.stringify(item.identity) : item.address;
    const label = item => `${objectLabels[group]} ${group === "wires" ? wireName(item.identity) : item.address}`;
    const before = new Map(previous.topology[group].map(item => [identity(item), item]));
    const after = new Map(current.topology[group].map(item => [identity(item), item]));
    for (const [id, item] of after) {
      const old = before.get(id);
      if (!old) {
        if (complete) changes.push(`${label(item)} added`);
        continue;
      }
      const name = label(item);
      if (group === "wires") {
        if (complete) {
          const carriers = entries => entries.map(({ address, circuits }) => [address, circuits]);
          const prior = carriers(old.carriers), next = carriers(item.carriers);
          const display = entries => list(entries, ([address, circuits]) =>
            circuits == null ? address : `${address} (${circuits} circuits)`);
          if (!equal(prior, next)) {
            const text = `${display(prior)} → ${display(next)}`;
            routes.set(objectKey("wire", ...item.identity), { text, index: changes.length });
            changes.push(`${name} · Physical route: ${text}`);
          }
        }
        const directions = new Map(old.directions.map(direction => [JSON.stringify(direction.identity), direction]));
        for (const direction of item.directions) {
          const prior = directions.get(JSON.stringify(direction.identity));
          if (!prior) continue;
          const [, from, to] = direction.identity;
          for (const field of ["capacity", "metric", "delay"]) {
            if (field === "delay" && [prior, direction].some(entry => entry.delay_status === "deferred")) continue;
            const a = prior[field], b = direction[field];
            if (!equal(exact(a), exact(b))) changes.push(`${name} · ${from} → ${to} ${field}: ${exactText(a)} → ${exactText(b)}`);
          }
        }
      } else if (group === "nodes") {
        change(changes, name, "Site", old.site, item.site, value => value ?? "Unplaced");
        change(changes, name, "Parent", old.holder, item.holder, value => value ?? "None");
        change(changes, name, "Role", old.is_leaf, item.is_leaf, value => value ? "Node" : "Group");
      } else if (group === "physical") {
        if (!equal(exact(old.length), exact(item.length))) {
          changes.push(`${name} · Length: ${exactText(old.length)} → ${exactText(item.length)}`);
        }
        if (complete) {
          change(changes, name, "Endpoints", old.ends, item.ends, ends => ends?.join(" ↔ ") ?? "None");
          change(changes, name, "Segments", old.segments, item.segments, entries => list(entries, String));
        }
      } else if (complete) {
        change(changes, name, "Parent", old.holder, item.holder, value => value ?? "None");
        for (const field of ["sources", "destinations"]) {
          change(changes, name, field, old[field], item[field], entries => list(entries, String));
        }
      }
    }
    if (complete) for (const [id, item] of before) {
      if (!after.has(id)) changes.push(`${label(item)} removed`);
    }
  }
  const questions = entries => entries.map(({ name, type }) => [name, type]);
  change(changes, "Model", "Questions", questions(previous.questions), questions(current.questions),
    entries => list(entries, ([name, type]) => `${name} (${type})`));
  const documentChanged = previous.provenance.document_sha256 && current.provenance.document_sha256 &&
    previous.provenance.document_sha256 !== current.provenance.document_sha256;
  const observed = changes.length || Object.values(countChanges).some(Boolean);
  const scope = complete ? "Since last accepted preview."
    : "Compared full totals, questions and shared visible fields. Route lists are excluded.";
  const detail = observed ? "" : documentChanged
    ? " The model document changed. No differences were observed in the compared fields."
    : " No differences were observed in the compared fields.";
  return { state: "compared", changes, routes, countChanges, scope: scope + detail };
}

const refKey = ({ kind, id }) => objectKey(kind, ...(kind === "wire" ? id : [id]));
function keyRef(key) {
  const [kind, ...id] = JSON.parse(key);
  return { kind, id: kind === "wire" ? id : id[0] };
}

export function createPreview({ button, signal, reveal }) {
  const title = element("h3", {}, "Preview");
  const waiting = element("p", { class: "project-muted" }, "No accepted preview for this source.");
  const totals = element("dl", { class: "project-preview-counts", "aria-label": "Network totals" });
  const coverage = element("p", { class: "project-muted project-coverage", "aria-label": "Topology coverage" });
  const changes = element("div", { class: "project-delta", "aria-label": "Preview changes", role: "region" });
  const comparison = element("div", { class: "project-comparison" });
  const leadingRoute = element("p", { class: "project-leading-change", hidden: "" });
  const questions = element("ul", {});
  const search = element("input", { type: "search", placeholder: "Name or endpoint", "aria-label": "Find topology objects" });
  const picker = element("select", { "aria-label": "Topology object" });
  const matches = element("small", { role: "status", class: "project-muted" });
  const searchTools = element("div", { class: "project-object-search" }, search, picker, matches);
  const selection = element("section", { class: "project-object", "aria-label": "Selected topology object", hidden: "" });
  const objectDetails = element("details", { class: "project-object-details", hidden: "" });
  const layers = element("div", { class: "project-layer-buttons", role: "group", "aria-label": "Topology layer" });
  const diagrams = element("div", { class: "project-preview-diagrams" });
  const noDiagram = element("p", { class: "project-muted project-empty-topology", hidden: "" });
  const diagramSizes = new Map();
  const unplaced = element("div", { class: "project-unplaced", hidden: "" });
  const questionsBar = element("div", { class: "project-preview-questions" }, element("strong", {}, "Questions"), questions);
  changes.append(selection, leadingRoute, layers, diagrams, noDiagram, unplaced, objectDetails, totals, coverage, comparison);
  const content = element("div", { hidden: "" }, searchTools, changes, questionsBar);
  const root = element("section", { class: "project-preview", "aria-label": "Source preview" }, title, waiting, content);
  const renderers = new Map();
  const layerButtons = new Map();
  let topology;
  let index;
  let locations;
  let difference;
  let focused = false;
  let selected = "";
  let layer = "logical";

  for (const [id, name] of [["logical", "Logical"], ["physical", "Physical"]]) {
    const control = button(name, () => {
      layer = id;
      showLayer();
    });
    layers.append(control);
    layerButtons.set(id, control);
  }

  function showLayer() {
    diagrams.dataset.layer = layer;
    diagrams.hidden = !diagramSizes.get(layer);
    noDiagram.hidden = !diagrams.hidden;
    noDiagram.textContent = `No drawable ${layer} objects in this view.`;
    for (const [id, control] of layerButtons) control.setAttribute("aria-pressed", String(layer === id));
    unplaced.hidden = layer !== "physical" || !unplaced.childElementCount;
  }

  function showMatches() {
    const query = search.value.trim().toLowerCase();
    const found = [...index.objects.values()].filter(item =>
      `${item.kind} ${item.label} ${(item.value.identity ?? item.value.ends)?.join(" ") ?? ""}`.toLowerCase().includes(query));
    picker.replaceChildren(element("option", { value: "" }, "Choose an object"),
      ...found.map(item => element("option", { value: item.id },
        `${item.kind} ${item.value.identity ? wireName(item.value.identity) : item.label}`)));
    picker.value = found.some(item => item.id === selected) ? selected : "";
    matches.textContent = `${found.length} ${found.length === 1 ? "match" : "matches"} in this view`;
    matches.hidden = !query;
  }

  function showChanges() {
    const currentRoute = difference.routes?.get(selected);
    const prominentRoute = currentRoute ?? difference.routes?.values().next().value;
    leadingRoute.hidden = !prominentRoute || Boolean(currentRoute);
    leadingRoute.textContent = prominentRoute && !currentRoute ? difference.changes[prominentRoute.index] : "";
    const remaining = difference.changes.filter((_, index) => index !== prominentRoute?.index);
    const unchanged = difference.changes.length && !Object.values(difference.countChanges ?? {}).some(Boolean);
    const summary = element("p", { class: "project-muted" }, difference.scope,
      unchanged ? " Totals unchanged." : "");
    const changed = text => element("li", {}, text);
    const lines = remaining.length <= 2 ? element("ul", {}, ...remaining.map(changed))
      : element("details", {},
        element("summary", {}, `All ${remaining.length} observed changes`),
        element("ul", {}, ...remaining.map(changed)));
    if (comparison.querySelector("details")?.open && lines.tagName === "DETAILS") lines.open = true;
    comparison.replaceChildren(...(remaining.length > 2
      ? [element("p", { class: "project-leading-change" }, remaining[0])]
      : []), ...(remaining.length ? [lines] : []), summary);
  }

  function select(key, missing = false) {
    const item = index.objects.get(key);
    selected = item?.id ?? "";
    selection.hidden = !item && !missing;
    objectDetails.hidden = !item;
    if (!selected) delete selection.dataset.objectRef;
    picker.value = [...picker.options].some(option => option.value === selected) ? selected : "";
    const related = new Set(item?.related ?? []);
    const endpoints = new Set();
    if (item?.kind === "Link") {
      for (const address of item.value.identity.slice(1)) endpoints.add(objectKey("node", address));
      for (const { address } of item.value.carriers) related.add(objectKey("physical", address));
    }
    for (const renderer of renderers.values()) renderer.highlight(selected, related, endpoints);
    showChanges();
    if (!item) {
      selection.replaceChildren(element("p", { class: "project-muted" }, missing
        ? "The previous selection is outside this preview or is no longer present."
        : ""));
      objectDetails.replaceChildren();
      return;
    }
    const ref = keyRef(selected);
    selection.dataset.objectRef = JSON.stringify(ref);
    const location = locations.get(selected);
    const name = ref.kind === "wire" ? wireName(ref.id) : item.label;
    const header = element("div", { class: "project-object-heading" },
      element("h4", {}, `${item.kind} ${name}`));
    const tools = element("div", { class: "project-field-actions" });
    if (location?.declaration) tools.append(button("Go to declaration", () => reveal(location.declaration, "declaration")));
    const facts = [];
    if (ref.kind === "wire") {
      const route = difference.routes?.get(selected);
      const carriers = route?.text ?? (item.value.carriers.length
        ? list(item.value.carriers, carrier => carrier.address) : focused ? "None in this view" : "None");
      const caption = focused ? "Visible carriers" : "Physical route";
      header.append(element("div", { class: "project-route", "data-route-change": route ? "" : null },
        element("p", {}, element("span", {}, caption), element("strong", {}, carriers)),
        button("Go to via", () => reveal(location?.fields.via, "value"))));
      facts.push(...item.value.directions.map(({ identity: [, from, to], capacity, metric, delay, delay_status: state }) =>
        element("p", {}, `${from} → ${to} · ${exactText(capacity)} · Metric ${exactText(metric)} · Delay ${state === "deferred" ? "deferred" : exactText(delay)}`)));
      tools.append(...["capacity", "metric"].map(field =>
        button(`Go to ${field}`, () => reveal(location?.fields[field], "value"))));
    } else if (ref.kind === "node") {
      facts.push(element("p", {}, item.value.site ? `Site: ${item.value.site}` : "Unplaced node"));
    } else if (ref.kind === "physical" && item.value.ends) {
      facts.push(element("p", {}, item.value.ends.join(" ↔ ")),
        element("p", {}, focused
          ? `Visible segments (route may be partial): ${item.value.segments.join(", ") || "None in this view"}`
          : `Segments: ${list(item.value.segments, String)}`));
    } else if (ref.kind === "demand") {
      if (focused) {
        facts.push(...["sources", "destinations"].map(field =>
          element("p", {}, `Visible ${field} (may be partial): ${item.value[field].join(", ") || "None in this view"}`)));
      } else {
        facts.push(element("p", {}, `${item.value.sources.join(", ")} → ${item.value.destinations.join(", ")}`));
      }
    }
    objectDetails.replaceChildren(element("summary", {}, "Object details"), tools, ...facts);
    selection.replaceChildren(header);
  }

  search.addEventListener("input", showMatches, { signal });
  search.addEventListener("keydown", event => {
    if (event.key === "Enter" && picker.options.length > 1) {
      select(picker.options[1].value);
      picker.focus();
    }
  }, { signal });
  picker.addEventListener("change", () => select(picker.value), { signal });

  function render(reply, delta) {
    ({ topology } = reply);
    difference = delta;
    const { navigation } = reply;
    focused = navigation.mode === "neighborhood";
    index = objectIndex(topology, focused);
    locations = new Map(reply.locations.map(item => [refKey(item.ref), item]));
    totals.replaceChildren(...Object.entries(countLabels).map(([field, label]) => {
      const count = navigation.counts[field];
      const delta = difference.countChanges?.[field];
      return element("div", { "data-count": field, "data-value": count, "data-delta": delta },
        element("dt", {}, label),
        element("dd", {}, count.toLocaleString("en-US"), delta ? element("span", { class: "project-count-change" },
          delta > 0 ? `+${delta}` : String(delta)) : ""));
    }));
    const omitted = Object.entries(countLabels).filter(([field]) => navigation.omitted[field]).map(([field, label]) =>
      `${navigation.omitted[field].toLocaleString("en-US")} ${label.toLowerCase()}`);
    coverage.textContent = !focused ? "Full topology" : omitted.length
      ? `Neighborhood omits ${omitted.join(", ")}.` : "Neighborhood view. Route lists can be partial.";
    root.dataset.coverage = navigation.mode;
    changes.dataset.deltaState = difference.state;
    questions.replaceChildren(...(reply.questions.length
      ? reply.questions.map(({ name, type }) =>
        element("li", {}, element("span", {}, name), element("small", { class: "project-muted" }, type)))
      : [element("li", {}, "None")]));
    unplaced.replaceChildren(...topology.nodes.filter(node => node.site === null).map(node =>
      button(`Unplaced node ${node.address}`, () => select(objectKey("node", node.address)))));
    waiting.hidden = true;
    content.hidden = false;
    const graph = projectDrawing(topology, [], topology.demands[0]?.sources[0], null, index.wireLabels);
    for (const id of ["logical", "physical"]) {
      if (!renderers.has(id)) renderers.set(id, mountTopology(diagrams, {
        layer: id, title: id === "logical" ? "Logical topology" : "Physical topology", signal, onSelect: select,
      }));
      const nodes = new Set(graph[id].nodes.map(node => node.id));
      graph[id].edges = graph[id].edges.filter(edge => nodes.has(edge.from) && nodes.has(edge.to));
      diagramSizes.set(id, nodes.size);
      renderers.get(id).render(graph[id], graph[`${id}Start`], { reset: false, focused, focusWireLabels: focused });
    }
    showLayer();
    showMatches();
    select(selected, Boolean(selected));
  }

  return {
    root, render,
    describeEmpty(message) { waiting.textContent = message; },
    hide({ reset = false } = {}) {
      waiting.hidden = false;
      content.hidden = true;
      delete root.dataset.coverage;
      delete selection.dataset.objectRef;
      if (reset) {
        selected = "";
        search.value = "";
      }
    },
  };
}
