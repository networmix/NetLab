// The network of the draft being edited: its map, what changed since the last accepted draft, and the way
// from an object to its text.
import { element, exactText, redraw } from "./dom.js";
import { createDrawing, describePick, drawingKey, openedAfter, passingText, placeOf, undrawnText } from "./network-drawing.js";

const countLabels = { nodes: "Nodes", wires: "Links", demands: "Demands", physical: "Physical objects" };
const objectLabels = { nodes: "Node", wires: "Link", demands: "Demand", physical: "Physical object" };
const objects = Object.keys(objectLabels);
const kinds = { node: "Node", wire: "Link", physical: "Physical", demand: "Demand" };
const tables = { node: "nodes", wire: "wires", physical: "physical", demand: "demands" };
const pageSize = 32;
const firstLinks = 5;
const refKey = ({ kind, id }) => JSON.stringify([kind, id]);
// The address of a generated link repeats its ends in escaped form. Its last segment is enough beside them.
const linkName = address => address.includes("%") ? address.slice(address.lastIndexOf("/") + 1) : address;
const exact = value => value == null ? null : [value.exact, value.unit];
const equal = (left, right) => JSON.stringify(left) === JSON.stringify(right);
const wireName = ([name, from, to]) => `${linkName(name)} · ${from} ↔ ${to}`;
const listed = (items, display) => items.map(display).join(", ") || "None";

export function sameInputs(left, right) {
  return ["inputs", "libraries", "results"].every(role =>
    left[role].length === right[role].length && left[role].every((item, index) => {
      const other = right[role][index];
      return item.id === other.id && item.revision === other.revision;
    }));
}

function change(changes, object, label, before, after, format = String) {
  if (!equal(before, after)) changes.push(`${object} · ${label}: ${format(before)} → ${format(after)}`);
}

export function previewDelta(previous, current) {
  if (!previous) return { state: "no-baseline", changes: [], scope: "First accepted preview." };
  if (!sameInputs(previous.provenance, current.provenance)) {
    return { state: "incomparable", changes: [], scope: "Not compared, because the selected inputs changed." };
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
          const display = entries => listed(entries, ([address, circuits]) =>
            circuits == null ? address : `${address} (${circuits} circuits)`);
          if (!equal(prior, next)) {
            const text = `${display(prior)} → ${display(next)}`;
            routes.set(refKey({ kind: "wire", id: item.identity }), { text, index: changes.length });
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
          change(changes, name, "Segments", old.segments, item.segments, entries => listed(entries, String));
        }
      } else if (complete) {
        change(changes, name, "Parent", old.holder, item.holder, value => value ?? "None");
        for (const field of ["sources", "destinations"]) {
          change(changes, name, field, old[field], item[field], entries => listed(entries, String));
        }
      }
    }
    if (complete) for (const [id, item] of before) {
      if (!after.has(id)) changes.push(`${label(item)} removed`);
    }
  }
  const questions = entries => entries.map(({ name, type }) => [name, type]);
  change(changes, "Model", "Questions", questions(previous.questions), questions(current.questions),
    entries => listed(entries, ([name, type]) => `${name} (${type})`));
  const documentChanged = previous.provenance.document_sha256 && current.provenance.document_sha256 &&
    previous.provenance.document_sha256 !== current.provenance.document_sha256;
  const observed = changes.length || Object.values(countChanges).some(Boolean);
  const scope = complete ? "Since last accepted preview."
    : "The comparison covers the totals, the questions and the fields shown in both previews, but not the lists of routes.";
  const detail = observed ? "" : documentChanged
    ? " The model document changed. No differences were observed in the compared fields."
    : " No differences were observed in the compared fields.";
  return { state: "compared", changes, routes, countChanges, scope: scope + detail };
}

export function createPreview({ button, signal, reveal }) {
  const heading = element("h3", {}, "Preview");
  const status = element("p", { class: "project-muted", role: "status", "aria-label": "Preview status" });
  const drawing = createDrawing({ signal, onPick: pick, onOpen: open });
  const figure = element("div", { class: "project-preview-map", hidden: "" }, drawing.root);
  const key = element("ul", {});
  const find = element("input", { type: "search", placeholder: "Name or endpoint", "aria-label": "Find topology objects" });
  const layers = button("Layers", () => { layered = !layered; draw(); });
  const said = element("p", { class: "project-muted" });
  const legend = element("div", { class: "case-key" }, key, element("div", { class: "case-tools" }, find, layers));
  const results = element("section", { class: "project-objects", "aria-label": "Topology objects", hidden: "" });
  const selection = element("section", { class: "project-object", "aria-label": "Selected topology object", hidden: "" });
  const through = element("section", { class: "project-objects", "aria-label": "Links through the object", hidden: "" });
  const totals = element("dl", { class: "project-preview-counts", "aria-label": "Network totals" });
  const coverage = element("p", { class: "project-muted project-coverage", hidden: "" });
  const comparison = element("div", { class: "project-delta", role: "region", "aria-label": "Preview changes" });
  const questions = element("ul", {});
  const notices = element("section", { "aria-label": "Warnings", hidden: "" });
  // What belongs to the accepted draft only; the network itself stays while the next draft is checked.
  const content = element("div", { class: "project-preview-facts", hidden: "" }, legend, said, results, selection, through, totals, coverage, comparison,
    element("div", { class: "project-preview-questions" }, element("strong", {}, "Questions"), questions), notices);
  const root = element("section", { class: "project-preview", "aria-label": "Source preview" },
    element("div", { class: "project-preview-heading" }, heading, status), figure, content);

  // The accepted preview and its reads; hide() and the next accepted preview end them.
  let binding, reply, difference;
  // The drawn network, and the opened places and demand it was read for.
  let view, drawnFor, fresh = true, layered = false;
  // The filter picked on the drawing or typed, its objects, and the object chosen from them.
  let picked, page, selected, place;
  // The node or physical object whose links are listed, and the page of these links.
  let passed, links;
  // The places a person opened, or undefined for those the network opens by itself.
  let opened;
  // One read per purpose: a newer read, a later choice or the end of the binding stops the older one.
  const reads = new Map();

  function start(purpose) {
    reads.get(purpose)?.abort();
    const controller = new AbortController();
    reads.set(purpose, controller);
    return AbortSignal.any([signal, binding.signal, controller.signal]);
  }

  function stop(...purposes) {
    for (const purpose of purposes) {
      reads.get(purpose)?.abort();
      reads.delete(purpose);
    }
  }

  function endBinding() {
    binding?.controller.abort();
    binding = undefined;
    reads.clear();
  }

  // The mark of the selected object: its sites, or their city while its inside is closed.
  function marked() {
    if (!place?.length) return picked;
    const [city, ...others] = new Set(place.map(ref => view.sites.find(site => equal(site.ref, ref))?.city));
    const closed = city != null && !others.length && view.sites.filter(site => site.city === city).length > 1
      && !view.insets.some(({ ref }) => equal(ref, { kind: "city", id: city }));
    return closed ? { city } : { sites: place };
  }

  // Links pass a node, a place or an element of a route: the selected one, or the one picked on the drawing.
  function passable() {
    if (selected) return ["node", "physical"].includes(selected.kind) ? selected : undefined;
    return picked?.sites?.length === 1 ? picked.sites[0] : undefined;
  }

  function listLinks() {
    const next = passable();
    if (equal(next, passed)) return;
    stop("links");
    passed = next;
    links = undefined;
    drawThrough();
    if (passed) moreLinks(0);
  }

  async function moreLinks(offset) {
    const reading = start("links");
    try {
      const next = await binding.read("/preview/objects", { through: passed, offset, limit: offset ? pageSize : firstLinks }, reading);
      links = { ...next, items: [...links?.items ?? [], ...next.items] };
      drawThrough();
    } catch (error) {
      if (!reading.aborted) drawThrough(`Unable to list the links. ${error.message}`);
    }
  }

  function drawThrough(message = "") {
    through.hidden = !links && !message;
    if (through.hidden) return through.replaceChildren();
    const rest = links ? links.total - links.items.length : 0;
    const next = rest ? button(`${rest.toLocaleString("en-US")} more`, () => { next.disabled = true; moreLinks(links.items.length); }) : "";
    if (rest) next.dataset.focus = "more-links";
    redraw(through, element("h4", {}, `Links through ${passed.id}`),
      element("p", { class: "project-muted", role: "status" }, message || passingText(links.through)),
      links?.items.length ? element("ul", { class: "object-results-list", "aria-label": "Links" }, ...links.items.map(({ ref, label }) => {
        const control = element("button", { class: "object-link", type: "button", "data-focus": refKey(ref) }, label);
        control.addEventListener("click", () => select(ref));
        return element("li", {}, control);
      })) : "", next);
  }

  function draw() {
    if (!view) return;
    drawing.show(view, { picked: marked(), layered }, fresh);
    fresh = false;
    layers.hidden = view.map.layout !== "map";
    layers.setAttribute("aria-pressed", String(layered));
    layers.textContent = layered ? "Back to map" : "Layers";
    key.replaceChildren(...drawingKey(view));
    said.textContent = [...view.text, ...view.map.text ?? [], undrawnText(view)].filter(Boolean).join(" · ");
  }

  // The network with the places a person opened and the ends of the selected demand.
  async function refresh() {
    listLinks();
    const asked = { ...(opened ? { opened } : {}), ...(selected?.kind === "demand" ? { demand: selected.id } : {}) };
    const wanted = JSON.stringify(asked);
    stop("map");
    let failure = "";
    if (wanted !== drawnFor) {
      if (wanted === "{}") {
        view = reply.sites;
      } else {
        const reading = start("map");
        try {
          view = await binding.read("/preview/sites", asked, reading);
        } catch (error) {
          if (reading.aborted) return;
          view = reply.sites;
          opened = undefined;
          failure = `Unable to draw this choice. ${error.message}`;
        }
      }
      drawnFor = failure ? "{}" : wanted;
    }
    draw();
    if (failure) said.textContent = failure;
  }

  function pick(next, inside) {
    if (!binding) return;
    const again = equal(next, picked);
    const at = inside && next && !again ? placeOf(view, next) : undefined;
    if (at && !view.insets.some(inset => equal(inset.ref, at))) opened = openedAfter(view, at, true);
    list(again ? undefined : next);
  }

  function open(ref, opens, from) {
    if (!binding) return;
    opened = openedAfter(view, ref, opens, from);
    refresh();
  }

  // The objects of a place, a connection or a query. One object needs no choice.
  function list(next) {
    stop("list", "object", "route");
    picked = next;
    page = undefined;
    if (!next?.query) find.value = "";
    clearSelection();
    refresh();
    drawResults();
    if (picked && picked.city === undefined) more(0);
  }

  async function more(offset) {
    const reading = start("list");
    try {
      const next = await binding.read("/preview/objects", { ...picked, offset, limit: pageSize }, reading);
      page = { total: next.total, items: [...page?.items ?? [], ...next.items] };
      drawResults();
      if (page.total === 1) select(page.items[0].ref);
    } catch (error) {
      if (!reading.aborted) drawResults(`Unable to find objects. ${error.message}`);
    }
  }

  function drawResults(message = "") {
    results.hidden = !picked;
    if (!picked) return results.replaceChildren();
    const { title, text, parts } = describePick(view, picked);
    const choice = (name, focus, chosen, act) => {
      const control = element("button", { class: "object-link", type: "button", "aria-pressed": String(chosen), "data-focus": focus }, name);
      control.addEventListener("click", act);
      return element("li", {}, control);
    };
    const close = button("Close", () => list(undefined));
    const rest = page && page.total - page.items.length;
    const next = rest ? button(`${rest.toLocaleString("en-US")} more`, () => { next.disabled = true; more(page.items.length); }) : "";
    if (rest) next.dataset.focus = "more";
    redraw(results, element("div", { class: "project-object-heading" }, element("h4", {}, title), close),
      ...text.map(part => element("p", { class: "project-muted" }, part)),
      parts.length ? element("ul", {}, ...parts.map(part => choice(part.name, `part:${part.name}`, false, () => list(part.picked)))) : "",
      picked.city === undefined ? element("p", { role: "status", class: "project-muted" }, message || (!page ? "Finding objects…"
        : page.total ? `${page.total.toLocaleString("en-US")} ${page.total === 1 ? "object" : "objects"}` : "Nothing found")) : "",
      page?.items.length ? element("ul", { class: "object-results-list", "aria-label": "Objects" }, ...page.items.map(({ ref, label }) =>
        choice(label, refKey(ref), equal(ref, selected), () => select(ref)))) : "", next);
  }

  function clearSelection() {
    selected = place = undefined;
    selection.hidden = true;
    selection.replaceChildren();
    delete selection.dataset.objectRef;
    drawChanges();
  }

  const rowOf = ({ topology }, ref) => topology[tables[ref.kind]].find(item => equal(item.identity ?? item.address, ref.id));

  // A large network lists only some objects in its preview; the others are read with what surrounds them.
  async function select(ref) {
    stop("object", "route");
    selected = ref;
    let source = reply;
    if (!rowOf(source, ref) && source.navigation.mode !== "full") {
      const reading = start("object");
      try {
        source = await binding.read("/preview", { focus: ref }, reading);
      } catch (error) {
        if (reading.aborted) return;
        clearSelection();
        return tell(`Unable to read the object. ${error.message}`);
      }
    }
    const row = rowOf(source, ref);
    if (!row) {
      clearSelection();
      refresh();
      return tell("The previous selection is no longer in the model.");
    }
    const location = source.locations.find(item => equal(item.ref, ref));
    place = location?.sites;
    drawSelection(row, location, source.navigation.mode === "full");
    drawChanges();
    drawResults();
    refresh();
  }

  function tell(text) {
    selection.hidden = false;
    selection.replaceChildren(element("p", { class: "project-muted" }, text));
  }

  function drawSelection(row, location, whole) {
    const ref = selected;
    const parts = [], facts = [], tools = [];
    const go = (name, reading, kind) => button(`Go to ${name}`, () => reveal(reading, kind));
    if (location?.declaration) tools.push(go("declaration", location.declaration, "declaration"));
    if (ref.kind === "wire") {
      const route = difference.routes?.get(refKey(ref));
      parts.push(element("div", { class: "project-route", "data-route-change": route ? "" : null },
        element("p", {}, element("span", {}, whole ? "Physical route" : "Part of the physical route"),
          element("strong", {}, route?.text ?? listed(row.carriers, carrier => carrier.address))),
        go("via", location?.fields.via, "value")));
      facts.push(...row.directions.map(({ identity: [, from, to], capacity, metric, delay, delay_status: state }) =>
        `${from} → ${to} · ${exactText(capacity)} · Metric ${exactText(metric)} · Delay ${state === "deferred" ? "deferred" : exactText(delay)}`));
      tools.push(...["capacity", "metric"].map(field => go(field, location?.fields[field], "value")));
    } else if (ref.kind === "node") {
      facts.push(row.site ? `Site: ${row.site}` : "Unplaced node");
    } else if (ref.kind === "demand") {
      facts.push(`${listed(row.sources, String)} → ${listed(row.destinations, String)}${whole ? "" : " (may be partial)"}`);
    } else if (row.ends) {
      facts.push(row.ends.join(" ↔ "), `Segments${row.omitted?.segments ? " (partial)" : ""}: ${listed(row.segments, String)}`);
    }
    const name = ref.kind === "wire" ? wireName(ref.id) : ref.id;
    selection.dataset.objectRef = JSON.stringify(ref);
    selection.hidden = false;
    selection.replaceChildren(element("h4", {}, `${kinds[ref.kind]} ${name}`), ...parts,
      ...facts.map(fact => element("p", {}, fact)), element("div", { class: "project-field-actions" }, ...tools),
      ...(!whole && (ref.kind === "wire" || row.ends) ? [routePages(ref)] : []));
  }

  // The full ordered list of a wire's carriers or a physical object's route segments, read on request.
  function routePages(ref) {
    const section = ref.kind === "wire" ? "carriers" : "segments";
    const noun = section === "carriers" ? "carriers" : "route segments";
    const state = element("p", { role: "status", class: "project-muted" });
    const items = element("ol", { class: "project-route-page", "aria-label": `All ${noun}`, hidden: "" });
    const next = button(`All ${noun}`, () => load(items.childElementCount));
    async function load(offset) {
      const reading = start("route");
      next.disabled = true;
      state.textContent = `Reading ${noun}…`;
      try {
        const read = await binding.read("/preview/facts", { section, focus: ref, offset, limit: 64 }, reading);
        items.append(...read.items.map(({ address, circuits }) =>
          element("li", {}, circuits == null ? address : `${address} (${circuits} circuits)`)));
        items.hidden = !read.total;
        const rest = read.total - items.childElementCount;
        state.textContent = read.total ? "" : `No ${noun}.`;
        next.textContent = `${rest.toLocaleString("en-US")} more`;
        next.hidden = !rest;
      } catch (error) {
        if (reading.aborted) return;
        state.textContent = `Unable to read ${noun}. ${error.message}`;
      }
      next.disabled = false;
    }
    return element("div", { class: "project-route-pages" }, items, state, next);
  }

  function drawChanges() {
    if (!difference) return;
    // The selected link says its own change of route.
    const own = selected && difference.routes?.get(refKey(selected))?.index;
    const changes = difference.changes.filter((_, index) => index !== own);
    const first = difference.routes?.values().next().value?.index;
    if (first !== undefined && first !== own) changes.unshift(...changes.splice(changes.indexOf(difference.changes[first]), 1));
    const [leading, ...others] = changes;
    const lines = element("ul", {}, ...others.map(text => element("li", {}, text)));
    const wasOpen = comparison.querySelector("details")?.open;
    const same = difference.changes.length && !Object.values(difference.countChanges ?? {}).some(Boolean);
    comparison.replaceChildren(leading ? element("p", { class: "project-leading-change" }, leading) : "",
      others.length > 1 ? element("details", { open: wasOpen ? "" : null }, element("summary", {}, `${others.length} more changes`), lines)
        : others.length ? lines : "",
      element("p", { class: "project-muted" }, difference.scope, same ? " Totals unchanged." : ""));
  }

  function drawTotals() {
    const { navigation } = reply;
    totals.replaceChildren(...Object.entries(countLabels).map(([field, label]) => {
      const count = navigation.counts[field], delta = difference.countChanges?.[field];
      return element("div", { "data-count": field, "data-value": count, "data-delta": delta }, element("dt", {}, label),
        element("dd", {}, count.toLocaleString("en-US"),
          delta ? element("span", { class: "project-count-change" }, delta > 0 ? `+${delta}` : String(delta)) : ""));
    }));
    const omitted = Object.entries(countLabels).filter(([field]) => navigation.omitted[field])
      .map(([field, label]) => `${navigation.omitted[field].toLocaleString("en-US")} ${label.toLowerCase()}`);
    coverage.hidden = navigation.mode === "full";
    coverage.textContent = `The comparison leaves out ${omitted.join(", ") || "parts of some routes"}.`;
    questions.replaceChildren(...(reply.questions.length ? reply.questions.map(({ name, type }) =>
      element("li", {}, element("span", {}, name), element("small", { class: "project-muted" }, type))) : [element("li", {}, "None")]));
    const warnings = reply.warnings ?? [];
    notices.hidden = !warnings.length;
    notices.replaceChildren(...(warnings.length ? [element("strong", {}, "Warnings"),
      element("ul", { class: "issue-list" }, ...warnings.map(({ message }) => element("li", {}, message)))] : []));
  }

  // Cities and routes are numbered anew in each draft, so only a query, sites and their insides pass to the next.
  function carry() {
    const known = ({ sites, query }) => Boolean(query) || Boolean(sites?.every(ref => reply.sites.sites.some(site => equal(site.ref, ref))));
    if (picked && !known(picked)) picked = undefined;
    opened = opened?.filter(ref => known({ sites: [ref] }));
    if (!opened?.length) opened = undefined;
  }

  function render(next, delta, read) {
    endBinding();
    const controller = new AbortController();
    binding = { read, controller, signal: controller.signal };
    reply = next;
    difference = delta;
    view = reply.sites;
    drawnFor = passed = links = undefined;
    page = undefined;
    carry();
    status.textContent = "";
    figure.hidden = content.hidden = false;
    delete root.dataset.stale;
    drawTotals();
    drawChanges();
    drawResults();
    if (picked && picked.city === undefined) more(0);
    if (selected) select(selected);
    else refresh();
  }

  find.addEventListener("change", () => {
    const query = find.value.trim();
    if (binding && query !== (picked?.query ?? "")) list(query ? { query } : undefined);
  }, { signal });

  function describe(message) {
    status.textContent = view ? `Last valid network. ${message}` : message;
  }

  // The accepted draft changed. Its network stays, marked, unless another source or row takes its place.
  function hide({ reset = false, drop = reset } = {}) {
    endBinding();
    if (reset) {
      picked = opened = undefined;
      find.value = "";
      clearSelection();
    }
    if (drop) {
      view = undefined;
      fresh = true;
      drawing.clear();
      figure.hidden = content.hidden = true;
    }
    root.toggleAttribute("data-stale", Boolean(view));
    describe("This draft is not checked yet.");
  }

  hide({ drop: true });
  return { root, render, describe, hide };
}
