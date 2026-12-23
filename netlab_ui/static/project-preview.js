import { element, exactText } from "./dom.js";
import { createSiteMap } from "./sites.js";
import { linkName, matchesObject } from "./topology-objects.js";
import { keyRef, mountTopology, objectIndex, objectKey, projectDrawing, refKey } from "./topology.js";

const countLabels = { nodes: "Nodes", wires: "Links", demands: "Demands", physical: "Physical objects" };
const objectLabels = { nodes: "Node", wires: "Link", demands: "Demand", physical: "Physical object" };
const objects = Object.keys(objectLabels);
const exact = value => value == null ? null : [value.exact, value.unit];
const equal = (left, right) => JSON.stringify(left) === JSON.stringify(right);
const wireName = ([name, from, to]) => `${linkName(name)} · ${from} ↔ ${to}`;
const list = (items, display) => items.map(display).join(", ") || "None";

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
  const modelSearch = button("Find in whole model", () => findInModel(0, search.value));
  const foundStatus = element("p", { role: "status", class: "project-muted" });
  const previousFound = button("Previous objects", () => findInModel(Math.max(0, foundPage.offset - pageSize), foundPage.query));
  const nextFound = button("Next objects", () => findInModel(foundPage.offset + foundPage.items.length, foundPage.query));
  const foundPager = element("div", { class: "project-field-actions", hidden: "" }, previousFound, nextFound);
  const foundList = element("ul", { class: "object-results-list", tabindex: "-1", "aria-label": "Model objects" });
  const closeFound = button("Close model results", () => {
    stop("search");
    clearFound();
    modelSearch.focus();
  });
  const modelResults = element("section", { class: "project-model-objects", "aria-label": "Model search results", hidden: "" },
    foundStatus, foundPager, foundList, closeFound);
  const searchTools = element("div", { class: "project-object-search" }, search, picker, matches, modelSearch, modelResults);
  const selection = element("section", { class: "project-object", "aria-label": "Selected topology object", hidden: "" });
  const objectDetails = element("details", { class: "project-object-details", hidden: "" });
  const frameNote = element("p", { role: "status", class: "project-muted" });
  const returnButton = button("Return to preview", returnToPreview);
  const frameBar = element("div", { class: "project-frame", hidden: "" }, frameNote, returnButton);
  const diagrams = element("div", { class: "project-preview-diagrams" });
  const questionsBar = element("div", { class: "project-preview-questions" }, element("strong", {}, "Questions"), questions);
  const groupLists = element("div");
  changes.append(selection, leadingRoute, frameBar, groupLists, diagrams, objectDetails, totals, coverage, comparison);
  const siteMap = createSiteMap({ signal, onSelect: openObject,
    stand: leads => leads ? searchTools.before(siteMap.root) : diagrams.after(siteMap.root) });
  const content = element("div", { hidden: "" }, searchTools, changes, questionsBar);
  const root = element("section", { class: "project-preview", "aria-label": "Source preview" }, title, waiting, content);
  const scene = mountTopology(diagrams, {
    owner: root, groupLists,
    signal, planLayers: "active", onSelect: ref => select(refKey(ref), { reveal: true }),
    // Rows of a list refer to the shown view, as the search does; the reads end with the accepted draft.
    readObjects: (options, reading) => binding.read("/preview/objects", { ...options, frame_focus: frameFocus },
      AbortSignal.any([reading, binding.signal])),
    onOutside: (ref, trigger) => openNeighborhood(ref, trigger),
  });
  const pageSize = 32;
  const kinds = { node: "Node", wire: "Link", physical: "Physical", demand: "Demand" };
  // The accepted preview's reads; hide() and the next accepted preview end them.
  let binding;
  let original;
  let originalCamera;
  let shown;
  // The focus the shown view was requested with: null for the accepted preview.
  let frameFocus = null;
  let topology;
  let index;
  let locations;
  let difference;
  let focused = false;
  let selected = "";
  // The SDK row of a selected object that the shown view does not contain.
  let chosen;
  let foundPage;
  let resetLayout = true;
  // One read per purpose: a newer read, a later choice or the end of the binding stops the older one.
  const reads = new Map();

  function start(purpose) {
    reads.get(purpose)?.abort();
    const controller = new AbortController();
    reads.set(purpose, controller);
    return AbortSignal.any([signal, binding.signal, controller.signal]);
  }

  function stop(purpose) {
    reads.get(purpose)?.abort();
    reads.delete(purpose);
  }

  function endBinding() {
    binding?.controller.abort();
    binding = undefined;
    reads.clear();
  }

  function objectName(ref) {
    return ref.kind === "wire" ? wireName(ref.id) : ref.id;
  }

  // The control that changed the view is gone, so the keyboard focus moves to the shown object.
  function focusHeading() {
    (selection.hidden ? search : selection.querySelector("h4") ?? search).focus({ preventScroll: true });
  }

  function showMatches() {
    const query = search.value.trim().toLowerCase();
    const found = [...index.objects.values()].filter(item => matchesObject(item, query));
    picker.replaceChildren(element("option", { value: "" }, "Choose an object"),
      ...found.map(item => element("option", { value: item.id },
        `${item.kind} ${item.value.identity ? wireName(item.value.identity) : item.label}`)));
    picker.value = found.some(item => item.id === selected) ? selected : "";
    matches.textContent = `${found.length} ${found.length === 1 ? "match" : "matches"} in this view`;
    matches.hidden = !query;
  }

  function clearFound() {
    foundPage = undefined;
    modelResults.hidden = true;
    modelResults.removeAttribute("aria-busy");
    foundList.replaceChildren();
  }

  // Pages the whole model with the same SDK request as Case. A row's in_frame refers to the shown view,
  // so every page sends the focus that view was requested with.
  async function findInModel(offset, query) {
    if (!binding) return;
    const trigger = document.activeElement;
    const reading = start("search");
    modelResults.hidden = false;
    modelResults.setAttribute("aria-busy", "true");
    foundStatus.textContent = "Finding objects in the model…";
    try {
      const page = await binding.read("/preview/objects", { query, offset, limit: pageSize, frame_focus: frameFocus }, reading);
      foundPage = { ...page, query };
      const end = page.offset + page.items.length;
      foundStatus.textContent = page.total
        ? `Objects ${page.offset + 1}–${end} of ${page.total.toLocaleString("en-US")} in the model`
        : "No objects in the model match.";
      previousFound.disabled = page.offset === 0;
      nextFound.disabled = end >= page.total;
      foundPager.hidden = page.offset === 0 && end >= page.total;
      foundList.replaceChildren(...page.items.map(row => {
        const choice = element("button", { class: "object-link", type: "button", "data-ref": refKey(row.ref) }, row.label);
        choice.addEventListener("click", () => {
          chosen = row;
          select(refKey(row.ref), { reveal: true });
        });
        return element("li", { "data-in-frame": String(row.in_frame) }, choice, row.in_frame ? ""
          : element("small", { class: "project-status-mark", "data-tone": "caution" }, "Outside the diagram"));
      }));
      if (document.activeElement === trigger ? trigger === modelSearch || trigger.disabled
        : !trigger.isConnected || document.activeElement === document.body) {
        (page.items.length ? foundList : search).focus({ preventScroll: true });
      }
    } catch (error) {
      if (reading.aborted) return;
      foundPage = undefined;
      foundPager.hidden = true;
      foundList.replaceChildren();
      foundStatus.textContent = `Unable to find objects. ${error.message}`;
    } finally {
      if (!reading.aborted) modelResults.removeAttribute("aria-busy");
    }
  }

  // A full ordered list of a wire's carriers or a physical object's route segments, read on request.
  function routePages(ref) {
    const section = ref.kind === "wire" ? "carriers" : "segments";
    const noun = section === "carriers" ? "carriers" : "route segments";
    const status = element("p", { role: "status", class: "project-muted" });
    const list = element("ol", { class: "project-route-page", tabindex: "-1", "aria-label": `All ${noun}`, hidden: "" });
    let page;
    const previous = button(`Previous ${noun}`, () => load(Math.max(0, page.offset - 64)));
    const next = button(`Next ${noun}`, () => load(page.offset + page.items.length));
    const pager = element("div", { class: "project-field-actions", hidden: "" }, previous, next);
    const open = button(`All ${noun}`, () => load(0));
    async function load(offset) {
      if (!binding) return;
      const trigger = document.activeElement;
      const reading = start("route");
      status.textContent = `Reading ${noun}…`;
      try {
        page = await binding.read("/preview/facts", { section, focus: ref, offset, limit: 64 }, reading);
        const end = page.offset + page.items.length;
        status.textContent = page.total
          ? `${noun[0].toUpperCase()}${noun.slice(1)} ${page.offset + 1}–${end} of ${page.total.toLocaleString("en-US")}`
          : `No ${noun}.`;
        list.start = page.offset + 1;
        list.replaceChildren(...page.items.map(({ address, circuits }) =>
          element("li", {}, circuits == null ? address : `${address} (${circuits} circuits)`)));
        list.hidden = !page.items.length;
        previous.disabled = page.offset === 0;
        next.disabled = end >= page.total;
        pager.hidden = page.offset === 0 && end >= page.total;
        if (document.activeElement === trigger ? trigger === open || trigger.disabled
          : document.activeElement === document.body) {
          (page.items.length ? list : open).focus({ preventScroll: true });
        }
      } catch (error) {
        if (reading.aborted) return;
        status.textContent = `Unable to read ${noun}. ${error.message}`;
      }
    }
    return element("div", { class: "project-route-pages" }, open, status, pager, list);
  }

  // Says which view is shown; another view than the accepted preview offers the way back.
  function showFrame(text) {
    const away = Boolean(shown) && shown !== original;
    const focus = shown?.navigation.focus;
    frameNote.textContent = text ?? (away ? `Neighborhood of ${kinds[focus.kind]} ${objectName(focus)}.` : "");
    returnButton.hidden = !away;
    frameBar.hidden = !frameNote.textContent && !away;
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

  // An object that the shown view does not contain: its name, ends and the explicit way to its neighborhood.
  function showOutside(row) {
    const { ref } = row;
    const actions = element("div", { class: "project-field-actions" },
      button("Open neighborhood", event => openNeighborhood(ref, event.currentTarget)));
    selection.dataset.objectRef = JSON.stringify(ref);
    selection.replaceChildren(
      element("div", { class: "project-object-heading" },
        element("h4", { tabindex: "-1" }, `${kinds[ref.kind]} ${objectName(ref)}`),
        element("span", { class: "project-status-mark", "data-tone": "caution" }, "Outside the diagram")),
      ...(row.ends ? [element("p", {}, `Ends: ${row.ends.join(" ↔ ")}`)] : []),
      actions,
      ...(ref.kind === "wire" || ref.kind === "physical" && row.ends ? [routePages(ref)] : []));
  }

  function select(key, { missing = false, reveal: show = false } = {}) {
    // A later choice replaces an opening neighborhood, its message and the previous object's route pages.
    stop("frame");
    stop("route");
    showFrame();
    const item = index.objects.get(key);
    const outside = !item && chosen && refKey(chosen.ref) === key ? chosen : undefined;
    selected = item?.id ?? (outside ? key : "");
    selection.hidden = !item && !outside && !missing;
    selection.toggleAttribute("data-outside", Boolean(outside));
    objectDetails.hidden = !item;
    if (!selected) delete selection.dataset.objectRef;
    picker.value = [...picker.options].some(option => option.value === selected) ? selected : "";
    const ref = item ? keyRef(selected) : null;
    if (show && !missing) scene.pin(key);
    scene.select(ref, { reveal: show });
    showChanges();
    if (outside) {
      objectDetails.replaceChildren();
      showOutside(outside);
      return;
    }
    if (!item) {
      selection.replaceChildren(element("p", { class: "project-muted" }, missing
        ? "The previous selection is outside this preview or is no longer present."
        : ""));
      objectDetails.replaceChildren();
      return;
    }
    selection.dataset.objectRef = JSON.stringify(ref);
    const location = locations.get(selected);
    const name = ref.kind === "wire" ? wireName(ref.id) : item.label;
    const header = element("div", { class: "project-object-heading" },
      element("h4", { tabindex: "-1" }, `${item.kind} ${name}`));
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
      // A neighborhood lists at most a wire's first carriers.
      if (focused) header.append(routePages(ref));
      facts.push(...item.value.directions.map(({ identity: [, from, to], capacity, metric, delay, delay_status: state }) =>
        element("p", {}, `${from} → ${to} · ${exactText(capacity)} · Metric ${exactText(metric)} · Delay ${state === "deferred" ? "deferred" : exactText(delay)}`)));
      tools.append(...["capacity", "metric"].map(field =>
        button(`Go to ${field}`, () => reveal(location?.fields[field], "value"))));
    } else if (ref.kind === "node") {
      facts.push(element("p", {}, item.value.site ? `Site: ${item.value.site}` : "Unplaced node"));
    } else if (ref.kind === "physical" && item.value.ends) {
      const omitted = item.value.omitted?.segments;
      facts.push(element("p", {}, item.value.ends.join(" ↔ ")),
        element("p", {}, omitted
          ? `Visible segments (route may be partial): ${item.value.segments.join(", ") || "None in this view"}`
          : `Segments: ${list(item.value.segments, String)}`),
        ...(omitted ? [routePages(ref)] : []));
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
      event.preventDefault();
      if (picker.options.length === 2) select(picker.options[1].value, { reveal: true });
      picker.focus();
    }
  }, { signal });
  picker.addEventListener("change", () => select(picker.value, { reveal: true }), { signal });

  // Draws one view of the accepted draft. Changing the view changes neither the model nor its comparison.
  function show(reply, { reset = false, camera, reveal: revealSelected = false } = {}) {
    shown = reply;
    ({ topology } = reply);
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
    waiting.hidden = true;
    content.hidden = false;
    // The whole model is searched only where the view can omit objects.
    modelSearch.hidden = !focused;
    const graph = projectDrawing(topology, topology.demands[0]?.sources[0], null, index.wireLabels, reply);
    const drawing = { graph, index, mode: navigation.mode, source: reply, focus: frameFocus,
      sources: [], destinations: [], physicalCount: navigation.counts.physical };
    if (camera) {
      scene.restore({ frame: drawing, view: scene.getView(), ref: index.objects.has(selected) ? keyRef(selected) : null, camera });
    } else {
      scene.render(drawing, { reset });
    }
    showMatches();
    select(selected, { missing: Boolean(selected), reveal: revealSelected });
    showFrame();
  }

  // Only this explicit action replaces the view: the same checked draft, drawn around one object.
  async function openNeighborhood(ref, trigger) {
    if (!binding) return;
    const reading = start("frame");
    showFrame("Opening the neighborhood…");
    try {
      const reply = await binding.read("/preview", { focus: ref }, reading);
      // A reply that arrives after the person moved elsewhere leaves the keyboard focus alone.
      const follow = document.activeElement === trigger;
      if (shown === original) originalCamera = scene.getCamera();
      selected = refKey(ref);
      scene.pin(selected);
      changeFrame(ref);
      show(reply, { reset: true, reveal: true });
      if (follow) focusHeading();
    } catch (error) {
      if (reading.aborted) return;
      showFrame(`Unable to open the neighborhood. ${error.message}`);
    }
  }

  // Rows describe the view they were found in: a new view drops them and keeps the query and selection.
  function changeFrame(focus) {
    frameFocus = focus;
    stop("search");
    clearFound();
  }

  function returnToPreview() {
    const camera = originalCamera;
    originalCamera = undefined;
    changeFrame(null);
    show(original, { camera });
    focusHeading();
  }

  function render(reply, delta, read) {
    endBinding();
    const controller = new AbortController();
    binding = { read, controller, signal: controller.signal };
    original = reply;
    difference = delta;
    originalCamera = undefined;
    frameFocus = null;
    // Rows and an outside selection belong to the previous draft.
    chosen = undefined;
    clearFound();
    show(reply, { reset: resetLayout });
    resetLayout = false;
    siteMap.present(reply.sites, reply.navigation.mode === "neighborhood" || reply.sites.map.layout === "map");
  }

  // An object of the map, which shows the whole model, can be outside the drawn neighborhood.
  function openObject(ref, trigger) {
    if (index.objects.has(refKey(ref))) select(refKey(ref), { reveal: true });
    else openNeighborhood(ref, trigger);
  }

  return {
    root, render,
    describeEmpty(message) { waiting.textContent = message; },
    hide({ reset = false } = {}) {
      endBinding();
      original = shown = originalCamera = chosen = undefined;
      frameFocus = null;
      clearFound();
      showFrame();
      waiting.hidden = false;
      content.hidden = true;
      delete root.dataset.coverage;
      delete selection.dataset.objectRef;
      if (reset) {
        scene.clearPins();
        resetLayout = true;
        selected = "";
        search.value = "";
      }
    },
  };
}
