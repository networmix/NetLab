// The case screen: one statement, one drawing and one table of losses. The link holds the record, the case,
// the demand, what is picked on the drawing and which cities are open, so a copied link shows the same.
import { boundaryDetails, boundaryLines, scaleText } from "./bottleneck.js";
import { dataTable } from "./data-table.js";
import { chooser, element, redraw, svgElement } from "./dom.js";
import { createDrawing, describePick, drawingKey, loadText, openedAfter, passingText, placeOf, sign, undrawnText } from "./network-drawing.js";
import { absent, distinctTexts, isLong, quantityText, timeTexts, unitText } from "./quantity.js";

// A connection has the load of its fullest link and direction, in words and as a step of its color.
const withLoads = (view, loads) => {
  if (!loads.steps) return view;
  const loaded = (item, reading) => reading ? { ...item, load: reading.step, text: [...item.text, loadText(reading)] } : item;
  const all = (items, readings) => items.map((item, i) => loaded(item, readings[i]));
  return { ...view, lines: all(view.lines, loads.lines), routeLoads: loads.routes.map(reading => reading && loaded({ text: [] }, reading)),
    insets: view.insets.map((inset, i) => ({ ...inset, bundles: all(inset.bundles, loads.insets[i]) })) };
};
const names = ends => ends.map(end => end.name).join(", ");
const casesListed = 500;
const objectsListed = 50;
const firstLinks = 5;
const failedNamed = 3;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// Two sites of one city go by their own names, others by those on the map.
const route = ({ from, to }) => {
  const by = key => [from, to].map(ends => [...new Set(ends.map(end => end[key]))].join(", "));
  const [a, b] = by("label");
  return (a === b ? by("name") : [a, b]).join(" → ");
};

const trackKinds = [["failed", "failed"], ["unhealthy", "unhealthy"], ["drained", "drained by automation"], ["work", "drained for work"], ["down", "down for work"], ["service", "in-service work"], ["wait", "work waits"]];
// No plan can have this name.
const failuresKey = "failures ";
const campaignKinds = [["stage", "campaign stage"], ["displaced", "displaced by later campaigns"]];

// Time in percent of the axis. The answer says which segments are drawn shorter, and how long.
function timeScale(segments) {
  const long = ({ start, stop }) => stop.approx - start.approx;
  const sizes = segments.map(item => item.drawn ? item.drawn.approx : long(item));
  const all = sizes.reduce((a, b) => a + b, 0);
  return moment => {
    let before = 0;
    for (const [i, item] of segments.entries()) {
      if (moment <= item.stop.approx || i === segments.length - 1) return 100 * (before + sizes[i] * (moment - item.start.approx) / long(item)) / all;
      before += sizes[i];
    }
  };
}

export function mount(outlet, context) {
  // The plans whose elements are listed, for the run on the screen.
  let openGroups = {}, drawnWidth;
  const lifetime = new AbortController();
  const statement = element("section", { class: "case-statement", "aria-live": "polite" });
  const drawing = createDrawing({ signal: lifetime.signal, onPick: pick, onOpen: open });
  const waiting = element("p", { class: "case-waiting", role: "status" });
  const figure = element("div", { class: "case-figure" }, drawing.root, waiting);
  const legend = element("div", { class: "case-legend" });
  const losses = element("section", { class: "case-losses" });
  const time = element("section", { class: "case-time" });
  const details = element("section", { class: "case-details", "aria-label": "Details" });
  const where = element("div", { class: "case-choice" });
  outlet.append(statement, time, element("div", { class: "case-pair" }, element("div", {}, figure, legend, details), losses));

  // What each part shows now, by the request it came from. A new choice asks only for what it changes.
  const shown = { facts: undefined, map: undefined, objects: undefined, links: undefined, state: undefined };
  let state = {}, facts, view, objects, links, pages, growing = false;

  async function update(next, signal) {
    if (!next.ref) throw new Error("this link names no case.");
    const { ref, demand, axis, opened, picked, loads: measure, failure_group: group } = next;
    let { snapshot } = next;
    if (growing || shown.facts !== JSON.stringify([snapshot, ref, demand, axis])) {
      if (!same(facts?.ref, ref)) empty(ref);
      // The first map may still hold the reader. Mark the choice in the rows already here.
      else if (!shown.map && snapshot === state.snapshot) drawLosses(demand);
      let answer;
      try {
        answer = await context.request("case", { snapshot, ref, demand, axis, map: false, page: { block: "cases", limit: casesListed } }, signal);
      } catch (error) {
        if (!facts && !signal.aborted) {
          where.hidden = true;
          context.crumbs("Case");
        }
        throw error;
      }
      // The record of a case is complete. While others are computed, only the snapshot for the links can change.
      const known = growing && same([facts?.ref, state.demand], [ref, demand]);
      const still = known && same({ ...next, snapshot: undefined }, shown.state);
      growing = answer.progress.running;
      if (still && growing) return;
      facts = known ? { ...answer, losses: facts.losses } : answer;
      if (!known) pages = facts.losses.rows;
      // The link of a finished answer now names this snapshot too.
      if (!growing) snapshot = answer.snapshot;
      shown.facts = JSON.stringify([snapshot, ref, demand, axis]);
      if (still) {
        state = { ...next, snapshot };
        describe();
        drawLegend();
        return;
      }
    }
    state = { ...next, snapshot };
    const asked = { snapshot, ref, demand, axis }, mapKey = JSON.stringify([ref, demand, opened, measure]);
    for (const part of [statement, time, losses, where]) part.hidden = false;
    describe();
    if (shown.map !== mapKey || group && view && view.group?.key !== group) {
      if (!view) waiting.textContent = "Drawing the network…";
      const { map, loads, failure_group: failed } = await context.request("case", { ...asked, map: true, opened, loads: measure, failure_group: group }, signal);
      const fresh = record !== ref.record_revision;
      record = ref.record_revision;
      waiting.textContent = map.status === "unavailable" ? map.message : "";
      view = map.status === "unavailable" ? undefined : { ...withLoads(map, loads), loads, group: failed };
      shown.map = mapKey;
      figure.toggleAttribute("data-empty", !view);
      if (view) drawing.show(view, choice(), fresh);
      else drawing.clear();
    } else if (view) {
      drawing.show(view, choice(), false);
    }
    drawLegend();
    const list = async (name, filter, limit, now) => {
      const key = filter && JSON.stringify([ref, filter]);
      if (shown[name] === key) return now;
      const page = filter && (await context.request("case", { snapshot, ref, axis, map: false, page: { block: "objects", limit, ...filter } }, signal)).objects;
      shown[name] = key;
      return page;
    };
    objects = await list("objects", filterOf(picked), objectsListed, objects);
    links = await list("links", passing(picked ?? followed()), firstLinks, links);
    drawDetails();
    shown.state = { ...next, snapshot: undefined };
  }

  let record;
  const choice = () => ({ picked: filterOf(state.picked) ?? state.picked, marks: followed() && view.group.marks, layered: Boolean(state.layers), boundary: boundary() });

  // Only an established boundary is drawn: the closest one that was found holds nothing.
  const boundary = () => facts.bottleneck?.status === "established" ? { ...facts.bottleneck.boundary, lines: [facts.bottleneck.text[0], ...boundaryLines(facts.bottleneck.name, facts.bottleneck)] } : undefined;

  // The group of failures that led to this case is followed until something else is picked.
  const followed = () => !state.picked && state.failure_group && view?.group || undefined;

  // The facts and the drawing of one case would pass for those of the next. The intervals of one run share its facts.
  function empty(ref) {
    if (!facts || !same({ ...facts.ref, interval: undefined }, { ...ref, interval: undefined })) {
      facts = undefined;
      for (const part of [statement, time, losses]) part.hidden = true;
    }
    shown.facts = shown.map = shown.objects = shown.links = shown.state = undefined;
    view = objects = links = undefined;
    drawing.clear();
    figure.removeAttribute("data-empty");
    for (const part of [legend, details]) part.replaceChildren();
  }

  // A city is only a group of sites, so the list of its objects is that of its sites.
  function filterOf(picked) {
    if (!picked || picked.city !== undefined) return undefined;
    const { object, ...filter } = picked;
    return filter;
  }

  // Links pass a node, a place or an element of a route: the one chosen in the list, or the site picked on the drawing.
  function passing(picked) {
    const [member] = picked?.members ?? [];
    const through = member ? (member.kind === "node" || member.kind === "physical" ? member : undefined)
      : picked?.object ?? (picked?.sites?.length === 1 ? picked.sites[0] : undefined);
    return through && { through };
  }

  // What was picked on the drawing is described under it, which can be below the window.
  let picking = false;

  function pick(picked, inside) {
    picking = true;
    const place = inside && picked && !same(picked, state.picked) ? placeOf(view, picked) : undefined;
    const opens = place && !view.insets.some(inset => same(inset.ref, place));
    context.change({ picked: same(picked, state.picked) ? undefined : picked, ...(picked ? {} : { failure_group: undefined }), ...(opens ? { opened: openedAfter(view, place, true) } : {}) }, { replace: true });
  }

  function open(ref, opens, from) {
    context.change({ opened: openedAfter(view, ref, opens, from) }, { replace: true });
  }

  function describe() {
    const { title, variant_label: variant, seed, cases, statement: said, same_loss: alike, ref } = facts;
    const path = [variant, seed == null ? undefined : `seed ${seed}`].filter(part => part != null).join(" · ");
    context.crumbs({ text: title, href: context.link("study", { selection: { question: ref.question, axis: state.axis } }) }, ...(path ? [path] : []),
      facts.label);
    const others = alike.next ? [" · ", element("a", { href: context.link("case", { ...state, ref: alike.next, opened: undefined, picked: undefined, loads: undefined, failure_group: undefined }),
      "data-focus": "alike" }, `same loss in ${alike.total === 2 ? "another case" : `${alike.total - 1} other cases`}`)] : [];
    const addresses = [...new Set(said.causes?.flatMap(cause => cause.addresses.flat()))].join("\n");
    const held = facts.bottleneck;
    redraw(statement, element("h2", {}, held ? [held.scale && `Scale ${scaleText(held.scale)}`, held.text[0]].filter(Boolean).join(" · ") : said.text),
      element("p", { class: "screen-note" }, said.details.join(" · "), ...others),
      said.cause_text ? element("p", { class: "screen-note", title: addresses }, said.cause_text) : "");
    const options = cases.rows.map(row => [JSON.stringify(row.ref), row.label]);
    const now = JSON.stringify(ref);
    if (!options.some(([value]) => value === now)) options.unshift([now, facts.label]);
    redraw(where, chooser("Case", "case", options, now, value =>
      context.change({ ref: JSON.parse(value), opened: undefined, picked: undefined, loads: undefined, failure_group: undefined })),
    element("a", { href: context.link("tables", cases.table_query) }, `All ${quantityText({ exact: `${cases.total}/1`, approx: cases.total })}`));
    drawLosses(state.demand);
    drawTime();
  }

  function drawLosses(selected) {
    losses.setAttribute("aria-label", facts.bottleneck ? "Bottleneck" : "Demands that lose traffic");
    // The statement already names what holds the network.
    if (facts.bottleneck) return redraw(losses, facts.bottleneck.status === "established" ? element("h2", {}, "Corridors") : "",
      ...boundaryDetails(facts.bottleneck.name, facts.bottleneck));
    const { losses: page } = facts, timed = facts.timed;
    const unit = unitText(pages.find(row => !absent(row.lost))?.lost.unit);
    const columns = [{ key: "demand", label: "Demand", note: unit, kind: "dimension" }, ...(timed
      ? [{ key: "lost", label: "Lost", kind: "metric", display: "number" }]
      : [{ key: "healthy_delivery", label: "No failure", kind: "metric", display: "number" },
        { key: "actual_delivery", label: "This case", kind: "metric", display: "number" },
        { key: "reason", label: "Cause", kind: "dimension" }])];
    const table = dataTable({
      label: page.text, columns, className: "case-rows",
      rows: pages.map(row => ({ ...row, id: row.demand, current: row.demand === selected })),
      cell(row, column) {
        if (column.key !== "demand") return {};
        const control = element("button", { type: "button", class: "case-demand", "aria-pressed": String(row.current), title: `${row.demand}: ${names(row.from)} → ${names(row.to)}`,
          "data-focus": `demand:${row.demand}` }, route(row));
        control.addEventListener("click", () => context.change({ demand: row.current ? undefined : row.demand }, { replace: true }));
        return { control };
      },
    });
    const left = page.total - pages.length;
    const more = element("button", { class: "action", type: "button", "data-focus": "more" }, `${left} more`);
    more.addEventListener("click", async () => {
      more.disabled = true;
      const key = shown.facts, { snapshot, ref, demand, axis } = state;
      const added = await context.more("case", { snapshot, ref, demand, axis, map: false, page: { block: "losses", limit: 100, cursor: facts.losses.next } });
      if (!added || key !== shown.facts) return;
      pages = [...pages, ...added.losses.rows];
      facts = { ...facts, losses: added.losses };
      drawLosses(state.demand);
      if (!added.losses.next) losses.querySelector(".screen-scroll").focus({ preventScroll: true });
    });
    redraw(losses, element("h2", {}, page.text), pages.length ? table : "", page.next ? element("p", {}, more) : "");
  }

  function drawLegend() {
    if (!view) return legend.replaceChildren();
    const mapped = view.map.layout === "map";
    const states = [...view.sites, ...view.lines, ...view.insets.flatMap(({ parts, bundles }) => [...parts, ...bundles])].map(item => item.state);
    const failed = [
      (view.breaks.length || states.includes("down")) && sign("net-sign-down", "failed", svgElement("g", { class: "net-line", "data-state": "down" }, svgElement("path", { class: "net-wire", d: "M0 7h20" })),
        svgElement("path", { class: "net-cross", d: "M6 3l8 8m0 -8l-8 8" })),
      (view.routes.length || states.includes("reduced")) && sign("net-sign-reduced", "some of the links failed", svgElement("path", { class: "net-part", d: "M1 7h18" })),
      view.losses?.total && sign("net-sign-lost", `lost on the way here${facts.timeline?.interval != null ? ` in ${facts.timeline.intervals[facts.timeline.interval].period}` : ""}, all demands`, svgElement("circle", { class: "net-lost", cx: 10, cy: 7, r: 6 }))].filter(Boolean);
    const held = boundary();
    const bounds = held ? [sign("net-sign-side", facts.bottleneck.name, svgElement("circle", { class: "net-side", cx: 10, cy: 7, r: 6 })),
      sign("net-sign-corridor", `corridors: ${held.load && facts.bottleneck.scale ? `in use at ${scaleText(facts.bottleneck.scale)} of capacity` : "capacity"}, ${unitText(held.capacity.unit)}`,
        svgElement("path", { class: "net-corridor", d: "M3 7h14", "stroke-width": 9 }), svgElement("path", { class: "net-corridor-inside", d: "M3 7h14", "stroke-width": 5 }),
        svgElement("path", { class: "net-wire", d: "M1 7h18", "stroke-width": 2 }))] : [];
    const layers = element("button", { class: "action", type: "button", "aria-pressed": String(Boolean(state.layers)), "data-focus": "layers" },
      state.layers ? "Back to map" : "Layers");
    layers.addEventListener("click", () => context.change({ layers: state.layers ? undefined : true }, { replace: true }));
    const all = element("button", { class: "case-link", type: "button", "data-focus": "down" }, "All failed links");
    all.addEventListener("click", () => context.change({ picked: { failed: true } }, { replace: true }));
    const find = element("input", { type: "text", "aria-label": "Find a link, node or demand", placeholder: "Find a link, node or demand",
      value: state.picked?.query ?? "", spellcheck: "false", autocomplete: "off", "data-focus": "find" });
    find.addEventListener("change", () => {
      find.dataset.sent = find.value;
      const query = find.value.trim();
      context.change({ picked: query ? { query } : undefined }, { replace: true });
    });
    const failing = view.insets.filter(({ parts, bundles }) => [...parts, ...bundles].some(item => item.state !== "up")).length;
    const hidden = [view.insets_total > failing ? `${failing} of ${view.insets_total} places with a failure inside are open` : "",
      undrawnText(view)].filter(Boolean);
    // The loads came with the drawing, which outlives an answer. Their table is among the records of the answer now shown.
    const { source, reason, message, table_query: measured, steps } = view.loads;
    const { table_query: current } = facts.cases, rows = measured && { ...measured, snapshot: current.snapshot, selection: current.selection };
    const loads = steps ? [element("li", { class: "case-loads" }, "load of the fullest link, all domains and meshes added:", ...steps.map((text, i) => element("span", {},
      svgElement("svg", { class: "net-sign", viewBox: "0 0 20 14", "aria-hidden": "true" }, svgElement("g", { class: "net-line", "data-load": i },
        svgElement("path", { class: "net-wire", d: "M1 7h18", "stroke-width": 4 }))), text)))] : [];
    const measure = element("button", { class: "case-link", type: "button", "data-focus": "loads" }, "Recompute link loads");
    measure.addEventListener("click", () => {
      measure.disabled = true;
      measure.textContent = "Recomputing link loads…";
      context.change({ loads: true }, { replace: true });
    });
    redraw(legend, element("div", { class: "case-key" }, element("ul", {}, ...bounds, ...failed, ...drawingKey(view), ...loads),
      element("div", { class: "case-tools" }, find, mapped ? layers : "")),
    element("p", { class: "screen-note" }, view.text[1], ...(facts.healthy ? [] : [" · ", all]), hidden.length ? ` · ${hidden.join(" · ")}` : "",
      ...(rows ? [" · ", element("a", { href: context.link("tables", rows) }, source === "recomputed" ? "Link loads, recomputed" : "Link loads")]
        : steps ? [] : [" · ", reason === "loads-unpublished" ? measure : message])));
  }

  function drawDetails() {
    const picked = state.picked ?? followed();
    if (!picked || !view) return details.replaceChildren();
    const { title, address, text, parts } = state.picked ? describePick(view, picked) : describeGroup(picked);
    const close = element("button", { class: "action", type: "button", "data-focus": "close" }, "Close");
    close.addEventListener("click", () => context.change(state.picked ? { picked: undefined } : { failure_group: undefined }, { replace: true }));
    // The rows of a page and the button for the rest.
    const listed = (name, page, filter, keep) => {
      if (!page?.rows.length) return [];
      const more = element("button", { class: "action", type: "button", "data-focus": name }, `${page.total - page.rows.length} more`);
      more.addEventListener("click", async () => {
        more.disabled = true;
        const key = shown[name], { snapshot, ref, axis } = state;
        const added = await context.more("case", { snapshot, ref, axis, map: false,
          page: { block: "objects", limit: objectsListed, cursor: page.next, ...filter } });
        if (!added || key !== shown[name]) return;
        keep({ ...added.objects, rows: [...page.rows, ...added.objects.rows] });
        drawDetails();
      });
      return [element("ul", {}, ...page.rows.map(objectRow)), page.next ? more : ""];
    };
    const over = passing(picked);
    redraw(details, element("h2", { title: address }, title), close, ...text.map(part => element("p", { class: "screen-note" }, part)),
      parts.length ? element("ul", {}, ...parts.map(link)) : "",
      objects ? element("p", {}, objects.total ? `${objects.total} ${objects.total === 1 ? "object" : "objects"}` : "Nothing found") : "",
      ...listed("objects", objects, filterOf(picked), page => { objects = page; }),
      links ? element("section", { "aria-label": "Links through the object" }, element("h3", {}, `Links through ${state.picked ? over.through.id : title}`),
        element("p", { class: "screen-note" }, passingText(links.through)), ...listed("links", links, over, page => { links = page; })) : "");
    if (picking) details.scrollIntoView({ block: "nearest" });
    picking = false;
  }

  // The whole stretch is on the drawing; here is what of it failed. A case stands for all draws with one outcome,
  // so not all of these failed at once.
  function describeGroup({ label, address, note, failed_members: failed }) {
    const named = failed.slice(0, failedNamed).map(({ id }) => [id].flat().join(" · "));
    const rest = failed.length - named.length;
    return { title: label, address, parts: [], text: note
      ? [note, `failed in the draws of this case: ${named.join(", ")}${rest ? ` and ${rest} more` : ""}`] : [] };
  }

  function link({ name, text, picked }) {
    const control = element("button", { class: "case-link", type: "button", "data-focus": `pick:${name}` }, name);
    control.addEventListener("click", () => context.change({ picked }, { replace: true }));
    return element("li", {}, control, text.length ? ` · ${text.join(" · ")}` : "");
  }

  // Of the objects, a demand can be followed on the drawing; the others say what the case did to them, and a node
  // or a physical object lists the links through it.
  function objectRow({ ref, label, text }) {
    if (ref.kind !== "demand") {
      const chosen = same(ref, state.picked?.object);
      const name = ref.kind === "wire" ? label : element("button", { class: "case-link", type: "button", "aria-pressed": String(chosen), "data-focus": `object:${ref.kind}:${ref.id}` }, label);
      if (ref.kind !== "wire") name.addEventListener("click", () => context.change({ picked: { ...state.picked, object: chosen ? undefined : ref } }, { replace: true }));
      return element("li", { "data-state": text.length ? "reduced" : "up" }, name, text.length ? element("span", {}, ` · ${text.join(" · ")}`) : "");
    }
    const control = element("button", { class: "case-link", type: "button", "data-focus": `follow:${ref.id}` }, label);
    control.addEventListener("click", () => context.change({ demand: ref.id }, { replace: true }));
    return element("li", {}, control, " · show on the drawing");
  }

  // The numbers of the time axis that fit depend on its width.
  const size = new ResizeObserver(() => {
    if (facts?.timeline?.tracks && time.clientWidth !== drawnWidth) drawTime();
  });
  size.observe(time);
  lifetime.signal.addEventListener("abort", () => size.disconnect(), { once: true });

  // The measured intervals of a run in time: a bar for each, as high as what was lost in it.
  function drawTime() {
    if (!facts.timeline) return time.replaceChildren();
    const { intervals, unit, events, tracks, static: still } = facts.timeline;
    const dates = timeTexts((events ?? []).map(item => item.instant));
    const eventList = events?.length ? element("details", {},
      element("summary", { "data-focus": "time-events" }, "Events over time"),
      element("ol", {}, ...events.map(({ text }, i) =>
        element("li", {}, element("strong", {}, dates[i]), " · ", text)))) : "";
    if (!intervals.length && !tracks) return redraw(time, eventList);
    // Many tasks start as one line for each plan. A few are all shown.
    if (tracks && openGroups.run !== state.ref.record_revision) openGroups = { run: state.ref.record_revision, names: new Set(tracks.rows.length + (tracks.failures?.rows.length ?? 0) > 12 ? [] : [failuresKey, ...tracks.groups.map(item => item.name), ...tracks.campaigns.map(item => `campaign ${item.name}`)]) };
    const segments = tracks?.segments ?? [{ start: intervals[0].start, stop: intervals.at(-1).stop }];
    const at = timeScale(segments), shorter = segments.filter(item => item.drawn);
    const place = (node, { start, stop }) => {
      node.style.insetInlineStart = `${at(start.approx)}%`;
      node.style.inlineSize = `${at(stop.approx) - at(start.approx)}%`;
      return node;
    };
    const chosen = state.ref.interval ?? facts.timeline.interval;
    const show = i => context.change({ ref: { ...state.ref, interval: i } }, { replace: true });
    const most = Math.max(...intervals.map(item => item.lost.approx));
    const row = element("div", { class: "case-intervals", role: "group", "aria-label": "Time" }, ...intervals.map((item, i) => {
      const text = `${item.period}, ${quantityText(item.lost, "number", true)} lost`;
      const bar = place(element("button", { type: "button", "aria-pressed": String(i === chosen), "aria-label": text, title: text, "data-focus": `interval:${i}` },
        ...(item.lost.approx ? [element("span", {})] : [])), item);
      if (item.lost.approx) bar.firstChild.style.blockSize = `${100 * item.lost.approx / most}%`;
      bar.addEventListener("click", () => show(i));
      return bar;
    }));
    const now = intervals[chosen];
    const lostText = ({ period, lost, offered }) => {
      const [part, all] = distinctTexts(lost, offered), rate = unitText(lost.unit);
      return `${period}: ${part} ${rate} of ${all} ${rate} lost`;
    };
    const barOf = (bar, focus, label = "") => {
      const text = `${bar.text}, ${bar.period}`;
      const node = place(element("button", { type: "button", class: "case-bar", "data-kind": bar.kind, ...(bar.interrupted ? { "data-interrupted": "" } : {}), "aria-label": text, title: text, "data-focus": focus }, ...(label ? [element("span", {}, label)] : [])), bar);
      node.addEventListener("click", () => show(intervals.findIndex(item => item.stop.approx > bar.start.approx)));
      return node;
    };
    // A label can be over several waits, which say their own reasons on hover.
    const waitLabel = item => place(element("span", { class: "case-wait-label", "aria-hidden": "true" }, item.text), item);
    const track = (kind, ...bars) => element("div", { class: `case-track ${kind}` }, ...bars);
    // A button that lists the elements of a line below it.
    const opener = (key, label) => {
      const control = element("button", { type: "button", class: "case-group", "aria-expanded": String(openGroups.names.has(key)), "data-focus": `group:${key}` }, label);
      control.addEventListener("click", () => {
        if (!openGroups.names.delete(key)) openGroups.names.add(key);
        drawTime();
      });
      return control;
    };
    const campaignLane = ({ name, notes, bars, rows, rows_omitted }) => [element("span", { class: "case-lane" }, rows.length ? opener(`campaign ${name}`, rows_omitted ? `${name} · first ${rows.length}` : name) : name, ...notes.map(note => element("small", {}, note))),
      track("case-campaign", ...bars.map((bar, i) => barOf(bar, `campaign:${name}:${i}`, bar.label)))];
    // The height of a colour is the share of the targets with that value. More values than colours share a grey.
    const swatch = colour => element("i", { class: "case-value", "data-colour": String(colour ?? "rest") });
    const valueLane = ({ name, targets, note, values, values_omitted: rest, steps }) => [
      element("span", { class: "case-lane" }, name, element("small", {}, note),
        element("small", { class: "case-values" }, ...values.map((value, i) => element("span", {}, swatch(i), value)), ...(rest ? [element("span", {}, swatch(null), `${rest} more`)] : []))),
      track("case-shares", ...steps.flatMap(({ parts, ...step }, i) => parts.map(({ colour, text, count, below }, j) => {
        const node = barOf({ ...step, text }, `value:${name}:${i}:${j}`);
        node.dataset.colour = String(colour ?? "rest");
        node.style.blockSize = `${100 * count / targets}%`;
        node.style.insetBlockEnd = `${100 * below / targets}%`;
        return node;
      })))];
    const rowLane = ({ name, group, bars, labels }) => [element("span", { class: "case-lane case-member" }, name),
      element("div", { class: "case-track" }, ...bars.map((bar, i) => barOf(bar, `bar:${group}:${name}:${i}`)), ...labels.map(waitLabel))];
    // The height of a step is how many elements work at once. Health is a strip, as in the line of one element.
    const groupLane = ({ name, key = name, members, steps, waits }) => {
      const top = Math.max(...steps.map(({ counts }) => counts.failed + counts.down + counts.work + counts.service), 0);
      const parts = steps.flatMap(({ counts, ...step }, i) => trackKinds.filter(([kind]) => counts[kind]).map(([kind, label]) => {
        const node = barOf({ ...step, kind, text: `${counts[kind]} ${label}` }, `step:${name}:${kind}:${i}`);
        const below = { failed: 0, down: 0, work: counts.down, service: counts.down + counts.work }[kind];
        if (below !== undefined) {
          node.style.blockSize = `${22 * counts[kind] / top}px`;
          node.style.insetBlockEnd = `${17 + 22 * below / top}px`;
        }
        return node;
      }));
      return [element("span", { class: "case-lane" }, opener(key, `${name} · ${members}`), ...(top ? [element("small", {}, `max ${top} at once`)] : [])),
        element("div", { class: "case-track case-sum" }, ...parts, ...waits.map((wait, i) => barOf({ ...wait, kind: "wait" }, `wait:${name}:${i}`)), ...waits.map(waitLabel))];
    };
    const failed = tracks?.failures;
    // One failed element needs no sum.
    const failureLanes = !failed ? [] : failed.members === 1 ? [rowLane({ ...failed.rows[0], name: `${failed.rows[0].name} failed` })]
      : [groupLane({ ...failed, key: failuresKey }), ...(openGroups.names.has(failuresKey) ? failed.rows.map(rowLane) : [])];
    const lanes = tracks ? [...failureLanes, ...tracks.values.map(valueLane), ...tracks.campaigns.flatMap(item => [campaignLane(item), ...(openGroups.names.has(`campaign ${item.name}`) ? item.rows.map(rowLane) : [])]), ...tracks.groups.flatMap(group => [groupLane(group), ...(openGroups.names.has(group.name) ? tracks.rows.filter(item => item.group === group.name).map(rowLane) : [])])] : [];
    if (intervals.length) lanes.unshift([...(tracks ? [element("span", { class: "case-lane case-scale" }, element("span", {}, most ? quantityText(intervals.find(item => item.lost.approx === most).lost, "number", true) : ""), element("span", {}, "lost"), element("span", {}, "0"))] : []), row]);
    // The chosen interval says what it lost right above its own bar.
    if (now && tracks) {
      const said = element("span", {}, lostText(now));
      const from = at(now.start.approx), to = at(now.stop.approx);
      if (from < 60) said.style.insetInlineStart = `${from}%`;
      else said.style.insetInlineEnd = `${100 - to}%`;
      lanes.unshift([element("span", { class: "case-lane" }), element("div", { class: "case-said" }, said)]);
    }
    for (const [i, cells] of lanes.entries()) for (const cell of cells) cell.style.gridRow = i + 1;
    // The ends of the axis come first, then those of each stretch drawn to scale, then changes of the loss, of health and of work.
    // A moment is left out where its number would touch one that is already there.
    // A character takes about 9 pixels of the axis, which has the page without the names on its left.
    // On a long axis each number has its own units.
    const long = isLong(segments.at(-1).stop), markTexts = marks => long ? timeTexts(marks) : distinctTexts(...marks);
    drawnWidth = time.clientWidth;
    const taken = [], axis = Math.max(drawnWidth - 140, 48);
    const marks = tracks ? [
      [segments[0].start, 0], [segments.at(-1).stop, 1],
      ...segments.filter(item => !item.quiet).flatMap(item => [[item.start, 0], [item.stop, 1]]),
      ...intervals.filter((item, i) => i && item.lost.approx !== intervals[i - 1].lost.approx).map(item => [item.start, 0.5]),
      ...(failed?.steps ?? []).flatMap(item => [[item.start, 0.5], [item.stop, 0.5]]),
      ...tracks.campaigns.flatMap(({ bars }) => bars.map(item => [item.start, 0.5])),
      ...tracks.groups.flatMap(({ steps }) => steps.flatMap(item => [[item.start, 0.5], [item.stop, 0.5]])),
    ] : [];
    const written = markTexts(marks.map(([mark]) => mark));
    const moments = marks.flatMap(([mark, side], i) => {
      const text = written[i], x = at(mark.approx), wide = 100 * (9 * text.length + 8) / axis, from = x - side * wide, to = from + wide;
      if (from < -0.01 || to > 100.01 || taken.some(other => from < other.to && other.from < to)) return [];
      taken.push({ from, to });
      return [{ text, x, side }];
    });
    const [first, last] = markTexts([segments[0].start, segments.at(-1).stop]);
    const put = (node, x) => {
      node.style.insetInlineStart = `${x}%`;
      return node;
    };
    const labels = element("div", { class: "case-marks" }, ...moments.map(({ text, x, side }) => put(element("span", { "data-side": String(side) }, text), x)));
    const layer = (name, ...nodes) => {
      const node = element("div", { class: `case-over ${name}`, "aria-hidden": "true" }, ...nodes);
      node.style.gridRow = `${now ? 2 : 1} / ${lanes.length + 1}`;
      return node;
    };
    const under = layer("case-under", ...shorter.map(item => place(element("i", { class: "case-quiet" }), item)), ...moments.map(({ x }) => put(element("i", { class: "case-tick" }), x)));
    const over = layer("", ...(now ? [place(element("i", { class: "case-now" }), now)] : []));
    redraw(time, element("h2", {}, !tracks ? "Traffic lost over time" : intervals.length ? "Loss, health and work over time" : "Health and work over time"),
      element("div", { class: "case-tracks", ...(tracks ? { "data-lanes": "" } : {}) },
        ...(tracks ? [under] : []), ...lanes.flat(), ...(tracks ? [over] : []),
        ...(tracks ? [element("span", { class: "case-lane" }, long ? "time" : unit), labels] : [])),
      ...(tracks ? [element("ul", { class: "case-track-key" }, ...[...campaignKinds.filter(([kind]) => tracks.campaigns.some(({ bars }) => bars.some(bar => bar.kind === kind))), ...trackKinds.filter(([kind]) => kind === "failed" ? failed : kind !== "service" || tracks.groups.some(({ steps }) => steps.some(({ counts }) => counts.service)))].map(([kind, label]) =>
        element("li", {}, element("i", { class: "case-bar", "data-kind": kind }), label)),
        ...(shorter.length ? [element("li", {}, element("i", { class: "case-quiet" }), "time drawn shorter")] : []))] : []),
      element("p", { class: "screen-note case-ends" },
        element("span", {}, tracks ? "" : first), element("span", {},
          now && !tracks ? lostText(now) : ""),
        element("span", {}, tracks ? "" : long ? last : `${last} ${unit}`)),
      element("p", { class: "screen-note case-static" }, ...(still ? ["Static case ", element("a", { href: context.link("case", { ref: still.ref, axis: state.axis }) }, still.label), `: ${still.text}`] : [])), eventList);
  }

  return { update, actions: [where] };
}
