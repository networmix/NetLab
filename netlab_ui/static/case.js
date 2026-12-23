// The case screen: one statement, one drawing and one table of losses. The link holds the record, the case,
// the demand, what is picked on the drawing and which cities are open, so a copied link shows the same.
import { dataTable } from "./data-table.js";
import { chooser, element, redraw, svgElement } from "./dom.js";
import { createDrawing, routeText } from "./network-drawing.js";
import { absent, quantityText, unitText } from "./quantity.js";

// A connection has the load of its fullest link and direction, in words and as a step of its color.
const withLoads = (view, loads) => {
  if (!loads.steps) return view;
  const loaded = (item, reading) => reading ? { ...item, load: reading.step, text: [...item.text,
    `fullest link: ${quantityText(reading.load)} of ${quantityText(reading.capacity, "number", true)} (${quantityText(reading.utilization, "percent")})`] } : item;
  const all = (items, readings) => items.map((item, i) => loaded(item, readings[i]));
  return { ...view, lines: all(view.lines, loads.lines), routeLoads: loads.routes.map(reading => reading && loaded({ text: [] }, reading)),
    insets: view.insets.map((inset, i) => ({ ...inset, bundles: all(inset.bundles, loads.insets[i]) })) };
};
const names = ends => ends.map(end => end.name).join(", ");
const casesListed = 500;
const objectsListed = 50;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// Two sites of one city go by their own names, others by those on the map.
const route = ({ from, to }) => {
  const by = key => [from, to].map(ends => [...new Set(ends.map(end => end[key]))].join(", "));
  const [a, b] = by("label");
  return (a === b ? by("name") : [a, b]).join(" → ");
};

export function mount(outlet, context) {
  const lifetime = new AbortController();
  const statement = element("section", { class: "case-statement", "aria-live": "polite" });
  const drawing = createDrawing({ signal: lifetime.signal, onPick: pick, onOpen: open });
  const waiting = element("p", { class: "case-waiting", role: "status" });
  const figure = element("div", { class: "case-figure" }, drawing.root, waiting);
  const legend = element("div", { class: "case-legend" });
  const losses = element("section", { class: "case-losses", "aria-label": "Demands that lose traffic" });
  const time = element("section", { class: "case-time" });
  const details = element("section", { class: "case-details", "aria-label": "Details" });
  const where = element("div", { class: "case-choice" });
  outlet.append(statement, time, element("div", { class: "case-pair" }, element("div", {}, figure, legend, details), losses));

  // What each part shows now, by the request it came from. A new choice asks only for what it changes.
  const shown = { facts: undefined, map: undefined, objects: undefined };
  let state = {}, facts, view, objects, pages;

  async function update(next, signal) {
    if (!next.ref) throw new Error("this link names no case.");
    const { ref, demand, opened, picked, loads: measure } = next;
    let { snapshot } = next;
    if (shown.facts !== JSON.stringify([snapshot, ref, demand])) {
      if (!same(facts?.ref, ref)) empty(ref);
      let answer;
      try {
        answer = await context.request("case", { snapshot, ref, demand, map: false, page: { block: "cases", limit: casesListed } }, signal);
      } catch (error) {
        if (!facts && !signal.aborted) {
          where.hidden = true;
          context.crumbs("Case");
        }
        throw error;
      }
      facts = answer;
      pages = facts.losses.rows;
      // The link of a finished answer now names this snapshot too.
      if (!answer.progress.running) snapshot = answer.snapshot;
      shown.facts = JSON.stringify([snapshot, ref, demand]);
    }
    state = { ...next, snapshot };
    const asked = { snapshot, ref, demand }, mapKey = JSON.stringify([asked, opened, measure]);
    for (const part of [statement, time, losses, where]) part.hidden = false;
    describe();
    if (shown.map !== mapKey) {
      if (!view) waiting.textContent = "Drawing the network…";
      const { map, loads } = await context.request("case", { ...asked, map: true, opened, loads: measure }, signal);
      const fresh = record !== ref.record_revision;
      record = ref.record_revision;
      waiting.textContent = map.status === "unavailable" ? map.message : "";
      view = map.status === "unavailable" ? undefined : withLoads(map, loads);
      facts = { ...facts, loads };
      shown.map = mapKey;
      figure.toggleAttribute("data-empty", !view);
      if (view) drawing.show(view, choice(), fresh);
      else drawing.clear();
    } else if (view) {
      drawing.show(view, choice(), false);
    }
    drawLegend();
    const listed = filterOf(picked), objectsKey = listed && JSON.stringify([snapshot, ref, listed]);
    if (shown.objects !== objectsKey) {
      objects = listed && (await context.request("case", { snapshot, ref, map: false,
        page: { block: "objects", limit: objectsListed, ...listed } }, signal)).objects;
      shown.objects = objectsKey;
    }
    drawDetails();
  }

  let record;
  const choice = () => ({ picked: state.picked, layered: Boolean(state.layers) });

  // The facts and the drawing of one case would pass for those of the next. The intervals of one run share its facts.
  function empty(ref) {
    if (!facts || !same({ ...facts.ref, interval: undefined }, { ...ref, interval: undefined })) {
      facts = undefined;
      for (const part of [statement, time, losses]) part.hidden = true;
    }
    shown.facts = shown.map = shown.objects = undefined;
    view = objects = undefined;
    drawing.clear();
    figure.removeAttribute("data-empty");
    for (const part of [legend, details]) part.replaceChildren();
  }

  // A city is only a group of sites, so the list of its objects is that of its sites.
  function filterOf(picked) {
    return picked && picked.city === undefined ? picked : undefined;
  }

  // What was picked on the drawing is described under it, which can be below the window.
  let picking = false;

  function pick(picked, inside) {
    picking = true;
    const opens = inside && picked && !same(picked, state.picked) ? placeOf(picked) : undefined;
    context.change({ picked: same(picked, state.picked) ? undefined : picked, ...(opens ? { opened: added(opens) } : {}) }, { replace: true });
  }

  // The place whose inside a pick can show, if it has one.
  function placeOf({ city, sites }) {
    if (city !== undefined) return { kind: "city", id: city };
    const site = sites.length === 1 && view.sites.find(item => same(item.ref, sites[0]));
    return site && site.nodes > 1 ? site.ref : undefined;
  }

  const openedNow = () => view.insets.map(inset => inset.ref);
  const added = ref => openedNow().some(item => same(item, ref)) ? state.opened : [...openedNow(), ref];

  // An opened site of a city takes the place of the city, which its Close gives back.
  function open(ref, opens, from) {
    const others = openedNow().filter(item => !same(item, ref) && !same(item, from));
    const site = !opens && ref.kind !== "city" && view.sites.find(item => same(item.ref, ref));
    const around = site && site.city != null && view.sites.filter(item => item.city === site.city).length > 1
      ? [{ kind: "city", id: site.city }] : [];
    context.change({ opened: opens ? [...others, ref] : [...others, ...around] }, { replace: true });
  }

  function describe() {
    const { title, variant_label: variant, seed, cases, statement: said, same_loss: alike, ref } = facts;
    const path = [variant, seed == null ? undefined : `seed ${seed}`].filter(part => part != null).join(" · ");
    context.crumbs({ text: title, href: context.link("study", { selection: { question: ref.question } }) }, ...(path ? [path] : []),
      facts.label);
    const others = alike.next ? [" · ", element("a", { href: context.link("case", { ...state, ref: alike.next, opened: undefined, picked: undefined, loads: undefined }),
      "data-focus": "alike" }, `same loss in ${alike.total === 2 ? "another case" : `${alike.total - 1} other cases`}`)] : [];
    redraw(statement, element("h2", {}, said.text),
      element("p", { class: "screen-note" }, said.details.join(" · "), ...others));
    const options = cases.rows.map(row => [JSON.stringify(row.ref), row.label]);
    const now = JSON.stringify(ref);
    if (!options.some(([value]) => value === now)) options.unshift([now, facts.label]);
    redraw(where, chooser("Case", "case", options, now, value =>
      context.change({ ref: JSON.parse(value), opened: undefined, picked: undefined, loads: undefined })),
    element("a", { href: context.link("tables", cases.table_query) }, `All ${quantityText({ exact: `${cases.total}/1`, approx: cases.total })}`));
    drawLosses();
    drawTime();
  }

  function drawLosses() {
    const { losses: page } = facts, timed = facts.timed;
    const unit = unitText(pages.find(row => !absent(row.lost))?.lost.unit);
    const columns = [{ key: "demand", label: "Demand", note: unit, kind: "dimension" }, ...(timed
      ? [{ key: "lost", label: "Lost", kind: "metric", display: "number" }]
      : [{ key: "healthy_delivery", label: "No failure", kind: "metric", display: "number" },
        { key: "actual_delivery", label: "This case", kind: "metric", display: "number" },
        { key: "reason", label: "Cause", kind: "dimension" }])];
    const table = dataTable({
      label: page.text, columns, className: "case-rows",
      rows: pages.map(row => ({ ...row, id: row.demand, current: row.demand === state.demand })),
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
      const key = shown.facts, { snapshot, ref, demand } = state;
      const added = await context.more("case", { snapshot, ref, demand, map: false, page: { block: "losses", limit: 100, cursor: facts.losses.next } });
      if (!added || key !== shown.facts) return;
      pages = [...pages, ...added.losses.rows];
      facts = { ...facts, losses: added.losses };
      drawLosses();
      if (!added.losses.next) losses.querySelector(".screen-scroll").focus({ preventScroll: true });
    });
    redraw(losses, element("h2", {}, page.text), pages.length ? table : "", page.next ? element("p", {}, more) : "");
  }

  function drawLegend() {
    if (!view) return legend.replaceChildren();
    const mapped = view.map.layout === "map";
    const sign = (className, text, ...shapes) => element("li", {}, svgElement("svg", { class: `case-sign ${className}`, viewBox: "0 0 20 14", "aria-hidden": "true" }, ...shapes), text);
    const states = [...view.sites, ...view.lines, ...view.insets.flatMap(({ parts, bundles }) => [...parts, ...bundles])].map(item => item.state);
    const failed = [
      (view.breaks.length || states.includes("down")) && sign("net-sign-down", "failed", svgElement("g", { class: "net-line", "data-state": "down" }, svgElement("path", { class: "net-wire", d: "M0 7h20" })),
        svgElement("path", { class: "net-cross", d: "M6 3l8 8m0 -8l-8 8" })),
      (view.routes.length || states.includes("reduced")) && sign("net-sign-reduced", "some of the links failed", svgElement("path", { class: "net-part", d: "M1 7h18" })),
      view.losses?.total && sign("net-sign-lost", `lost on the way here${facts.timeline?.interval != null ? ` in ${facts.timeline.intervals[facts.timeline.interval].period}` : ""}, all demands`, svgElement("circle", { class: "net-lost", cx: 10, cy: 7, r: 6 }))].filter(Boolean);
    const demand = view.demand ? [sign("net-sign-from", "from", svgElement("circle", { class: "net-from", cx: 10, cy: 7, r: 4.5 })),
      sign("net-sign-to", "to", svgElement("circle", { class: "net-to", cx: 10, cy: 7, r: 5.5 }))] : [];
    const estimated = mapped && (view.map.routes.some(route => route.source !== "stated") || view.sites.some(site => site.source === "estimated"))
      ? [sign("net-sign-guess", "place estimated from lengths", svgElement("path", { class: "net-guess", d: "M1 7h18" }))] : [];
    const layers = element("button", { class: "action", type: "button", "aria-pressed": String(Boolean(state.layers)), "data-focus": "layers" },
      state.layers ? "Back to map" : "Layers");
    layers.addEventListener("click", () => context.change({ layers: state.layers ? undefined : true }, { replace: true }));
    const all = element("button", { class: "case-link", type: "button", "data-focus": "down" }, "All failed links");
    all.addEventListener("click", () => context.change({ picked: { down: true } }, { replace: true }));
    const find = element("input", { type: "text", "aria-label": "Find a link, node or demand", placeholder: "Find a link, node or demand",
      value: state.picked?.query ?? "", spellcheck: "false", autocomplete: "off", "data-focus": "find" });
    find.addEventListener("change", () => {
      find.dataset.sent = find.value;
      const query = find.value.trim();
      context.change({ picked: query ? { query } : undefined }, { replace: true });
    });
    const failing = view.insets.filter(({ parts, bundles }) => [...parts, ...bundles].some(item => item.state !== "up")).length;
    const undrawn = [[view.omitted.sites, "sites"], [view.omitted.lines, "connections"]].filter(([count]) => count);
    const hidden = [view.insets_total > failing ? `${failing} of ${view.insets_total} places with a failure inside are open` : "",
      undrawn.length ? `not drawn: ${undrawn.map(([count, name]) => `${count} ${name}`).join(", ")}` : ""].filter(Boolean);
    const { source, reason, message, table_query: rows, steps } = facts.loads;
    const loads = steps ? [element("li", { class: "case-loads" }, "load of the fullest link:", ...steps.map((text, i) => element("span", {},
      svgElement("svg", { class: "case-sign", viewBox: "0 0 20 14", "aria-hidden": "true" }, svgElement("g", { class: "net-line", "data-load": i },
        svgElement("path", { class: "net-wire", d: "M1 7h18", "stroke-width": 4 }))), text)))] : [];
    const measure = element("button", { class: "case-link", type: "button", "data-focus": "loads" }, "Recompute link loads");
    measure.addEventListener("click", () => {
      measure.disabled = true;
      measure.textContent = "Recomputing link loads…";
      context.change({ loads: true }, { replace: true });
    });
    redraw(legend, element("div", { class: "case-key" }, element("ul", {}, ...failed, ...demand, element("li", {}, "width: capacity"), ...estimated, ...loads),
      element("div", { class: "case-tools" }, find, mapped ? layers : "")),
    element("p", { class: "screen-note" }, view.text[1], ...(facts.healthy ? [] : [" · ", all]), hidden.length ? ` · ${hidden.join(" · ")}` : "",
      ...(rows ? [" · ", element("a", { href: context.link("tables", rows) }, source === "recomputed" ? "Link loads, recomputed" : "Link loads")]
        : steps ? [] : [" · ", reason === "loads-unpublished" ? measure : message])));
  }

  function drawDetails() {
    const { picked } = state;
    if (!picked || !view) return details.replaceChildren();
    const line = picked.sites?.length === 2 && view.lines.find(item => same(item.ends.map(i => view.sites[i].ref), picked.sites));
    const site = picked.sites?.length === 1 && view.sites.find(item => same(item.ref, picked.sites[0]));
    const city = picked.city === undefined ? undefined : view.cities[picked.city];
    const text = site?.text ?? line?.text ?? city?.text ?? (picked.route === undefined ? [] : routeText(view, picked.route));
    const title = site?.name ?? city?.name ?? (picked.sites ? picked.sites.map(item => item.id).join(" ↔ ")
      : picked.route !== undefined ? "Shared route" : picked.down ? "Failed links" : `Found by “${picked.query}”`);
    const close = element("button", { class: "action", type: "button", "data-focus": "close" }, "Close");
    close.addEventListener("click", () => context.change({ picked: undefined }, { replace: true }));
    const parts = city ? view.sites.filter(item => item.city === picked.city).map(item => link(item.name, item.text, { sites: [item.ref] }))
      : picked.route === undefined ? []
        : view.lines.filter(item => item.routes.includes(picked.route)).map(item =>
          link(item.ends.map(i => view.sites[i].name).join(" ↔ "), item.text, { sites: item.ends.map(i => view.sites[i].ref) }));
    const rows = objects?.rows ?? [];
    const more = element("button", { class: "action", type: "button", "data-focus": "objects" }, `${(objects?.total ?? 0) - rows.length} more`);
    more.addEventListener("click", async () => {
      more.disabled = true;
      const key = shown.objects, { snapshot, ref } = state;
      const added = await context.more("case", { snapshot, ref, map: false,
        page: { block: "objects", limit: objectsListed, cursor: objects.next, ...filterOf(picked) } });
      if (!added || key !== shown.objects) return;
      objects = { ...added.objects, rows: [...rows, ...added.objects.rows] };
      drawDetails();
    });
    redraw(details, element("h2", {}, title), close, ...text.map(part => element("p", { class: "screen-note" }, part)),
      parts.length ? element("ul", {}, ...parts) : "",
      objects ? element("p", {}, objects.total ? `${objects.total} ${objects.total === 1 ? "object" : "objects"}` : "Nothing found") : "",
      rows.length ? element("ul", {}, ...rows.map(objectRow)) : "", objects?.next ? more : "");
    if (picking) details.scrollIntoView({ block: "nearest" });
    picking = false;
  }

  function link(name, text, picked) {
    const control = element("button", { class: "case-link", type: "button", "data-focus": `pick:${name}` }, name);
    control.addEventListener("click", () => context.change({ picked }, { replace: true }));
    return element("li", {}, control, text.length ? ` · ${text.join(" · ")}` : "");
  }

  // Of the objects, a demand can be followed on the drawing; the others say what the case did to them.
  function objectRow({ ref, label, text }) {
    if (ref.kind !== "demand") return element("li", { "data-state": text.length ? "reduced" : "up" }, label, text.length ? element("span", {}, ` · ${text.join(" · ")}`) : "");
    const control = element("button", { class: "case-link", type: "button", "data-focus": `follow:${ref.id}` }, label);
    control.addEventListener("click", () => context.change({ demand: ref.id }, { replace: true }));
    return element("li", {}, control, " · show on the drawing");
  }

  // The measured intervals of a run in time: a bar for each, as high as what was lost in it.
  function drawTime() {
    if (!facts.timeline) return time.replaceChildren();
    const { intervals, unit, events, static: still } = facts.timeline;
    const eventList = events?.length ? element("details", {},
      element("summary", { "data-focus": "time-events" }, "Events over time"),
      element("ol", {}, ...events.map(({ instant, text }) =>
        element("li", {}, element("strong", {}, quantityText(instant, "number", true)), " · ", text)))) : "";
    if (!intervals.length) return redraw(time, eventList);
    const end = intervals.at(-1).stop.approx, start = intervals[0].start.approx;
    const most = Math.max(...intervals.map(item => item.lost.approx));
    const chosen = state.ref.interval ?? facts.timeline.interval;
    const row = element("div", { class: "case-intervals", role: "group", "aria-label": "Time" }, ...intervals.map((item, i) => {
      const text = `${item.period}, ${quantityText(item.lost, "number", true)} lost`;
      const bar = element("button", { type: "button", "aria-pressed": String(i === chosen), "aria-label": text, title: text, "data-focus": `interval:${i}` },
        ...(item.lost.approx ? [element("span", {})] : []));
      bar.style.flexGrow = (item.stop.approx - item.start.approx) / (end - start);
      if (item.lost.approx) bar.firstChild.style.blockSize = `${100 * item.lost.approx / most}%`;
      bar.addEventListener("click", () => context.change({ ref: { ...state.ref, interval: i } }, { replace: true }));
      return bar;
    }));
    const now = intervals[chosen];
    redraw(time, element("h2", {}, "Traffic lost over time"), row, element("p", { class: "screen-note case-ends" },
      element("span", {}, quantityText(intervals[0].start)), element("span", {},
        now ? `${now.period}: ${quantityText(now.lost, "number", true)} of ${quantityText(now.offered, "number", true)} lost` : ""),
      element("span", {}, `${quantityText(intervals.at(-1).stop)} ${unit}`)),
      element("p", { class: "screen-note case-static" }, ...(still ? ["Static case ", element("a", { href: context.link("case", { ref: still.ref }) }, still.label), `: ${still.text}`] : [])), eventList);
  }

  return { update, actions: [where] };
}
