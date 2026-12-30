// The open model while a person changes it: its network on a map or as a diagram, its text beside it, and the panel of
// what is selected. All of them change the same text, and the drawing follows it as soon as NetLab has read it. What
// NetLab says about a text goes to the page only while that text is still there, whatever address is open.
//
// The parts of the page get `desk`: { app, source, map, forms, view, cities, onMap } to read, and
//   edit(change)         makes a change of the text at once
//   change(change, then) makes it after NetLab has accepted the new text, or returns why not; selects `then`
//   choose(key, make)    makes a choice after NetLab has answered about the present text
//   write(text)          puts another model in place of this one
//   whole()              shows all of the network with the next change, as after a search has moved the map
//   select(object), find(object), go(at), reveal(line)   change what the page shows, through its address
import { svgElement } from "../../dom.js";
import { button, element, keepFocus, select } from "../../frame/controls.js";
import { enterCard, leaveCard, nameCard } from "../../frame/focus.js";
import { createSeen } from "../../frame/seen.js";
import { byCheck } from "../../frame/send.js";
import { tip } from "../../frame/tips.js";
import { text as frameText } from "../../frame/text.js";
import { Draft } from "../../editing/draft.js";
import { opened } from "../../editing/levels.js";
import { linksOver } from "../../editing/routes.js";
import { emptyAnswer, modelView, pathOfPlace } from "../../editing/view.js";
import { loadCities } from "../../map/cities.js";
import { createMap } from "../../map/map.js";
import { drawnOf, objectOf, placeOf } from "../../map/objects.js";
import { readWireKey, wireKey } from "../../map/network.js";
import { readDrawingPath, samePath, writeDrawingPath } from "../../map/path.js";
import { rowLike, settle } from "../../editing/vary.js";
import { equal } from "../../editing/yaml.js";
import { bindMetric, chosenMetrics, dropUnusedBindings, metricChoices, setMetrics, suggestMetrics } from "../../editing/metrics.js";
import { kindOf, loadFields } from "../../editing/schema.js";
import { stepOf } from "../../editing/steps.js";
import { sameDifference } from "../../quantity.js";
import { createBuilding, unbuilt } from "./building.js";
import { createCard } from "./card.js";
import { showChanges, showEditTotals, showWarnings, slipsOf, warningLines } from "./changes.js";
import { createCheck, keyOf, subjectOf, variantsKey } from "./check.js";
import { createCompare } from "./compare.js";
import { createFinder } from "./finder.js";
import { chooseFiles, chosenFiles } from "./inputs.js";
import { createChoices } from "./early.js";
import { asking, keepEntries, keepWaiting, takeBack, takeWaiting } from "./entry.js";
import { createForms } from "./forms.js";
import { pasteList } from "./list.js";
import { createOutline } from "./outline.js";
import { createRecord } from "./record.js";
import { askOptions, chosen, missing, run, standard } from "./run.js";
import { save, saveCopy } from "./save.js";
import { paintSettings, settingsOf } from "./settings.js";
import { createSource } from "./source.js";
import { createWays } from "./ways.js";
import { text } from "./text.js";

const amountText = amount => amount.toLocaleString("en-US", { maximumSignificantDigits: 12 });
const zeroCapacity = { exact: "0/1", approx: 0 };
const capacityValue = amount => amount.approx === null ? amount.exact.replace(/\/1$/, "") : amountText(amount.approx);

function renamedWire(wire, nodes) {
  // A holder is also part of the address of every wire and node inside it.
  const address = value => {
    for (let at = value; at; at = at.slice(0, Math.max(at.lastIndexOf("/"), 0))) {
      if (nodes.has(at)) return nodes.get(at) + value.slice(at.length);
    }
    return value;
  };
  const [link, from, to] = wire, parent = link.lastIndexOf("/");
  return [parent < 0 ? link : address(link.slice(0, parent)) + link.slice(parent), address(from), address(to)];
}

function wireCapacities(wires, renamed) {
  if (renamed?.size) wires = wires.map(({ identity, directions }) => ({
    identity: renamedWire(identity, renamed),
    directions: directions.map(one => ({ ...one, identity: renamedWire(one.identity, renamed) })),
  }));
  return new Map(wires.map(({ identity: [link, a, b], directions }) => [
    wireKey([link, ...[a, b].sort()]), a <= b ? directions : [...directions].reverse(),
  ]));
}

/** Compare the server's rated capacities by wire and sender, even when the drawing order changes. */
function capacityChanges(before, after, compared) {
  const rows = [], sameUnit = before.unit === after.unit;
  const unchanged = (old, next) => old.exact === next.exact && (sameUnit || next.exact === "0/1");
  const directionChange = (from, to, old, next, both = false) => {
    const oldUnit = sameUnit || old.exact === "0/1" ? "" : ` ${before.unit}`;
    const a = capacityValue(old), b = capacityValue(next), equal = a === b && old.exact !== next.exact;
    const direction = text.status.direction(from, to, both);
    const values = `${equal ? old.exact.replace(/\/1$/, "") : a}${oldUnit} → ${equal ? next.exact.replace(/\/1$/, "") : b} ${after.unit}`;
    return { full: `${text.status.capacity(direction)} ${values}`, short: [direction, values] };
  };
  const partial = Boolean(before.omitted || after.omitted);
  let symmetric = !partial, changed = 0;
  for (const key of new Set([...before.capacities.keys(), ...after.capacities.keys()])) {
    const previous = before.capacities.get(key), current = after.capacities.get(key);
    // Outside a bounded drawing, absence cannot distinguish an added wire from a hidden one.
    if (!previous && before.omitted || !current && after.omitted) continue;
    const directions = current ?? previous;
    const [old, oldBack] = previous?.map(one => one.capacity) ?? [zeroCapacity, zeroCapacity];
    const [next, nextBack] = current?.map(one => one.capacity) ?? [zeroCapacity, zeroCapacity];
    const same = old.exact === oldBack.exact && next.exact === nextBack.exact;
    symmetric &&= same;
    const forward = !unchanged(old, next), back = !unchanged(oldBack, nextBack);
    if (!forward && !back) continue;
    changed += 1;
    const [, from, to] = directions[0].identity;
    if (same) {
      const { full, short } = directionChange(from, to, old, next, true);
      rows.push([key, full, short]);
    } else {
      const a = forward && directionChange(from, to, old, next);
      const b = back && directionChange(to, from, oldBack, nextBack);
      if (a && b && sameUnit && sameDifference(old, next, oldBack, nextBack)) {
        rows.push([key, `${a.full}, ${b.full}`, [text.status.direction(from, to, true), `${a.short[1]}, ${b.short[1]}`]]);
      } else {
        if (a) rows.push([key, a.full, a.short]);
        if (b) rows.push([`${key}:reverse`, b.full, b.short]);
      }
    }
  }
  const a = before.totals.capacity, b = after.totals.capacity;
  const total = a != null && b != null && (a !== b || !sameUnit && b !== 0)
    ? [["capacity", text.status.change(text.status.totals.capacity,
      amountText(a) + (!sameUnit && a !== 0 ? ` ${before.unit}` : ""), `${amountText(b)} ${after.unit}`)]] : [];
  if (symmetric && rows.length && total.length) return total;
  if (!partial || !compared?.count && !rows.length && !total.length) return rows;
  const cover = one => text.status.linksShown(one.wires.length, one.totals.links);
  const earlier = cover(before), later = cover(after);
  const coverage = earlier === later ? later : `${earlier} → ${later}`;
  return [["capacity-sample", text.status.capacityChangeCount(compared?.count ?? changed, Boolean(compared), coverage)], ...total, ...rows];
}

/** What is selected, as the address has it: an object of the drawing, or a record of the text. A mark for several objects is known by the first of them. */
export function writeObject(object) {
  if (!object) return null;
  const { kind, address } = object, one = kind === "nodes" || kind === "wires" ? address[0] : address;
  return `${kind}:${Array.isArray(one) ? wireKey(one) : one}`;
}
export function readObject(said) {
  const [, kind, one] = /^(nodes?|wires?|physical|record|after):(.+)$/s.exec(said ?? "") ?? [];
  if (!kind || kind === "after" && !/^recipe\/\d+$/.test(one)) return null;
  const address = kind.startsWith("wire") ? readWireKey(one) : one;
  if (!address) return null;
  return { kind, address: /^(nodes|wires)$/.test(kind) ? [address] : address };
}

/** The two directions of the same arrow for editing history. */
function historyArrow(forward) {
  return svgElement("svg", { viewBox: "0 0 20 20", width: 18, height: 18, fill: "none", stroke: "currentColor",
    "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" },
  svgElement("path", { d: "M7 4 3 8l4 4M3 8h9a4 4 0 0 1 0 8H8", transform: forward ? "translate(20 0) scale(-1 1)" : null }));
}

/** Fills a host with the drawing, the text and the panels of the open draft. */
export function createWork(host, app) {
  const { draft, files } = app, wide = matchMedia("(min-width: 840px)");  // From this width the outline has room beside the drawing.
  const listHost = element("nav", { class: "outline", "aria-label": text.outline.title }), textHost = element("section", { class: "text", "aria-label": text.bar.source, hidden: "" });
  const tools = element("div", { class: "left-tools" }), bar = element("div", { class: "bar" }), views = element("div", { class: "views" }), issues = element("div", { class: "issues", role: "alert", hidden: "" });
  const cut = element("div", { class: "map-step", "data-map-overlay": "", hidden: "" }), stepName = element("span");
  const drawing = element("div", { class: "drawing-host" }), sheet = element("div", { class: "settings", hidden: "" }), side = element("aside", { class: "side model-card", hidden: "" });
  const previous = tip(element("span", { class: "previous-drawing", hidden: "" }, text.status.previous), text.status.previousTip);
  const checkClock = element("span", { role: "timer" });
  const middle = element("section", { class: "middle" }, issues, drawing, sheet);
  const slipCard = element("div", { class: "slips", role: "status", hidden: "" });
  const leftColumn = element("div", { class: "left-column" }, tools, listHost, textHost, slipCard);
  const page = element("div", { class: "work" }, leftColumn, bar, middle, side);
  host.append(page);

  let shownFile = "", opening = null, valid = true, refusals = [], ready = false, row = 0, wanted = null, whole = false, second, focus = null, typing = null, late = false, drawnFor = null, held = null, back = false, changing = 0, moved = null, outdated = null, saving = null, given = 0, options = standard;  // `wanted` is the object of the card under its new name, once it is drawn.
  let modelPlace = null, modelVisit = null, modelState = {}, queuedRun = null;
  function cancelQueuedRun() {
    if (!queuedRun) return;
    queuedRun = null;
    app.refresh();
  }
  const onModel = () => modelPlace === app.place && !modelPlace?.aborted;
  let slips = [], closedSlips = new Set();  // What the card of likely slips says, and what a person has closed there.
  const state = () => onModel() ? app.state : modelState, json = () => (draft.file ?? "").endsWith(".json");
  const recording = () => Boolean(draft.file && files.project.record_model === draft.file);
  const readOnly = () => json() || recording();
  let wholeBlocked = "";  // Why the drawing cannot show the whole network. A press says it, because a touch opens no tooltip of a button.
  const showWhole = button("×", () => wholeBlocked ? app.say(wholeBlocked) : app.move({ select: null }, { replace: true }), { "aria-label": text.status.whole });
  cut.append(stepName, showWhole);

  let checkedMetrics = null, clearDeletion = null;
  const source = createSource(textHost, (said, kind) => {
    if (!ready) return;
    queuedRun = null;
    clearDeletion?.();
    clearDeletion = null;
    // The page can follow its own graphical change to the record.
    if (["typing", "undo", "redo"].includes(kind)) sayLost(giveBack());
    draft.edit(said);
    forms.close();
    check.start(150);
    if (onModel()) {
      if (desk.shown === "metrics" || desk.shown?.startsWith("list/")) { paint(); return; }
      if (left() === "outline") outline.paint();
    }
    app.refresh();
  },
  // One press takes back one step: what is unfinished in the panel, or the last choice that waits.
  () => giveBack().length > 0 || choices.undo());

  async function checkEdit(read) {
    changing += 1;
    app.refresh();
    try { return await read(); } finally { changing -= 1; app.refresh(); }
  }

  function commit(next, apart) {
    if (apart) outdated = desk.view;
    source.commit(next);
  }
  /** Offers to undo the deletion while it is still the latest edit. */
  function sayDeletion(name, from, affected = []) {
    const selected = state().select, mine = draft.opening, here = app.place;
    const message = element("span", {}, text.record.deleted(name));
    if (affected.length) {
      message.append(" · ", text.record.alsoChanged);
      const most = 3;
      const label = ({ name, rule }) => name ?? text.record.rule(rule);
      affected.slice(0, most).forEach((record, i) => {
        const { path, line } = record;
        if (i) message.append(", ");
        const place = () => {
          const now = source.draft, pair = now.exact(path) ?? (path[0] === "study" ? now.exact(["study"]) : null);
          const at = (pair?.key ?? pair?.value)?.range?.[0];
          return at === undefined ? line : now.lineOf(at);
        };
        const link = element("a", { href: app.href("model", { ...state(), left: "yaml", line: place() }) },
          label(record));
        link.addEventListener("click", event => {
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          desk.reveal(place());
        });
        message.append(link);
      });
      const rest = affected.slice(most);
      if (rest.length) message.append(" ", tip(element("span", {}, text.more(rest.length)), rest.map(label).join(", ")));
    }
    const hide = app.say(message, button(text.actions.undo, () => {
      if (!onModel() || mine !== draft.opening) { dismiss(); return; }
      const before = source.text;
      source.undo();
      if (source.text !== before && state().select === selected && from !== selected) app.move({ select: from }, { replace: true });
    }, { "aria-label": text.record.undoDeletion }));
    function dismiss() {
      here?.removeEventListener("abort", dismiss);
      if (clearDeletion === dismiss) clearDeletion = null;
      hide();
    }
    clearDeletion = dismiss;
    here?.addEventListener("abort", dismiss, { once: true });
  }
  /** A change to the recipe can move the last step shared by the compared variants. */
  function settleRecipe(before, next) {
    if (next.pair(["study"]) && !equal(before.value(["recipe"]), next.value(["recipe"]))) settle(next);
  }
  /**
   * Takes back everything in the panel that is not in the text, as Restore does for one field. Undo does this first, so that
   * nothing unfinished gets to another record with an earlier text. A choice that waits for NetLab stays, unless `early`
   * takes it back too. Returns the names of the fields.
   */
  function giveBack({ early = false } = {}) {
    const lost = takeBack(side, early);
    if (!lost.length) return lost;
    given += 1;
    typing = null;
    forms.close(false);
    return lost;
  }
  const sayLost = (lost, ...actions) => { if (lost.length) return app.say(text.lost(text.list(lost)), ...actions); };
  /** A chosen step shows the network right after it: the number of steps that are made then, or null for all. */
  function upto() {
    const at = /^(?:record|after):recipe\/(\d+)$/.exec(state().select ?? "")?.[1];
    const recipe = at === undefined ? null : source.draft.value(["recipe"]);
    return Array.isArray(recipe) && Number(at) < recipe.length ? Number(at) + 1 : null;
  }
  const fabricStep = upto => upto != null && stepOf(source.draft.value(["recipe", upto - 1])).name === "equipment";
  const nameOfRow = ({ coordinates, name }) => Object.values(coordinates).join(", ") || name;
  const fabricRows = new Map();
  // The AS that a person puts nodes in by picking them on the map, or null, and what they picked and the text does not have yet.
  let assigning = null, toAssign = [], setting = false;
  let fabricKey = null;
  const rootOf = ({ location, launch_file: launch }) => launch ? location.slice(0, -launch.name.length) : `${location.replace(/\/$/, "")}/`;
  /** Tells whether an issue of NetLab is about the part of the text at a path. */
  const about = (path, { places }) => places?.some(({ key_path: keys }) => keys?.length && path.every((step, i) => String(keys[i]?.position ?? keys[i]?.value ?? keys[i]) === String(step)));
  const desk = {
    app, source, side, page, schema: null, partial: false, cities: null, view: modelView(emptyAnswer(), new Draft("")),
    /** The name of a file as the project lists it. */
    fileName: path => { const root = rootOf(files.project); return path.startsWith(root) ? path.slice(root.length) : path.split("/").at(-1); },
    /** The files that a step can read. */
    files: () => files.beside(draft.file).filter(one => one.id !== draft.id && ["model", "input"].includes(one.kind)),
    get editable() { return !readOnly(); },
    /** Installed optics of the variant on the page, by its name, and of the others that NetLab has checked. */
    fabricChoices() {
      const { row } = this.view, rows = this.view.rows.length ? this.view.rows : shownRows(), variant = rows.length > 1 ? nameOfRow(rows[row]) : null, pairs = new Map(), components = Object.create(null);
      const fabric = this.checked ? fabricRows.get(row) : null;
      const designs = this.checked ? [...fabricRows].sort(([a], [b]) => a - b).flatMap(([at, optics]) => at !== row ? [optics] : []) : [];
      if (fabric) designs.push(fabric);
      for (const design of designs) {
        for (const [pair, names] of Object.entries(design.pairs)) {
          if (!pairs.has(pair)) pairs.set(pair, new Set());
          for (const name of names) pairs.get(pair).add(name);
        }
        Object.assign(components, design.components);
      }
      return { pairs: Object.fromEntries([...pairs].map(([pair, names]) => [pair, [...names].sort()])), components,
        checked: designs.length, total: rows.length || 1, variant, current: fabric?.pairs ?? null };
    },
    get checked() { return drawingKey === keyOf(question()); },
    get drawingStatus() { return valid ? text.status.drawingPending : text.status.drawingUnavailable; },
    get metricOptions() { return checkedMetrics?.key === keyOf(question()) ? checkedMetrics.value : null; },
    /** The address of the record that the panel shows. */
    get shown() { const object = readObject(state().select); return object?.kind === "record" ? object.address : null; },
    problems(path) { const at = source.draft.home(path) ?? path; return refusals.filter(one => about(at, one)); },
    get onMap() { return map.level.mappable && !["diagram", "settings"].includes(state().view); },
    /** Changes the text. `apart` marks the old card stale. `after` runs once the edit is in the draft. */
    edit(change, { apart = false, after, deleted = null } = {}) {
      const from = state().select;
      const current = source.draft, next = new Draft(current.origin), result = change(next);
      if (!next.changes || result?.problem) return result;
      settleRecipe(current, next);
      commit(next, apart);
      after?.();
      if (deleted !== null) sayDeletion(deleted, from, result?.affected);
      return result;
    },
    chooseMetric(metric, enabled, repair = false) {
      const current = source.draft, old = chosenMetrics(current), available = this.metricOptions;
      if (!available) return { problem: text.wait };
      if (!repair && old.includes(metric) === enabled) return {};
      const key = checkedMetrics.key;
      const apply = binding => {
        if (!onModel() || key !== keyOf(question())) return text.moved;
        const next = new Draft(current.origin), chosen = repair ? old : enabled ? [...old, metric] : old.filter(one => one !== metric);
        if (binding) bindMetric(next, available[metric], binding);
        if (!repair) {
          dropUnusedBindings(next, available, old, chosen);
          setMetrics(next, chosen);
        }
        commit(next, false);
        return null;
      };
      if (!enabled) return { problem: apply(null) };
      const { fit, alternatives } = metricChoices(current, available, metric);
      const binding = !repair && (this.suggestedMetrics()?.bindings.get(metric) ?? fit[0]);
      if (binding) return { problem: apply(binding) };
      return alternatives.length ? { alternatives, apply } : { problem: text.metricChoice.unavailable };
    },
    suggestedMetrics() {
      const available = this.metricOptions;
      if (!available) return null;
      const next = new Draft(source.text), key = checkedMetrics.key;
      const bindings = suggestMetrics(next, available);
      if (!bindings.size) return null;
      return { bindings, apply() {
        if (!onModel() || key !== keyOf(question())) return;
        commit(next, false);
      } };
    },
    changeBinding(path, value) {
      const available = this.metricOptions;
      if (!available) return text.wait;
      const next = new Draft(source.text);
      if (value === undefined) next.remove(path); else next.put(path, value);
      if (!next.changes) return null;
      const metric = chosenMetrics(next).find(one => {
        const item = available[one];
        return item && [item.question, item.failure].includes(path[1]);
      });
      if (metric) {
        const item = available[metric];
        if (path[1] === item.question) next.remove(["study", item.failure]);
        const { fit } = metricChoices(next, available, metric);
        const binding = path[1] === item.failure && value === undefined ? fit.find(([, part]) => part == null) : fit[0];
        if (!binding) return text.metricChoice.unavailable;
        bindMetric(next, item, binding);
      }
      commit(next, false);
      return null;
    },
    /**
     * Makes a choice of a person once NetLab has answered about the text on the page, and at once when it has. `key` names
     * the field. The choice does not need its panel, and what NetLab has against it is said without the panel too.
     */
    choose(key, make) {
      const from = state().select, said = choices.choose(key, make);
      said?.then?.(result => { if (typeof result === "string" && state().select !== from) app.say(result); }, () => {});
      return said;
    },
    /** Lets a control that is drawn again show the choice for its field that waits, and wait with it. */
    waitWith(key, control) {
      const said = choices.early(key);
      if (said) keepWaiting(control, said);
    },
    /** Takes back a choice for a field that still waits. */
    unchoose: key => choices.leave(key),
    say: message => app.say(message),
    cardContext() {
      const where = { ...modelState }, from = draft.opening, was = source.text;
      return async restore => {
        if (draft.opening !== from || source.text !== was) return false;
        await app.open("model", where);
        return onModel() && draft.opening === from && source.text === was && restore();
      };
    },
    lostCard(title, restore) {
      const hide = sayLost([title], button(text.restore, async () => {
        if (await restore()) hide();
        else app.say(text.moved);
      }));
    },
    focusAfterCard() {
      const heading = !side.hidden && side.querySelector("h3, legend");
      if (heading) {
        heading.tabIndex = -1;
        heading.focus({ preventScroll: true });
      } else focusOrigin(readObject(state().select));
    },
    /** Whether a card that was drawn from `view` is about records that have other addresses now. It is drawn again after the check. */
    outdated: view => outdated === view,
    write(content) { whole = true; app.move({ at: null, select: null, view: null, row: null }, { replace: true }); source.write(content); },
    whole() { whole = true; },
    fitAfterCableDeletion(cables) {
      const selected = readObject(state().select);
      if (!wide.matches && selected?.kind === "physical" && cables.includes(selected.address)) whole = true;
    },
    /** Makes a change when NetLab accepts it, else says why not. `renamed` is the path in the drawing that the object of the card has then. */
    async change(change, { renamed = null, apart = false, deleted = null, current: stillOpen = () => true } = {}) {
      // The change is made for the network on the page, which may be that of an earlier text.
      if (check.waiting) return text.wait;
      const current = source.draft, before = current.origin, mine = draft.opening, from = state().select, turn = given, next = new Draft(before);
      const result = change(next);
      let problem = result?.problem;
      if (!problem) {
        settleRecipe(current, next);
        const checking = app.place;
        problem = await checkEdit(() => check.refusal(next.file));
        if (checking?.aborted) return false;
      }
      if (given !== turn || !stillOpen()) return false;  // The person has taken it back or left the card.
      if (problem) return problem;
      if (source.text !== before || draft.opening !== mine) return text.moved;
      forms.close(null);
      wanted = renamed && { from, path: renamed, nodes: result?.nodes, before, after: next.file };
      commit(next, apart || renamed !== null);
      if (deleted !== null && next.changes) sayDeletion(deleted, from, result?.affected);
      return null;
    },
    select(object) { const moved = app.move({ select: writeObject(object) }, { replace: true }); if (object) enterCard(side, moved); },
    /** Shows the step that took the deleted one's place, or the last step if there is no successor. */
    afterDeletion(at) {
      const recipe = source.draft.value(["recipe"]), count = Array.isArray(recipe) ? recipe.length : 0;
      app.move({ select: count ? `after:recipe/${Math.min(at, count - 1)}` : null }, { replace: true });
    },
    /**
     * Goes on with the open panel, whose object has another name or place in the file. What a person has typed there
     * stays, but for the fields inside `gone`.
     */
    follow(object, gone = null) {
      moved = { gone };
      goOn(object);
      if (writeObject(object) === state().select) paint();
    },
    /** Opens the panel of a record, with the focus in one of its fields. */
    open(address, field = null) {
      forms.depart();
      focus = field && [...address.split("/"), field];
      back = left() === "outline" || back;
      enterCard(side, app.move({ select: `record:${address}`, ...wide.matches ? {} : { left: null } }, { replace: true }));
    },
    /** What NetLab refuses in a variant that is not on the screen, or null. */
    refusedIn: (axis, option) => [...built].find(([at, issue]) => issue && desk.view.rows[at]?.coordinates[axis] === option)?.[1].message ?? null,
    /** Draws a variant of a comparison, with the other comparisons as they are. */
    showVariant(axis, option) {
      const { rows } = desk.view, wanted = { ...rows[desk.view.row]?.coordinates, [axis]: option }, at = rows.findIndex(({ coordinates }) => Object.entries(wanted).every(([name, value]) => coordinates[name] === value));
      if (at >= 0) app.move({ row: at ? String(at) : null }, { replace: true });
    },
    close() { app.move({ select: null, ...closed() }, { replace: true }); },
    /** Draws the panel with a field that a person has just chosen by typing its name. */
    repaint() { typing = null; paint(); },
    /** Lets a person put nodes in an AS by picking them on the map, until they are done. */
    assign(asn) {
      assign(asn);
      map.node.querySelector(".legend .done")?.focus();
    },
    go(at) { app.move({ at: writeDrawingPath(at), select: null }); },
    /** Shows an object at the level where it stands by itself. */
    find(object) {
      const at = opened(map.index, placeOf(map.index, object));
      enterCard(side, app.move({ at: writeDrawingPath(at), select: writeObject(object) }));
      const spot = drawnOf(map.level, object)?.spot;
      if (spot && !at.length) map.look(spot);
    },
    reveal(line, column) { app.move({ left: "yaml" }, { replace: true }); source.reveal(line, column); },
  };
  const map = desk.map = createMap(drawing, {
    view: emptyAnswer(),
    overlay: cut,
    // The panel could cover the mark before the second click that opens it.
    onSelect: (object, drawn) => {
      forms.depart();
      clearTimeout(second);
      if (drawn?.inner && side.hidden) second = setTimeout(() => desk.select(object), 300); else desk.select(object);
    },
    onOpen: at => {
      clearTimeout(second);
      forms.depart();
      if (writeDrawingPath(at) !== (state().at ?? null)) desk.go(at);
    },
    onLayer: ({ color, hidden, stacked }) => app.move({ color: color === null ? "none" : color, hide: hidden.join() || null, stacked: stacked ? "1" : null }, { replace: true }),
    edit: {
      onLink: (a, b) => forms.newLink(a, b),
      onLook: () => desk.forms?.look(),
      onDraw: () => desk.forms?.position(),
      onEmpty: ({ spot }) => { if (assigning !== null) return; if (forms.open) forms.leave(); else if (spot && !map.level.at.length && valid && !readOnly()) forms.newPlace(spot); },
      assigning: () => assigning,
      onPart: () => { if (assigning !== null) assign(null); },
      onAssign: item => { if (valid && !readOnly()) { toAssign.push({ asn: assigning, item }); assignNext(); } },
      legendAction: (layer, part) => layer === "as" && valid && !readOnly() && map.level.items.some(one => one.nodes.length) ? [
        assigning !== null ? tip(button(text.as.done, () => finishAssigning(), { class: "done" }), text.as.hint(assigning))
          : typeof part === "number" ? tip(button(text.as.assign, () => { desk.assign(part); }, { class: "assign" }), text.as.hint(part)) : "",
        button(`+ ${text.as.add}`, () => forms.newSystem(), { class: "new-as" }),
      ] : null,
    },
  });
  /** Puts the nodes that a person picks on the map in an AS from now on, or ends that for null. */
  function assign(asn) {
    assigning = asn;
    if (asn !== null && state().select) desk.select(null); else paintBar();
    map.part(asn ?? undefined);
  }
  function finishAssigning() {
    const from = assigning, focused = map.node.querySelector(".legend").contains(document.activeElement);
    assign(null);
    if (focused) [...map.node.querySelectorAll(".legend button")].find(one => one.getAttribute("aria-label") === text.as.name(from))?.focus();
  }
  /** Changes the text for the next mark that a person has picked, so that each has its own Undo. It waits while NetLab checks the one before. */
  async function assignNext() {
    if (setting || check.waiting || !toAssign.length) return;
    const { asn, item } = toAssign.shift(), ids = new Set(item.nodes.map(one => one.id));
    if (desk.view.nodes.some(one => ids.has(one.id) && one.asn !== asn)) {
      setting = true;
      const said = await forms.setSystem(item, asn).finally(() => { setting = false; });
      if (typeof said === "string") { toAssign = []; if (onModel()) forms.refused(said); }
    }
    assignNext();
  }
  desk.compare = createCompare(desk);
  const forms = desk.forms = createForms(desk), card = createCard(desk), finder = createFinder(desk), record = createRecord(desk), outline = createOutline(listHost, desk);
  const paste = button(text.paste.title, () => pasteList(desk));
  bar.append(views, finder.node, paste, previous);
  loadFields().then(found => { desk.schema = found; desk.repaint(); }, error => app.say(error.message));
  loadCities().then(found => { desk.cities = found; }, () => {});  // Without the cities a place still has a name and a point.

  let built = new Map(), notesByRow = new Map();  // What NetLab said about the runs that are not on the screen: null for a good one.
  let reportMismatch = null;
  let drawingKey = null;
  let reading = null, changes = [], roster = null, clock = null;
  let selection;  // What the address selected when the drawing last showed it.
  const question = () => {
    const text = source.text;
    const names = wanted && wanted.before === reading?.text && wanted.after === text ? wanted.nodes : null;
    const capacityComparison = reading?.snapshot
      ? { before: reading.snapshot, ...names?.size ? { renamed: Object.fromEntries(names) } : {} }
      : {};
    return { text, id: draft.id, revision: draft.revision, row, upto: upto(), files: files.beside(draft.file), chosen: chosenFiles(state()), opening: draft.opening, capacityComparison };
  };
  // The first save names the same draft. The proof still has to match its current ID.
  const queuedKey = () => keyOf({ ...question(), id: undefined });
  const shownRows = () => roster?.key === variantsKey(question()) ? roster.rows : [];
  const ways = createWays(app.request, () => ({ ...question(), row: desk.view.row }));
  /** The routes over cables between two places. `known` gives those that need no waiting. */
  desk.ways = { known: (a, b) => desk.view.cables.length ? ways.known(a, b) : [], find: async (a, b) => desk.view.cables.length && a !== b ? ways.find(a, b) : [], length: ways.length };
  /** Whether a field of the panel has a value that is not in the text. */
  const typed = () => Boolean(typing?.isConnected), halfway = () => changing > 0 || choices.waiting || side.querySelector(":invalid") !== null, unfinished = () => halfway() || typed();
  const place = () => app.place, seen = createSeen({ holds: () => subjectOf(question()), unfinished: () => kept.acting || unfinished(), changed: () => app.refresh(), place });
  // A save needs only the whole text and its file, so that a person can always keep their work.
  const written = () => ({ text: draft.text, id: draft.id, opening: draft.opening }), kept = createSeen({ holds: written, unfinished: () => seen.acting || halfway(), changed: () => app.refresh(), place, itself: () => ({ text: draft.text, read: null }) });
  const building = createBuilding(app.request, question, { changed: () => paint(), done: () => check.again() });
  const choices = createChoices({ answered: () => onModel() && check.answered, text: () => source.text, opening: () => draft.opening,
    ask: () => { if (onModel()) check.start(); }, stop: () => { given += 1; }, changed: () => app.refresh() });
  const check = createCheck(app.request, question, {
    saving: () => saving,
    hasVariants: () => Boolean(source.draft.pair(["study"]) || source.draft.pair(["recipe"])),
    onVariants(rows, key) {
      roster = { key, rows };
      if (onModel()) { if (fabricStep(upto())) paint(); else paintBar(); app.refresh(); }
    },
    onStale() {
      drawingKey = null; checkedMetrics = null; fabricRows.clear(); roster = null; queuedRun = null; ways.forget(); forms.close(); seen.drop();
      if (onModel()) paint();
    },
    onWait() {
      if (onModel() && !check.waiting) takeWaiting(side);
      choices.take();
      finishQueuedRun();
      assignNext();
      app.refresh();
    },
    onMissingRow() {
      held = null;
      if (onModel()) app.move({ row: null }, { replace: true });
      else { row = 0; check.start(); }
    },
    allRows: asked => fabricStep(asked.upto),
    onRow(at, issue, answer) {
      const found = answer?.report_mismatch;
      const changed = found && (found.row !== reportMismatch?.row || found.issue.message !== reportMismatch.issue.message);
      const current = changed && (found.row === row || reportMismatch?.row === row);
      if (changed) reportMismatch = found;
      if (issue?.rule === "study-report-selection") issue = null;
      built.set(at, issue);
      if (at === row && desk.partial && !issue && !answer) {
        drawingKey = null;
        queuedRun = null;
        seen.drop();
        check.again();
        return;
      }
      notesByRow.set(at, answer?.warnings ?? []);
      if (answer?.fabric_optics) fabricRows.set(at, answer.fabric_optics);
      else fabricRows.delete(at);
      const full = at === row && desk.partial;
      if (full) {
        checkedMetrics = answer?.metric_choices ? { key: keyOf(question()), value: answer.metric_choices } : null;
        refusals = answer?.report_issues ?? (issue ? [issue] : []);
      }
      if (current && !full) {
        refusals = refusals.filter(issue => issue.rule !== "study-report-selection");
        if (reportMismatch.row === row) refusals.push(reportMismatch.issue);
      }
      if (at === row || changed) finishQueuedRun();
      if (onModel() && (full || fabricStep(upto()) || current || issue && !desk.partial)) paint();
      else {
        if (onModel() && at === row) paintStepExit();
        app.refresh();
      }
    },
    onAnswer({ answer, issues: said, read }, asked) {
      valid = !said;
      reportMismatch = answer?.report_mismatch ?? null;
      drawingKey = answer ? keyOf(asked) : null;
      built = new Map();
      notesByRow = new Map();
      refusals = said ?? answer?.report_issues ?? [];
      checkedMetrics = answer?.metric_choices ? { key: drawingKey, value: answer.metric_choices } : null;
      const key = JSON.stringify([keyOf({ ...asked, row: 0, upto: null }), read]);
      if (key !== fabricKey) fabricRows.clear();
      fabricKey = key;
      if (!answer || refusals.length) queuedRun = null;
      if (unbuilt(refusals)) building.look();
      if (answer) {
        const first = whole || !desk.view.nodes.length && !desk.view.places.length;
        whole = false;
        const next = held && held.row === row ? rowLike(answer.rows ?? [], held.coordinates, row) : answer.row ?? 0;
        roster = { key: variantsKey(asked), rows: answer.rows ?? [] };
        desk.view = modelView(answer, source.draft);
        // The step of the equipment installs the optics, so the drawing after it has them before the rest is built.
        if (asked.upto == null || fabricStep(asked.upto)) fabricRows.set(desk.view.row, desk.view.fabric);
        held = answer.rows ? { row: next, coordinates: answer.rows[next].coordinates } : null;
        const scope = JSON.stringify([asked.opening, asked.upto, held?.coordinates ?? null, asked.chosen]);
        const unit = desk.view.units.rate, { totals } = answer;
        const current = { scope, text: asked.text, totals, unit, wires: answer.wires, capacities: wireCapacities(answer.wires), omitted: answer.omitted.wires, snapshot: answer.capacity_snapshot };
        if (reading?.scope === scope) {
          const names = wanted && wanted.before === reading.text && wanted.after === asked.text ? wanted.nodes : null;
          const previous = names?.size ? { ...reading, capacities: wireCapacities(reading.wires, names) } : reading;
          const compared = answer.capacity_changes?.before === reading.snapshot ? answer.capacity_changes : null;
          const capacity = capacityChanges(previous, current, compared);
          if (reading.text !== asked.text) {
            changes = Object.entries(totals).flatMap(([name, value]) => {
              if (name === "capacity") return capacity;
              const rate = name === "traffic", before = reading.totals[name];
              if (value == null || before == null || value === before && (!rate || unit === reading.unit || value === 0)) return [];
              const old = amountText(before) + (rate && unit !== reading.unit && before !== 0 ? ` ${reading.unit}` : "");
              const next = amountText(value) + (rate ? ` ${unit}` : "");
              return [[name, text.status.change(text.status.totals[name], old, next)]];
            });
          } else if (capacity.length || reading.unit !== unit || Object.entries(totals).some(([name, value]) => value !== reading.totals[name])) changes = [];
        } else changes = [];
        reading = current;
        // The page draws the variant that a person chose, also when it has another number now.
        if (next !== row) {
          queuedRun = null;
          queueMicrotask(() => { if (onModel()) app.move({ row: next ? String(next) : null }, { replace: true }); });
        }
        desk.partial = asked.upto != null;
        map.replace(answer, { whole: first, read: desk.view });
        const item = wanted && wanted.from === state().select && map.level.items.find(one => samePath(one.path, wanted.path));
        wanted = null;
        if (item && onModel()) goOn(objectOf(item));
      }
      if (!valid) assigning = null;
      map.lock(!valid || readOnly());
      if (onModel()) paint();
      // The network after a chosen step has no questions yet.
      const questions = desk.partial ? Object.entries(source.draft.section("questions")).map(([name, one]) => ({ name, type: one?.type })) : desk.view.questions;
      const { partial } = desk, accepted = valid && !refusals.length, others = built;
      seen.take(subjectOf(asked), {
        text: asked.text, read, valid: accepted, questions, study: desk.view.study, census: answer?.census,
        /** After a chosen step NetLab has accepted the text only up to there, until the whole recipe is checked too. */
        get proof() { return accepted && !reportMismatch && (!partial || others.get(row) === null) ? byCheck(asked.text) : null; },
      });
    },
  });

  // Another program may have changed a file that the model is read with.
  window.addEventListener("focus", () => { if (host.isConnected && !readOnly()) check.look(); });

  /** What stands beside the drawing: "outline", "yaml" or "none". */
  const left = () => state().left ?? (wide.matches ? "outline" : "none");

  /** What closing the panel shows. On a narrow page this leads back to the outline that it was opened from. */
  const closed = () => back && !wide.matches ? { left: "outline" } : {};

  // A person who types in the panel keeps the field until the value is taken or left.
  side.addEventListener("input", event => { queuedRun = null; typing = event.target; app.refresh(); });
  const taken = () => { if (typing) { typing = null; app.refresh(); } };
  side.addEventListener("change", taken, true);
  side.addEventListener("focusout", () => { taken(); if (late) queueMicrotask(paint); });
  side.addEventListener("entry", () => { if (late && !asking(side)) queueMicrotask(paint); app.refresh(); });

  /** What a person can open in the panel: [its name there, its node]. */
  const groups = () => [...side.querySelectorAll("details")].map(node => [node.closest("[data-field]")?.dataset.field ?? node.querySelector("summary").textContent, node]);

  /** The ways to begin, while there is no model yet. */
  const starting = () => [element("h3", {}, text.start.title), element("div", { class: "start" },
    tip(button(text.start.draw, () => finder.focus()), text.start.drawTip),
    button(text.paste.title, () => pasteList(desk)),
    tip(button(text.start.steps, event => outline.addStep(event.currentTarget)), text.outline.tips.recipe),
    button(text.start.help, () => app.help("model")))];

  /** Gives the open panel another address. The panel stays the same, so that nothing in it is lost. */
  function goOn(object) {
    drawnFor = writeObject(object);
    if (drawnFor !== state().select) desk.select(object);
  }

  function paintSide(key, holds, make) {
    const same = key === drawnFor;
    late = same && (typed() || asking(side) || holds);
    if (late) return;
    const top = side.scrollTop, was = same ? groups() : [], change = moved ?? {};
    const heading = side.contains(document.activeElement) && document.activeElement.matches("h3, legend");
    drawnFor = key;
    typing = moved = null;
    const draw = () => {
      side.replaceChildren(...make());
      groups().forEach(([name, node], i) => {
        const [, old] = (change.gone === null ? was[i] : was.find(one => one[0] === name)) ?? [];
        if (old) node.open = old.open;
      });
    };
    let lost = [];
    keepFocus(side, () => { if (same) lost = keepEntries(side, draw, { ...change, moved: "gone" in change }); else draw(); });
    nameCard(side);
    if (heading && document.activeElement === document.body) desk.focusAfterCard();
    sayLost(lost);
    if (!check.waiting) takeWaiting(side);
    side.scrollTop = top;
    if (focus) { record.focusField(focus); focus = null; }
  }

  function paintBar() {
    const now = state(), settings = now.view === "settings", rows = shownRows(), inside = Boolean(now.at);
    const canMap = map.level.mappable || !inside && !map.level.items.length, diagram = now.view === "diagram" || !canMap;
    const choices = [["map", text.bar.map], ["diagram", text.bar.diagram], ["settings", text.bar.settings]].map(([id, label]) => tip(button(label, () => app.move({ view: id === "map" ? null : id }), {
      "aria-pressed": String(id === (settings ? "settings" : diagram ? "diagram" : "map")),
      disabled: id === "map" && !canMap ? "" : null,
    }), id === "map" && canMap && !readOnly() ? text.start.drawTip : ""));
    const variant = select(rows.map((one, i) => [String(i), Object.values(one.coordinates).join(", ") || one.name]), String(row));
    variant.setAttribute("aria-label", text.bar.variant);
    variant.addEventListener("change", () => {
      const next = Number(variant.value);
      held = { row: next, coordinates: rows[next].coordinates };
      app.move({ row: next ? String(next) : null });
    });
    finder.adds(inside || diagram);
    finder.node.inert = !valid || readOnly();
    paste.hidden = inside || settings || readOnly();
    finder.node.hidden = settings;
    // The field stays where it is, because a person may be typing into it when an answer comes.
    keepFocus(tools, () => tools.replaceChildren(element("div", { class: "segmented", role: "group" },
      ...[["outline", text.outline.title], ["yaml", text.bar.source]].map(([id, label]) => button(label, () => {
        app.move({ left: wide.matches && left() === id ? "none" : id }, { replace: true });
      }, { "aria-pressed": String(left() === id) })))));
    keepFocus(views, () => views.replaceChildren(element("div", { class: "segmented", role: "group" }, ...choices), rows.length > 1 ? variant : ""));
  }

  const problem = ({ message, places = [] }) => {
    const { new_model_prefix: folder, inventory } = files.project, root = rootOf(files.project);
    const own = draft.file ? root + draft.file : `${folder ?? root}model.yaml`;
    const known = places.filter(place => place.source && (place.line > 0 || place.source !== own));
    const distinct = new Map(known.map(place => [JSON.stringify([place.source, place.line, place.column]), place]));
    const positions = [...distinct.values()].map(({ source: path, line, column }) => {
      const position = line > 0 ? text.status.line(line) : "";
      const coordinates = { "data-column": column };
      if (path === own) return button(position, () => app.move({ left: "yaml", line, column }, { replace: true }), coordinates);
      const relative = path.startsWith(root) ? path.slice(root.length) : null, name = desk.fileName(path);
      const label = [name, position].filter(Boolean).join(" · ");
      const target = inventory.find(file => file.name === relative && ["model", "recipe"].includes(file.kind));
      return target && position
        ? button(label, () => app.open("model", { file: target.name, left: "yaml", line, column }), coordinates)
        : element("span", { title: path }, label);
    });
    return element("p", {}, element("span", {}, message), positions.length ? element("span", { class: "issue-places" }, ...positions) : "");
  };
  /** What stands above the drawing while the model has no map from Census data. */
  function census() {
    const { running } = building, words = text.census;
    if (running) return [element("p", {}, element("span", {}, running.model === draft.id ? words.running(running) : words.other), button(words.stop, building.stop))];
    return [...building.issues(draft.id).slice(0, 6).map(problem), element("p", {}, element("span", {}, refusals[0].message), button(words.build, building.start, { class: "primary" }))];
  }

  let before = null;  // What the panel showed until now.
  /** Gives the focus back to what a closed panel was opened from. */
  function focusOrigin(object) {
    const drawn = object && object.kind !== "record" ? drawnOf(map.level, object) : null;
    const from = drawn ? [...drawing.querySelectorAll("[data-key]")].find(node => node.dataset.key === drawn.key) : [...listHost.querySelectorAll("[data-address]")].find(node => node.dataset.address === object?.address);
    (from ?? views.querySelector("button"))?.focus({ preventScroll: true });
  }

  function paintStepExit() {
    const current = upto();
    cut.hidden = current === null || !desk.checked;
    if (cut.hidden) return;
    const recipe = source.draft.value(["recipe"]);
    stepName.textContent = text.status.after(stepOf(recipe[current - 1]).label);
    const issue = built.get(row);
    const at = issue && Array.isArray(recipe) ? recipe.findIndex((_, i) => about(["recipe", i], issue)) : -1;
    const step = at < 0 ? "" : `${text.record.step(at + 1)}, ${stepOf(recipe[at]).label}`;
    wholeBlocked = issue ? text.status.wholeBlocked(issue.message, step) : "";
    showWhole.ariaDisabled = String(Boolean(issue));
    tip(showWhole, wholeBlocked || text.status.whole);
  }

  function paint() {
    paintBar();
    paintStepExit();
    issues.hidden = !refusals.length;
    const waits = unbuilt(refusals), lines = waits ? census() : refusals.slice(0, 6).map(problem);
    issues.classList.toggle("waits", waits);
    // A check can finish between pressing and releasing a button in the strip.
    if (waits || lines.length !== issues.childElementCount || lines.some((line, at) => !line.isEqualNode(issues.children[at]))) {
      keepFocus(issues, () => issues.replaceChildren(...lines));
    }
    const selected = readObject(state().select);
    if (!selected || selected.kind === "after") back = false;
    const chosen = readOnly() || selected?.kind === "after" ? null : selected, panel = chosen?.kind === "record" ? record.panel(chosen.address) : null;
    const object = valid && chosen?.kind !== "record" ? chosen : null, drawn = object && drawnOf(map.level, object);
    // A selection that comes back after an error in the text does not move the drawing.
    map.select(drawn ? object : null, { find: state().select !== selection });
    if (valid) selection = state().select;
    const over = drawn?.links ? desk.view.cables.filter(cable => linksOver(desk.view, cable.id).some(({ link }) => drawn.links.includes(link))).map(cable => cable.id) : [], held = drawn?.cables?.flatMap(cable => linksOver(desk.view, cable.id).map(({ link }) => link.key)) ?? [];
    map.mark([...over, ...held]);
    const start = !drawn && !panel && valid && !readOnly() && !source.text.trim();
    const wasHidden = side.hidden, leaves = !wasHidden && side.contains(document.activeElement);
    // The object of a card is not known while NetLab refuses the text. What a person has typed there stays until then.
    const holds = !valid && !drawn && !panel && chosen !== null && (typed() || side.querySelector(":invalid") !== null) && state().select === drawnFor;
    side.hidden = !drawn && !panel && !start && !holds;
    paste.hidden ||= start;  // The start has this button too.
    const close = button("×", () => desk.close(), { class: "close", title: text.close, "aria-label": text.close });
    paintSide(state().select, holds, () => drawn ? [close, ...card(drawn)] : panel ? [close, ...panel] : start ? starting() : []);
    if (left() === "outline") outline.paint();
    if (!sheet.hidden && desk.schema && !source.draft.tree.errors.length) paintSettings(sheet, settingsOf(source.draft, desk.view, desk.schema, desk.checked), desk.open);
    if (side.hidden !== wasHidden) map.keepVisible(side.hidden ? readObject(before) : object);
    if (leaves && side.hidden && !leaveCard(side)) focusOrigin(readObject(before));
    before = state().select;
    app.refresh();
  }

  /** Draws the page for a state of its address. The draft has the file of that state. */
  function show(now, visit) {
    if (forms.cardOpen && ["at", "select", "left", "view", "row"].some(name => now[name] !== modelState[name])) forms.depart();
    modelPlace = app.place;
    modelVisit = visit;
    modelState = now;
    const file = draft.file ?? "";
    // The steps of Undo belong to one opening of one file. A new model that was just saved has a name now, and keeps them.
    if (!ready || source.text !== draft.text || opening !== draft.opening || shownFile && shownFile !== file) {
      // The same file was read again, and its records can stand elsewhere.
      if (ready && shownFile === file) sayLost(giveBack({ early: true }));
      ready = false;
      clearDeletion?.();
      clearDeletion = null;
      checkedMetrics = null;
      closedSlips = new Set();
      slipCard.hidden = true;
      roster = null;
      queuedRun = null;
      source.open(draft.text, json() ? "json" : "yaml", recording());
      ready = true;
      desk.view = modelView(emptyAnswer(), new Draft(""));
      map.replace(emptyAnswer(), { whole: true });
      desk.partial = false;
      cut.hidden = true;
      reading = null;
      changes = [];
      fabricRows.clear();
      fabricKey = null;
      valid = true;
      refusals = [];
      held = wanted = moved = assigning = null;
      toAssign = [];
      options = standard;
      drawnFor = null;
      forms.close();
    }
    shownFile = file;
    ({ opening } = draft);
    row = /^\d+$/.test(now.row ?? "") ? Number(now.row) : 0;
    if (queuedRun && (queuedRun.place !== modelPlace || queuedRun.key !== queuedKey())) queuedRun = null;
    const beside = left();
    listHost.hidden = beside !== "outline";
    textHost.hidden = beside !== "yaml";
    const problemsHost = beside === "yaml" ? textHost : middle;
    if (issues.parentNode !== problemsHost) {
      if (beside === "yaml") textHost.append(issues);
      else middle.prepend(issues);
    }
    if (beside === "yaml") source.seen();
    page.classList.toggle("with-outline", beside === "outline");
    page.classList.toggle("with-text", beside === "yaml");
    if (now.view === "settings" || (now.color ?? "as") !== "as" || readOnly()) assigning = null;
    map.layer(now.color === "none" ? null : now.color);
    map.overlays({ hidden: now.hide?.split(",") ?? [], stacked: now.stacked === "1" });
    map.diagram(now.view === "diagram");
    drawing.hidden = now.view === "settings";
    sheet.hidden = !drawing.hidden;
    map.open(readDrawingPath(now.at) ?? []);
    check.show(app.place, app.draftCheck);
    choices.take();
    paint();
    if (beside === "yaml" && /^[1-9]\d*$/.test(now.line)) {
      source.reveal(Number(now.line), Number(now.column) || 1);
    }
    if (beside === "outline" && now.focus === "questions") {
      const add = listHost.querySelector('[data-section="questions"] .plus');
      add?.focus();
    }
    // A link asks for this once. In the address it would come again with every change of the page.
    if (now.line || now.column || now.focus) visit.pin({ line: null, column: null, focus: null });
  }

  /** Why a run is not possible although the page shows what was checked, or null. The steps after the chosen one can still fail. */
  function obstacle(answer) {
    const problem = reportMismatch?.issue.message ?? (unbuilt(refusals) ? text.census.first : missing(answer));
    if (problem || !desk.partial) return problem;
    return built.has(row) ? built.get(row)?.message ?? null : text.held.check;
  }

  /** What a button does with the model that is checked and on the page. The server refuses a version of a file that is not the one of the check, and then the page checks again. */
  const act = run => seen.act(async (mine, visit) => {
    try { await (saving = run(mine, visit)); } catch (error) {
      const changed = error.code === "conflict" ? await check.look() : [];
      throw changed.length ? new Error(text.run.changed(changed.join(", "))) : error;
    }
  });
  const onRun = act((mine, visit) => {
    const still = mine.still;
    mine.still = more => still(more) && !reportMismatch;
    return run(app, mine, options, visit);
  });
  const checkNeeded = () => unfinished() ? text.held.field : text.held.check;
  const runProblem = answer => answer ? obstacle(answer) : checkNeeded();
  const checking = () => check.waiting || valid && desk.partial && !built.has(row);
  const checkingStatus = () => checking() || changing > 0;
  function finishQueuedRun() {
    if (!queuedRun) return;
    if (!onModel() || queuedRun.place !== modelPlace || queuedRun.key !== queuedKey()) { queuedRun = null; return; }
    if (checkingStatus()) return;
    if (reportMismatch) {
      queuedRun = null;
      app.say(reportMismatch.issue.message);
      return;
    }
    if (kept.acting) return;
    const { answer } = seen;
    if (!answer && queuedRun.unnamed && draft.id && drawingKey !== keyOf(question())) return;
    queuedRun = null;
    if (!answer || app.running) return;
    const problem = obstacle(answer);
    if (problem) { if (answer.valid) app.say(problem); return; }
    if (answer.proof) onRun(modelVisit).catch(error => { if (onModel() && error.name !== "AbortError") app.say(error.message); });
  }

  /** Whether this page has the text of the open model. Another page can read the file again, and this one takes it when it is shown. */
  const inStep = () => onModel() || opening === draft.opening && source.text === draft.text;
  function runAction(answer = seen.answer, problem = runProblem(answer)) {
    const label = text.run.label(shownRows().length);
    if (onModel() && !unfinished() && (queuedRun || checking())) return {
      id: "run", label: queuedRun ? text.run.queued : label, primary: true, disabled: app.running,
      about: queuedRun ? text.run.cancelQueue : text.run.queue,
      run() {
        queuedRun = queuedRun ? null : { key: queuedKey(), place: modelPlace, unnamed: !draft.id };
        app.refresh();
      },
    };
    const some = answer && !answer.study && chosen(answer, options);
    return {
      id: "run", label, primary: true,
      about: problem ?? (some ? text.run.some(some.length, answer.questions.length) : text.run.tip), disabled: app.running || problem !== null, waits: answer ? null : problem, run: onRun,
    };
  }
  /** Saves the text on the page. A field that is being typed in is left first, so that its value is in the text. */
  const keep = run => async visit => {
    typing?.blur();
    if (kept.ready) {
      try {
        const saved = await (saving = kept.act(run)(visit));
        if (saved === null) cancelQueuedRun();
        return saved;
      } catch (error) {
        cancelQueuedRun();
        throw error;
      } finally {
        finishQueuedRun();
      }
    }
    if (!kept.acting && !seen.acting) { side.querySelector(":invalid")?.focus(); app.say(text.held.field); }
    return undefined;
  };
  const onSave = keep((mine, visit) => save(app, mine, visit)), onCopy = keep((mine, visit) => saveCopy(app, mine, visit));

  const rowName = at => nameOfRow(desk.view.rows[at]);
  /** The state of the runs that are not on the screen. */
  function checkedRuns() {
    const all = desk.view.rows.length, checked = built.size + (desk.partial ? 0 : 1);
    return valid && all > 1 && checked < all ? element("span", { "data-status": "checked-runs" }, text.status.built(checked, all)) : "";
  }

  function refusedRuns() {
    if (!valid || desk.view.rows.length < 2) return [];
    const bad = desk.partial ? [] : [...built].filter(([at, issue]) => issue && desk.view.rows[at]);
    if (reportMismatch && reportMismatch.row !== row) bad.unshift([reportMismatch.row, reportMismatch.issue]);
    const named = ([at, issue]) => (unbuilt([issue]) ? text.census.variant : text.status.variant)(rowName(at));
    const go = ([at, issue]) => button(named([at, issue]), () => app.move({ row: at ? String(at) : null }, { replace: true }), { class: "quiet problem", title: issue.message });
    return [...bad.length ? [go(bad[0])] : [],
      ...bad.length > 1 ? [element("span", { class: "problem" }, text.more(bad.length - 1))] : []];
  }

  /** The settings that look like a slip, over all variants that are checked. */
  function warningsNow() {
    const { rows, warnings, row: shownRow } = desk.view;
    const notes = rows.length > 1 ? [
      ...warnings.map(one => ({ ...one, variant: rowName(shownRow) })),
      ...[...notesByRow].flatMap(([at, all]) => at !== shownRow && rows[at] ? all.map(one => ({ ...one, variant: rowName(at) })) : []),
    ] : warnings;
    return valid ? warningLines(notes, desk.view.source) : [];
  }

  /** What opens the record that a slip is in, or its line where the outline has no such record. Null where neither is known. */
  function wayToSlip({ path: keys, jump }) {
    const path = pathOfPlace({ key_path: keys }), [section, name, field] = path;
    const listed = !readOnly() && name !== undefined && section !== "physical" && (section === "recipe" || kindOf(section));
    if (listed) return () => desk.open(`${section}/${name}`, section === "recipe" ? null : field);
    const pair = jump || !path.length ? null : source.draft.pair(path), line = jump?.line ?? (pair && source.draft.lineOf((pair.key ?? pair.value).range[0]));
    return line ? () => desk.reveal(line, jump?.column) : null;
  }

  /** Says each slip beside the model until a person closes it. The status line counts them all. */
  function paintSlips(lines) {
    slips = refusals.length ? [] : slipsOf(lines, desk.view.source).filter(one => !closedSlips.has(one.key));
    slipCard.hidden = !slips.length;
    const rows = slips.slice(0, 6).map(({ message, others, ...slip }, i) => element("p", {},
      element("span", {}, message, others ? `, ${text.more(others)}` : ""),
      wayToSlip(slip) ? button(text.warnings.show, () => wayToSlip(slips[i])()) : "",
      button("×", () => {
        closedSlips.add(slips[i].key);
        app.refresh();
        (slipCard.querySelector(".close") ?? tools.querySelector("[aria-pressed=true]"))?.focus();
      }, { class: "quiet close", title: text.close, "aria-label": text.close })));
    // A check can finish between pressing and releasing a button here.
    if (rows.length !== slipCard.childElementCount || rows.some((one, i) => !one.isEqualNode(slipCard.children[i]))) keepFocus(slipCard, () => slipCard.replaceChildren(...rows));
  }

  function syncClock(waiting) {
    const key = waiting ? keyOf(question()) : null;
    if (clock?.key === key) return;
    if (clock) clearInterval(clock.interval);
    clock = null;
    if (!waiting) return;
    const since = performance.now(), here = modelPlace;
    function tick() {
      if (here?.aborted || !checkingStatus()) { syncClock(false); return; }
      const label = text.status.check(Math.floor((performance.now() - since) / 1000));
      if (checkClock.textContent !== label) checkClock.textContent = label;
    }
    clock = { key, interval: setInterval(tick, 250) };
    tick();
  }

  return {
    show, cancelQueuedRun,
    /** Ends what Escape ends before it closes a card or goes one level up. Tells whether there was anything. */
    leave() {
      if (assigning === null) return false;
      finishAssigning();
      return true;
    },
    restoreRunText: content => desk.write(content),
    drawing: () => drawing.hidden ? null : drawing, closed,
    watchRun: signal => { if (inStep()) check.watch(signal); },
    /** For the other pages: null while this page has another text than the open model. */
    runAction: () => inStep() ? runAction() : null,
    menu: () => draft.file && !readOnly() ? [{ label: text.save.copy, run: onCopy, disabled: !kept.ready }, { label: text.inputs.menu, run: () => chooseFiles(app) }] : [],
    actions() {
      const { answer } = seen, problem = runProblem(answer);
      return [
        { id: "undo", icon: historyArrow(false), label: text.actions.undo, disabled: !source.can("undo") && !unfinished(), run: source.undo },
        { id: "redo", icon: historyArrow(true), label: text.actions.redo, disabled: !source.can("redo"), run: source.redo },
        { id: "save", label: text.actions.save, disabled: recording() || !(draft.changed || typed()) || !kept.ready, waits: halfway() ? text.held.field : null, run: onSave },
        runAction(answer, problem),
        { id: "options", icon: "⋯", label: text.run.options, disabled: problem !== null, run: () => askOptions(app, answer, options, next => { options = next; app.refresh(); }) },
      ];
    },
    status() {
      const waiting = checkingStatus(), old = waiting && Boolean(reading) && !desk.checked;
      const group = (...items) => element("div", { class: "model-status-state", role: "group", "aria-label": text.status.modelStatus, tabindex: 0 }, ...items);
      drawing.classList.toggle("previous", old);
      map.node.classList.toggle("counts-unavailable", !desk.checked);
      finder.refresh();
      previous.hidden = !old;
      syncClock(waiting);
      if (waiting && !desk.checked) return [group(checkClock)];
      const lines = warningsNow();
      paintSlips(lines);
      const { totals } = reading ?? {}, counts = totals?.nodes ? [["nodes", text.status.nodes(totals.nodes)], ["links", text.status.links(totals.links)]] : [];
      const edits = valid && desk.checked ? changes : [];
      const scalar = ([name]) => ["nodes", "links", "traffic"].includes(name);
      const capacities = edits.filter(one => !scalar(one)), otherTotals = edits.filter(scalar);
      const readings = new Map([...counts, ...otherTotals]);
      const shown = capacities.slice(0, 3), more = capacities.length - shown.length;
      const openTotals = ({ currentTarget }) => showEditTotals([...capacities, ...otherTotals],
        currentTarget.hidden ? currentTarget.closest("footer").querySelector(".model-status-more") : currentTarget);
      const good = valid && !refusals.length && !reportMismatch && desk.checked && !desk.partial && built.size >= desk.view.rows.length - 1 && [...built.values()].every(issue => !issue);
      // The drawing and its numbers are those of the last text that NetLab accepted.
      const needsMap = unbuilt(refusals), beforeTip = needsMap ? text.census.beforeTip : text.status.beforeTip;
      const error = needsMap ? text.census.unbuilt : left() === "yaml" ? "" : text.status.errors(refusals.length);
      const said = valid ? [...readings] : [["before", counts.length ? text.status.previous : ""]];
      if (error && refusals.length && (!valid || desk.checked)) said.unshift(["error", error]);
      const besides = Object.values(chosenFiles(state())).flat();
      const label = (kind, name) => desk.schema?.fieldsOf(kindOf(kind) ?? kind, {}).find(one => one.name === name)?.label ?? text.words(name);
      const summary = element("div", { class: "model-edit-summary" },
        ...shown.map(([name, value, short]) => button(shown.length === 3 && short
          ? element("span", { class: "edit-total-pair" }, ...short.map(part => element("span", {}, part)))
          : element("span", {}, value), openTotals,
        { class: "quiet edit-total", title: value, "aria-label": value, "aria-haspopup": "dialog", "data-action": `edit-total:${name}` })),
        more ? button(text.status.moreTotals(more), openTotals,
          { class: "quiet more-edit-totals", "aria-haspopup": "dialog", "data-action": "more-edit-totals" }) : "");
      if (waiting) return [summary, group(checkClock, ...refusedRuns(), checkedRuns())];
      return [summary,
      group(
        ...said.filter(([, value]) => value).map(([name, value]) => tip(element("span", { class: name === "error" && !needsMap ? "problem" : null }, value), name === "before" ? beforeTip : "")),
        besides.length && !readOnly() ? tip(button(text.inputs.with(besides.join(", ")), () => chooseFiles(app), { class: "quiet" }), text.inputs.title) : "",
        ...refusedRuns(),
        lines.length ? tip(button(text.warnings.count(lines.length), () => showWarnings(lines, desk.reveal), { class: "quiet model-status-warnings" }), text.warnings.tip) : "",
        draft.id && draft.changed && valid ? tip(button(text.changes.title, () => showChanges(app, desk.view.row, label).catch(error => app.say(error.message)), { class: "quiet" }), text.changes.tip) : "",
        // This changes with each answer of the check. What stands before it keeps its place under the mouse.
        checkedRuns(), good ? element("span", { class: "model-status-good" }, frameText.run.good) : "")];
    },
  };
}
