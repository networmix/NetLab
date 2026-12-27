// The open model while a person changes it: its network on a map or as a diagram, its text beside it, and the panel of
// what is selected. All of them change the same text, and the drawing follows it as soon as NetLab has read it. What
// NetLab says about a text goes to the page only while that text is still there, whatever address is open.
//
// The parts of the page get `desk`: { app, source, map, forms, view, cities, onMap } to read, and
//   edit(change)         makes a change of the text at once
//   change(change, then) makes it after NetLab has accepted the new text, or returns why not; selects `then`
//   write(text)          puts another model in place of this one
//   whole()              shows all of the network with the next change, as after a search has moved the map
//   select(object), find(object), go(at), reveal(line)   change what the page shows, through its address
import { button, element, keepFocus, select } from "../../frame/controls.js";
import { Draft } from "../../editing/draft.js";
import { levelOf, opened } from "../../editing/levels.js";
import { emptyAnswer, modelView } from "../../editing/view.js";
import { loadCities } from "../../map/cities.js";
import { createMap } from "../../map/map.js";
import { drawnOf } from "../../map/objects.js";
import { wireKey } from "../../map/network.js";
import { createCard } from "./card.js";
import { createCheck } from "./check.js";
import { createFinder } from "./finder.js";
import { createForms } from "./forms.js";
import { pasteList } from "./list.js";
import { save } from "./save.js";
import { createSource } from "./source.js";
import { text } from "./text.js";

/** What is selected, as the address has it. A mark for several objects is known by the first of them. */
export function writeObject(object) {
  if (!object) return null;
  const { kind, address } = object, one = kind === "nodes" || kind === "wires" ? address[0] : address;
  return `${kind}:${Array.isArray(one) ? wireKey(one) : one}`;
}
export function readObject(said) {
  const [, kind, one] = /^(nodes?|wires?|physical):(.+)$/s.exec(said ?? "") ?? [];
  if (!kind) return null;
  const address = kind.startsWith("wire") ? one.split("|") : one;
  return { kind, address: kind.endsWith("s") ? [address] : address };
}

/** Fills a host with the drawing, the text and the panels of the open draft. */
export function createWork(host, app) {
  const { draft, files } = app;
  const textHost = element("section", { class: "text", "aria-label": text.bar.source, hidden: "" }), bar = element("div", { class: "bar" }), views = element("div", { class: "views" }), issues = element("div", { class: "issues", role: "alert", hidden: "" });
  const drawing = element("div", { class: "drawing-host" }), side = element("aside", { class: "side", hidden: "" }), middle = element("section", { class: "middle" }, bar, issues, drawing);
  const page = element("div", { class: "work" }, textHost, middle, side);
  host.append(page);

  let shownFile = "", valid = true, refusals = [], ready = false, row = 0, wanted = null, whole = false, second;  // `wanted` is what a change selects once it is drawn.
  const state = () => app.state, readOnly = () => (draft.file ?? "").endsWith(".json");

  const source = createSource(textHost, said => {
    if (!ready) return;
    draft.edit(said);
    forms.close();
    check.start(150);
    app.refresh();
  });
  const desk = {
    app, source, cities: null, view: modelView(emptyAnswer(), new Draft("")),
    get onMap() { return map.level.mappable && state().view !== "diagram"; },
    edit(change) { source.apply(change); },
    write(content) { whole = true; app.move({ at: null, select: null, view: null, row: null }, { replace: true }); source.write(content); },
    whole() { whole = true; },
    async change(change, then = null) {
      const before = source.text, next = new Draft(before), problem = change(next)?.problem ?? await check.refusal(next.file);
      if (problem) return problem;
      if (source.text !== before) return text.moved;
      forms.close();
      wanted = then;
      source.apply(change);
      return null;
    },
    select(object) { app.move({ select: writeObject(object) }, { replace: true }); },
    go(at) { app.move({ at: at.join("/"), select: null }); },
    /** Shows an object at the level where it stands by itself. */
    find(object) {
      const path = object.kind === "node" ? map.index.byName.get(object.address).trail : object.address.split("/").map(step => `>${step}`), at = opened(map.index, levelOf(path));
      app.move({ at: at.join("/"), select: writeObject(object) });
      const spot = drawnOf(map.level, object)?.spot;
      if (spot && !at.length) map.look(spot);
    },
    reveal(line, column) { app.move({ text: "1" }, { replace: true }); source.reveal(line, column); },
  };
  const map = desk.map = createMap(drawing, {
    view: emptyAnswer(),
    // The panel could cover the mark before the second click that opens it.
    onSelect: (object, drawn) => {
      forms.close();
      clearTimeout(second);
      if (drawn?.inner && side.hidden) second = setTimeout(() => desk.select(object), 300); else desk.select(object);
    },
    onOpen: at => {
      clearTimeout(second);
      forms.close();
      if (at.join("/") !== (state().at ?? "")) desk.go(at);
    },
    onLayer: ({ color, hidden }) => app.move({ color: color === null ? "none" : color, hide: hidden.join() }, { replace: true }),
    edit: { onLink: (a, b) => forms.newLink(a, b), onEmpty: ({ spot }) => { if (forms.open) forms.close(); else if (spot && !map.level.at.length && valid && !readOnly()) forms.newPlace(spot); } },
  });
  const forms = desk.forms = createForms(desk), card = createCard(desk), finder = createFinder(desk);
  const paste = button(text.paste.title, () => pasteList(desk));
  bar.append(views, finder.node, paste);
  loadCities().then(found => { desk.cities = found; }, () => {});  // Without the cities a place still has a name and a point.

  const check = createCheck(app.request, () => ({ text: source.text, id: draft.id, revision: draft.revision, row, files: files.project.files }), {
    onWait: () => app.refresh(),
    onAnswer({ answer, issues: said }) {
      valid = !said;
      refusals = said ?? [];
      if (answer) {
        const first = whole || !desk.view.nodes.length && !desk.view.places.length;
        whole = false;
        desk.view = modelView(answer, source.draft);
        map.replace(answer, { whole: first });
        if (wanted) { const next = wanted; wanted = null; desk.select(next); }
      }
      map.lock(!valid || readOnly());
      paint();
    },
  });

  function paintBar() {
    const { view } = desk, now = state(), diagram = now.view === "diagram", { rows } = view, inside = Boolean(now.at);
    const choices = [["map", text.bar.map], ["diagram", text.bar.diagram]].map(([id, label]) => button(label, () => app.move({ view: id === "map" ? null : id }), { "aria-pressed": String(id === "diagram" === diagram) }));
    const variant = select(rows.map((one, i) => [String(i), Object.values(one).filter(Boolean).at(0) ?? String(i + 1)]), String(view.row));
    variant.setAttribute("aria-label", text.bar.variant);
    variant.addEventListener("change", () => app.move({ row: variant.value === "0" ? null : variant.value }));
    finder.adds(inside || diagram || !map.level.mappable && map.level.items.length > 0);
    finder.node.inert = !valid || readOnly();
    paste.hidden = inside || readOnly();
    // The field stays where it is, because a person may be typing into it when an answer comes.
    keepFocus(views, () => views.replaceChildren(
      button(text.bar.source, () => app.move({ text: now.text ? null : "1" }, { replace: true }), { "aria-pressed": String(Boolean(now.text)), class: "toggle" }),
      inside || !(map.level.mappable || !map.level.items.length) ? "" : element("div", { class: "segmented", role: "group" }, ...choices),
      rows.length > 1 ? variant : ""));
  }

  function paint() {
    paintBar();
    issues.hidden = !refusals.length;
    issues.replaceChildren(...refusals.slice(0, 6).map(({ message, places }) => {
      const place = places?.find(one => one.line > 0);
      return element("p", {}, element("span", {}, message), place ? button(text.status.line(place.line), () => desk.reveal(place.line, place.column ?? 1)) : "");
    }));
    const object = valid && !readOnly() ? readObject(state().select) : null, drawn = object && drawnOf(map.level, object);
    map.select(drawn ? object : null);
    const over = drawn?.links?.flatMap(link => link.over) ?? [], held = drawn?.cables ? desk.view.links.filter(link => drawn.cables.some(cable => link.over.includes(cable.id))).map(link => link.key) : [];
    map.mark([...over, ...held]);
    side.hidden = !drawn;
    keepFocus(side, () => side.replaceChildren(...drawn ? card(drawn) : []));
    app.refresh();
  }

  /** Draws the page for a state of its address. The draft has the file of that state. */
  function show(now) {
    const file = draft.file ?? "";
    // A new model that was just saved has a name now, and the same text and steps.
    if (!ready || source.text !== draft.text || shownFile && shownFile !== file) {
      ready = false;
      source.open(draft.text, readOnly() ? "json" : "yaml");
      ready = true;
      desk.view = modelView(emptyAnswer(), new Draft(""));
      map.replace(emptyAnswer(), { whole: true });
      valid = true;
      refusals = [];
      forms.close();
    }
    shownFile = file;
    row = /^\d+$/.test(now.row ?? "") ? Number(now.row) : 0;
    textHost.hidden = !now.text;
    if (now.text) source.seen();
    page.classList.toggle("with-text", Boolean(now.text));
    map.layer(now.color === "none" ? null : now.color);
    map.diagram(now.view === "diagram");
    map.open(now.at ? now.at.split("/") : []);
    check.start();
    paint();
  }

  return {
    show,
    actions: () => [
      { id: "undo", icon: "↶", label: text.actions.undo, disabled: !source.can("undo"), run: source.undo },
      { id: "redo", icon: "↷", label: text.actions.redo, disabled: !source.can("redo"), run: source.redo },
      { id: "save", label: text.actions.save, disabled: !draft.changed, run: visit => save(app, visit) },
    ],
    status() {
      const { nodes, links } = desk.view, said = valid ? nodes.length ? [text.status.nodes(nodes.length), text.status.links(links.length)] : [] : [text.status.errors(refusals.length)];
      return [...said, ...check.waiting ? [text.status.check] : []].map(one => element("span", { class: valid ? null : "problem" }, one));
    },
  };
}
