// The forms that open on the map: a new place, link or cable, a copy of a place, and what a change of a part that
// repeats should reach. `desk` is the page: see page.js.
import { button, element, field, focusOn, form, input, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { changes } from "../../editing/changes.js";
import { addCopy, copyOf, keepers, obstacle, patterns, reached, separate, setInCopy, share } from "../../editing/copies.js";
import { kilometres } from "../../editing/levels.js";
import { addCable, cableName, setRoute } from "../../editing/routes.js";
import { addressesOf, giveFact } from "../../editing/facts.js";
import { number } from "../../editing/yaml.js";
import { findPlaces } from "../../map/cities.js";
import { drawingAddress } from "../../map/path.js";
import { amount, chosenUnit, clean, recordsOf, refusal, unitOf } from "./parts.js";
import { text } from "./text.js";

const systems = view => [...new Set(view.nodes.map(node => node.asn).filter(asn => asn != null))].sort((a, b) => a - b);
/** A new node joins the only AS of a network, and none when there are several. */
export const onlySystem = view => { const all = systems(view); return all.length === 1 ? all[0] : null; };

/** A route over cables as a person reads it, with the cables that it shares with the first one of a list. */
export function routeName(way) {
  const words = text.cable, name = way.through.length ? words.through(text.list(way.through)) : cableName(way.cables[0]), shared = way.shared[0] ?? [];
  const said = way.length === null ? words.unknown(name) : words[way.estimated.length ? "about" : "by"](name, Math.round(way.length.approx).toLocaleString("en-US"), way.length.unit);
  return shared.length ? words.shares(said, shared.length > 2 ? words.cables(shared.length) : text.list(shared.map(cableName))) : said;
}
export const routeOptions = ways => ways.map((way, i) => [String(i), routeName(way)]);

export function createForms(desk) {
  let open = null, settle = null, activeCard = null;
  const cancel = () => button(text.cancel, leave);
  /** Ends the open form: with null when its change is made, with false when the person has gone back, else with the reason. */
  function close(said = text.moved, returnToOrigin = true) {
    const node = open, end = settle, card = activeCard, focused = node?.contains(document.activeElement) || document.activeElement === document.body;
    open = settle = activeCard = null;
    node?.remove();
    if (card && focused && returnToOrigin && (said === false || said === null)) {
      if (card.origin && !(said === null && card.entry)) focusOn(card.origin, desk.page);
      if (document.activeElement === document.body) desk.focusAfterCard();
    }
    end?.(said);
    desk.app.refresh();
  }
  /** Closes a form without its change. The field that opened it shows the value of the model again. */
  const leave = () => close(false);
  const dirtyCard = () => activeCard?.entries.some(({ field, value }) => held(field) !== value) || Boolean(activeCard?.entry);
  const held = field => field.matches('[type="radio"], [type="checkbox"]') ? field.checked : field.value;

  /** Keeps a changed card while a person looks at the map. A pristine card can be dismissed. */
  function look() {
    if (!activeCard) return false;
    if (!dirtyCard()) leave();
    return true;
  }

  /** Leaves one object or view, with a way back to the unpublished values. */
  function depart() {
    if (!activeCard) { close(); return; }
    const shown = activeCard;
    const restore = dirtyCard() ? shown.restore() : null;
    close(false, false);
    if (restore) desk.lostCard(shown.title, restore);
  }

  /** Opens a form beside a point of the drawing, or in its corner. Resolves as `close` says. */
  function display(node, mount) {
    if (activeCard) depart();
    else close();
    open = node;
    mount();
    node.addEventListener("keydown", event => { if (event.key === "Escape") { event.stopPropagation(); leave(); } });
    (node.querySelector("[data-first]") ?? node.querySelector("input:not(:disabled), select:not(:disabled), button:not(.close)"))?.focus();
    return new Promise(done => { settle = done; });
  }
  function show(node, point) {
    return display(node, () => {
      const { canvas } = desk.map, [x, y] = point ?? [canvas.clientWidth, 60];
      canvas.append(node);
      node.style.left = `${Math.max(8, Math.min(canvas.clientWidth - node.offsetWidth - 8, x + 16))}px`;
      node.style.top = `${Math.max(8, Math.min(canvas.clientHeight - node.offsetHeight - 8, y - 30))}px`;
    });
  }
  /** Opens a card that can use the full height of the workspace on a phone. */
  function card(title, body, { about = "", times = false, entry = null, origin = entry ?? document.activeElement, initial = null } = {}) {
    const heading = tip(element(times ? "h2" : "h3", { tabindex: -1 }, title), about);
    const closeButton = button("×", leave, { class: "close", title: text.close, "aria-label": text.close });
    const node = element("section", { class: times ? "popup map-card times-card" : "popup map-card wide", role: "dialog", "aria-label": title },
      element("div", { class: "map-card-title" }, heading, closeButton), body);
    const fields = [...body.querySelectorAll("input, select, textarea")];
    initial ??= fields.map(held);
    const entries = fields.map((field, i) => ({ field, value: initial[i] }));
    const panelFields = () => [...desk.side.querySelectorAll("input")].filter(field => field.getAttribute("aria-label") === entry?.getAttribute("aria-label"));
    const index = entry ? panelFields().indexOf(entry) : -1;
    const back = desk.cardContext();
    const restore = () => {
      const values = entries.map(({ field }) => held(field)), value = entry?.value;
      return () => back(() => {
        if (entry) {
          const field = panelFields()[index];
          if (!field) return false;
          field.value = value;
          field.dispatchEvent(new Event("again"));
          const choices = activeCard?.entries;
          if (!choices) return false;
          for (const [i, choice] of choices.entries()) choice.field.checked = values[i];
          open.querySelector("form").dispatchEvent(new Event("change"));
        } else card(title, body, { about, times, origin, initial });
        return true;
      });
    };
    const target = times ? null : desk.map.chosen;
    const place = desk.app.place, gone = () => { if (node === open) depart(); };
    place?.addEventListener("abort", gone, { once: true });
    return display(node, () => {
      activeCard = { title, origin, entry, entries, restore, target };
      desk.page.append(node);
      position();
    }).finally(() => place?.removeEventListener("abort", gone));
  }
  function position() {
    if (!activeCard?.target) return;
    const mark = desk.map.bounds(activeCard.target);
    const box = open.getBoundingClientRect(), left = open.classList.contains("at-left");
    const area = desk.map.node.getBoundingClientRect(), right = left ? area.right : box.right;
    open.classList.toggle("at-left", Boolean(mark && mark.left < right && mark.right > right - box.width && mark.top < box.bottom && mark.bottom > box.top));
  }

  /** A submitted card can be left while its check is in flight. Its answer then cannot change the model. */
  const changeCard = (change, options) => {
    const card = open;
    return desk.change(change, { ...options, current: () => open === card });
  };
  const popup = (title, children, submit, action, className = "popup", ready = undefined) => form(className, [title ? element("h3", {}, title) : "", ...children], submit, [cancel()], action, ready);

  /** Tells a person why a change that has no form of its own was refused. */
  function refused(said) {
    show(element("div", { class: "popup", role: "alert" }, element("p", {}, said), element("div", { class: "buttons" }, button(text.close, leave))));
  }

  function referenceLines(draft, numbers) {
    if (!numbers.length) return [];
    const lines = draft.text.split("\n");
    return [element("p", {}, tip(element("span", {}, text.remove.references), text.remove.referencesTip)), element("ul", { class: "change-list" },
      ...numbers.map(line => element("li", {}, `${text.status.line(line)} `, element("code", {}, lines[line - 1].trim()))))];
  }

  /** Deletes the records and their references together. */
  function remove(name, before, view, found, after) {
    if (!desk.checked || before !== desk.source.draft || view !== desk.view) { desk.app.say(text.wait); return; }
    desk.edit(found.remove, { apart: true, after, deleted: name });
  }

  /**
   * Asks whether a change goes to one copy of a blueprint or to all, and makes it. A single copy needs no question.
   * `reach` has what each answer changes, in words.
   * Resolves with why it is not possible, with false when the person has gone back, and with null when it is made.
   */
  function scope(copy, { title, submit = text.change, all, only, reach = {}, keeps = [], apart = false, renamed = null, deleting = null, entry = null }) {
    if (copy.all.length < 2) return desk.change(all, { renamed, deleted: deleting?.name });
    const words = text.copy, choice = (value, label, more = "") => element("label", { class: "choice" }, element("input", { type: "radio", name: "scope", value, checked: value === "all" ? "" : null }),
      element("span", {}, label, more));
    const before = desk.source.draft, view = desk.view, references = element("div");
    const flags = [choice("all", words.all(copy.all.length, reach.all), keeps.length ? tip(element("small", {}, words.keeps(text.list(keeps))), words.keepsTip) : ""),
      copy.alone ? choice("only", words.only(copy.holder.id, reach.only), apart ? tip(element("small", {}, words.separated), words.apart(copy.holder.id)) : "") : ""];
    const every = () => node.querySelector("[name=scope]:checked").value === "all";
    const node = form("model", [...flags, references], submit, [cancel()], () => {
      if (deleting && (before !== desk.source.draft || view !== desk.view || !desk.checked)) return text.moved;
      return changeCard(every() ? all : only, { renamed, apart: apart && (!every() || Boolean(deleting)), deleted: deleting?.name });
    });
    if (deleting) {
      const button = node.querySelector("button[type=submit]");
      button.className = "danger";
      const reveal = () => {
        const scope = every() ? deleting.all : deleting.only;
        button.textContent = scope.label;
        references.replaceChildren(...referenceLines(before, scope.lines));
      };
      node.addEventListener("change", reveal);
      reveal();
    }
    return card(title, node, { entry });
  }
  /** The same for a button, which has no place for a refusal. */
  async function ask(copy, change) {
    if (copy.all.length > 1) { scope(copy, change); return; }
    const said = await desk.change(change.all, { deleted: change.deleting?.name });
    if (said) refused(said);
  }

  /** Changes a number of a record, after a question when the record stands in a blueprint. Says the same as `scope`. */
  function changeNumber(id, path, name, value, title, entry) {
    const copy = path[0] === "blueprints" ? copyOf(desk.view, desk.source.draft, id) : null;
    if (!copy) { desk.edit(draft => draft.set([...path, name], number(value))); return null; }
    const direct = path.length === 4;  // A record inside a holder of the blueprint cannot be a parameter of the copy.
    const inOne = draft => {
      if (direct) setInCopy(draft, { copy, path, field: name, value, only: true });
      else draft.set([...separate(draft, copy).inside, ...path.slice(2), name], number(value));
    };
    const keeps = direct ? keepers(desk.view, desk.source.draft, copy, path, name) : [], found = reached(desk.view, { copy, path, keeps });
    const kind = path.at(-2), said = all => (desk.view.omitted[kind === "links" ? "wires" : "nodes"] ? text.status.shown : text.status)[kind](all.length);
    return scope(copy, { title, entry, reach: { all: said(found.all), only: said(found.only) }, all: draft => { setInCopy(draft, { copy, path, field: name, value, only: false }); }, only: inOne, keeps, apart: !direct });
  }

  function newPlace(spot, city) {
    const words = text.place, { view } = desk, taken = new Set(view.places.map(one => one.id)), nodeNames = new Set([...view.nodes, ...view.holders].map(one => one.id));
    // A click beside a city means the city, and the larger one of two.
    const near = city ?? (desk.cities?.cities ?? []).filter(one => Math.abs(one.lat - spot[0]) < 0.4).map(one => [kilometres(spot, [one.lat, one.lon]), one])
      .filter(([away]) => away < 40).sort((a, b) => b[1].people / (1 + b[0]) - a[1].people / (1 + a[0]))[0]?.[1];
    const guess = near ? clean(near.city ?? near.name) : "", usable = guess && !taken.has(guess);
    const name = input({ value: usable ? guess : "", "data-first": usable ? null : "" }), nodes = input({ placeholder: guess, "data-first": usable ? "" : null });
    name.addEventListener("input", () => { nodes.placeholder = clean(name.value); });
    show(popup(words.title, [field(words.name, name), field(words.nodes, nodes)], words.go, () => {
      const called = clean(name.value), listed = [...new Set(nodes.value.split(",").map(clean).filter(Boolean))], names = listed.length ? listed : [called];
      if (!called) return text.needName;
      const twice = taken.has(called) ? called : names.find(one => nodeNames.has(one));
      if (twice) return text.taken(twice);
      close();
      if (city) desk.whole();
      desk.edit(draft => changes.place(draft, { name: called, lat: spot[0], lon: spot[1], nodes: names, asn: onlySystem(view) }));
      return null;
    }, "popup new-place"), desk.map.point(spot));
  }

  /** Adds a node to what the drawing shows, and returns why that is not possible. */
  function newNode(raw, at) {
    const { view } = desk, name = clean(raw), parent = drawingAddress(at, "node"), draft = desk.source.draft;
    if (!name) return text.needName;
    if ([...view.nodes, ...view.holders].some(one => one.id === (parent ? `${parent}/${name}` : name))) return text.taken(name);
    const holder = view.holders.find(one => one.id === parent), copy = holder && copyOf(view, draft, holder.id);
    if (copy?.holder === holder && holder) {
      ask(copy, { title: text.copy.addNode(name), submit: text.node.add,
        all: one => one.add([...copy.inside, "nodes"], name, "{}"), only: one => one.add([...separate(one, copy).inside, "nodes"], name, "{}"), apart: true });
    } else if (holder?.own) desk.edit(one => one.add([...holder.path, "nodes"], name, "{}"));
    else desk.edit(one => changes.node(one, { name, place: drawingAddress(at, "place") || null, asn: onlySystem(view) }));
    return null;
  }

  /** What a link can end at: every member of a family at once, or one node. */
  function endsOf(item) {
    const families = new Map();
    for (const { id } of item.nodes) {
      const [, family] = /^(.*[^\]])\[\d+\]$/.exec(id) ?? [];
      if (family) families.set(family, (families.get(family) ?? 0) + 1);
    }
    const sizes = new Map([...families].filter(([, n]) => n > 1));
    // The title names the place, so the name of a copy before each of its nodes says nothing new.
    const holder = `${item.nodes[0].id.split("/")[0]}/`, inside = item.nodes.every(node => node.id.startsWith(holder)), short = id => inside ? id.slice(holder.length) : id;
    return { sizes, options: [...[...sizes].map(([id, n]) => [id, text.copy.every(short(id), n)]), ...item.nodes.slice(0, 500).map(node => [node.id, short(node.id)])] };
  }

  function middle(a, b) {
    if (!a.spot || !b.spot || !desk.onMap) return undefined;
    const [[x1, y1], [x2, y2]] = [a, b].map(one => desk.map.point(one.spot));
    return [(x1 + x2) / 2, (y1 + y2) / 2];
  }

  function newLink(a, b, asCable = !(a.nodes.length && b.nodes.length)) {
    const places = a.kind === "place" && b.kind === "place", { view } = desk, words = text.link, title = words.between(a.name, b.name);
    const kinds = places ? element("div", { class: "segmented", role: "group" }, ...[[false, text.cable.link], [true, text.cable.cable]].map(([value, label]) =>
      button(label, () => newLink(a, b, value), { "aria-pressed": String(value === asCable) }))) : "";
    if (places && asCable) { newCable(a, b, title, kinds); return; }
    const empty = [a, b].find(one => !one.nodes.length);
    if (empty) { show(element("div", { class: "popup" }, kinds, element("p", {}, words.needNodes(empty.name)), element("div", { class: "buttons" }, cancel())), middle(a, b)); return; }
    const [left, right] = [a, b].map(endsOf), from = select(left.options, left.options[0][0]), to = select(right.options, right.options[0][0]);
    const last = view.links.at(-1)?.capacity, capacity = input({ value: typeof last === "number" ? String(last) : "", inputmode: "decimal", "data-first": "" }), rate = unitOf(view, "rate");
    const delay = input({ inputmode: "decimal" }), time = unitOf(view, "time"), pattern = select([], ""), patternField = field(text.copy.pattern, pattern);
    const way = select([["", text.cable.none]], ""), wayField = field(text.cable.route, way), unread = element("p", { class: "note", role: "status" });
    let ways = [], finding = places;  // The routes are found before the link can be added, so that the person sees which one it takes.
    wayField.hidden = true;
    if (places) desk.ways.find(a.placeId, b.placeId).then(found => {
      ways = found ?? [];
      wayField.hidden = !ways.length;
      way.prepend(...routeOptions(ways).map(([value, label]) => element("option", { value }, label)));
      if (ways.length) way.value = "0";
    }, error => { unread.textContent = error.message; }).finally(() => { finding = false; node.update(); });
    const paired = () => {
      const m = left.sizes.get(from.value) ?? 1, n = right.sizes.get(to.value) ?? 1;
      patternField.hidden = m === 1 && n === 1;
      pattern.replaceChildren(...[["all", text.copy.each(m * n)], ...m === n && m > 1 ? [["same", text.copy.pairs(n)]] : []].map(([value, label]) => element("option", { value }, label)));
    };
    for (const node of [from, to]) node.addEventListener("change", paired);
    paired();
    const node = popup(title, [kinds, element("div", { class: "pair" }, field(words.from, from), field(words.to, to)), patternField,
      field(words.capacity, capacity, null, rate), field(words.delay, delay, null, time), wayField, unread], words.go, async () => {
      const stated = delay.value.trim() !== "";
      if (!(amount(capacity.value) > 0) || stated && !(amount(delay.value) >= 0)) return refusal(capacity.value, refusal(delay.value, text.needNumber));
      const link = { a: from.value, b: to.value, capacity: amount(capacity.value), delay: stated ? amount(delay.value) : null, unit: chosenUnit(rate), same: !patternField.hidden && pattern.value === "same" };
      const make = (draft, one) => {
        const name = changes.link(draft, one);
        if (stated && chosenUnit(time)) changes.measure(draft, "time", chosenUnit(time));
        return name;
      };
      const copy = copyOf(view, desk.source.draft, link.a), inside = copy && copyOf(view, desk.source.draft, link.b)?.holder === copy.holder;
      if (inside) {
        const add = own => draft => { make(draft, { ...link, a: copy.inner(link.a), b: copy.inner(link.b), inside: own(draft).inside }); };
        close();
        await ask(copy, { title: text.copy.addLink(words.between(link.a, link.b)), submit: words.go,
          all: add(() => copy), only: add(draft => separate(draft, copy)), apart: true });
        return null;
      }
      return desk.change(draft => {
        const name = make(draft, link);
        if (way.value) setRoute(draft, { path: ["network", "links", name], cables: ways[Number(way.value)].cables });
      });
    }, "popup", () => !finding);
    show(node, middle(a, b));
    capacity.select();
  }

  function newCable(a, b, title, kinds) {
    const words = text.cable, { view } = desk, unit = view.units.length;
    const length = input({ inputmode: "decimal", "data-first": "" });
    // The links between these places that no cable carries yet can take the new one.
    const place = id => desk.map.index.byName.get(id)?.place, both = [a.placeId, b.placeId];
    const free = recordsOf(view.links.filter(link => link.path?.[0] === "network" && !link.over.length)).filter(({ links }) => links.every(link => both.every(one => [link.a, link.b].map(place).includes(one))));
    const take = element("input", { type: "checkbox", checked: "" });
    const fieldName = element("span", {}, words.length), unread = element("p", { class: "note", role: "status" });
    let edited = false;
    length.addEventListener("input", () => { edited = true; });
    const finding = desk.ways.length(a.placeId, b.placeId).then(found => {
      if (!edited && found?.approx > 0) {
        length.value = String(found.approx);
        fieldName.textContent = words.straight;
        if (document.activeElement === length) length.select();
      }
    }, error => { unread.textContent = error.message; });
    show(popup(title, [kinds, field(fieldName, length, null, element("span", {}, unit)),
      free.length ? element("label", { class: "choice" }, take, words.take(free.length)) : "", unread], words.go, async () => {
      await finding;
      const value = length.value.trim() ? amount(length.value) : null;
      if (value !== null && !(value > 0)) return refusal(length.value, text.needNumber);
      return desk.change(draft => {
        const name = addCable(draft, { a: a.placeId, b: b.placeId, length: value, unit: view.stated.length });
        if (take.checked) for (const { path } of free) setRoute(draft, { path, cables: [name] });
      });
    }), middle(a, b));
  }

  /** Moves a node, and says the same as `scope`. Its links over cables take the shortest way from the new place, or none, after a question. */
  async function move(node, place) {
    const { view } = desk, words = text.cable, far = link => desk.map.index.byName.get(link.a === node.id ? link.b : link.a).place;
    const plan = recordsOf(view.links.filter(link => (link.a === node.id || link.b === node.id) && link.over.length && link.path?.[0] === "network"))
      .map(({ path, links: [link] }) => ({ path, name: text.link.between(link.a, link.b), to: far(link) }));
    try {
      for (const one of plan) {
        const ways = await desk.ways.find(place, one.to);
        if (!ways) return text.moved;
        [one.way] = ways;
      }
    } catch (error) { return error.message; }
    if (!plan.length) { desk.edit(draft => changes.move(draft, { path: node.path, place })); return null; }
    return show(popup(words.move(node.id, place), [element("p", {}, words.routes), element("ul", {}, ...plan.map(one => element("li", {}, `${one.name}: ${one.way ? routeName(one.way) : words.none}`)))], words.moveGo, () => desk.change(draft => {
      changes.move(draft, { path: node.path, place });
      for (const one of plan) setRoute(draft, { path: one.path, cables: one.way?.cables ?? [] });
    }), "popup wide"));
  }

  function copyPlace(item) {
    const words = text.copy, { view } = desk, draft = desk.source.draft, sample = item.nodes[0].id, copy = copyOf(view, draft, sample);
    const whole = copy?.alone && copy.holder.path.length === 3 && item.nodes.every(node => node.id.startsWith(`${copy.holder.id}/`));
    if (obstacle(view, item.placeId, item.nodes, whole ? copy : null)) { refused(words.obstacle); return; }
    const empty = view.places.filter(place => !view.nodes.some(node => node.place === place.id || node.place?.startsWith(`${place.id}/`)));
    const options = element("datalist", { id: "copy-to" }), to = input({ placeholder: words.hint, list: "copy-to", autofocus: "" }), said = city => text.find.city(city.name, city.area);
    const suggest = () => {
      const query = to.value.trim().toLowerCase();
      options.replaceChildren(...[...empty.map(one => one.id).filter(id => id.toLowerCase().includes(query)), ...desk.cities ? findPlaces(desk.cities, to.value, 12).filter(one => one.name).map(said) : []].map(value => element("option", { value })));
    };
    to.addEventListener("input", suggest);
    suggest();
    const template = input({ value: "Site" in draft.section("blueprints") ? "" : "Site" }), lines = whole ? [] : patterns(draft);
    const body = form("model", [field(words.where, to), options,
      ...whole ? [] : [field(words.template, template), element("p", { class: "note" }, tip(element("span", {}, words.renamed(sample, `${item.name}/${sample}`)), words.renamedTip))],
      lines.length ? element("p", { class: "warn" }, tip(element("span", {}, words.stars(text.list(lines.map(String)), lines.length)), words.starsTip)) : ""], words.go, [cancel()], () => {
      const wanted = to.value.trim().toLowerCase(), old = view.places.find(one => one.id.toLowerCase() === wanted);
      const city = old ? null : desk.cities?.cities.find(one => said(one).toLowerCase() === wanted) ?? desk.cities?.cities.find(one => one.name.toLowerCase() === wanted);
      if (old && !empty.includes(old)) return words.occupied(old.id);
      if (!old && !city) return words.needPlace;
      const name = old?.id ?? clean(city.name), called = clean(template.value);
      if (!old && view.places.some(one => one.id === name)) return text.taken(name);
      if (!whole && !called) return text.needName;
      if (!whole && draft.pair(["blueprints", called])) return text.taken(called);
      desk.whole();
      return changeCard(one => {
        const path = whole ? copy.holder.path : share(one, view, { place: item.placeId, nodes: item.nodes, template: called }).path;
        if (city) changes.place(one, { name, lat: city.lat, lon: city.lon, nodes: [] });
        addCopy(one, { path, place: name, taken: new Set(Object.keys(one.value(["network", "nodes"]))) });
      });
    });
    card(words.title(item.name), body, { about: words.help });
  }

  /** Gives what a mark of the drawing stands for a fact. */
  const setFact = (item, fact, value) => desk.change(draft => {
    const refused = giveFact(draft, { view: desk.view, nodes: addressesOf(draft, item), fact, value });
    return refused && { problem: text.fact[refused.reason]({ ...refused.about, file: refused.about.file && desk.fileName(refused.about.file), fact }) };
  });
  const setSystem = (item, asn) => setFact(item, "asn", asn);
  /** Asks for the number of a new AS, for some nodes or for those that a person then picks on the map. */
  function newSystem(item) {
    const words = text.as, asn = input({ value: String(Math.max(64999, ...systems(desk.view)) + 1), inputmode: "numeric", "data-first": "" });
    return show(popup(words.add, [field(words.number, asn)], text.add, () => {
      const value = amount(asn.value);
      if (!Number.isInteger(value) || value < 1 || value > 4294967295) return words.need;
      if (item) return setSystem(item, value);
      close(null);
      desk.assign(value);
      return null;
    }));
  }

  return { close, leave, depart, look, position, card, changeCard, get open() { return open !== null; }, get cardOpen() { return activeCard !== null; }, refused, remove, scope, ask, changeNumber, newPlace, newNode, newLink, move, copyPlace, setSystem, setFact, newSystem, systems: () => systems(desk.view) };
}
