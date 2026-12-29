// The panel of a part of the model that is no object of the drawing: a demand, a question, a failure, a rule. Its
// fields are those that NetLab-Model describes. The usual ones are on the screen, and the others one search away.
import { button, choose, element, focusOn, input } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { changes } from "../../editing/changes.js";
import { failureNames } from "../../editing/additions.js";
import { free } from "../../editing/draft.js";
import { removal } from "../../editing/removal.js";
import { renameRecord } from "../../editing/rename.js";
import { kindOf } from "../../editing/schema.js";
import { designs, fieldsFor, sitesOf, stepOf } from "../../editing/steps.js";
import { deleteLabel } from "../../editing/text.js";
import { studyFields } from "./compare.js";
import { reportBindings } from "../../editing/metrics.js";
import { createLists } from "./lists.js";
import { mix, whatFails } from "./failures.js";
import { entry } from "./entry.js";
import { clean, unitChoices, unused } from "./parts.js";
import { askTimes } from "./times.js";
import { choice, control, raw, without } from "./values.js";
import { text } from "./text.js";

const words = text.record, isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
/** The path of a record from its address: "demands/all-pairs", "rules/0", "recipe/2", "compare/design", "metrics" or "units". */
export const pathOf = address => {
  const [section, ...name] = address.split("/");
  if (section === "metrics") return ["study"];
  if (section === "compare") return ["study", "vars", name.join("/")];
  return name.length ? [section, ["rules", "recipe"].includes(section) ? Number(name.join("/")) : name.join("/")] : [section];
};

export function createRecord(desk) {
  const list = createLists(desk), asked = new Map(), read = () => desk.source.draft;  // The fields that a person has just asked for, by the path of their record.
  const wanted = path => { const key = path.join("/"); if (!asked.has(key)) asked.set(key, new Set()); return asked.get(key); };

  // What a person has just chosen in the fields of the record in the panel. It ends when the panel shows another one.
  let shown = null, chosen = new Map();
  const own = field => { if (!chosen.has(field)) chosen.set(field, {}); return chosen.get(field); };

  /** What a field can name, by the name of the field. */
  function namesFor({ name, types: [type] = [] }) {
    const { view } = desk, draft = read(), section = one => Object.keys(draft.section(one)), nodes = () => view.nodes.map(one => one.id);
    const all = {
      location: () => view.places.map(one => one.id), nodes, source: nodes, destination: nodes, links: () => [...new Set(view.links.map(one => one.id))],
      physical: () => [...view.places, ...view.cables].map(one => one.id), demands: () => [...new Set(view.demands.map(one => one.name.split("/")[0]))], domains: () => view.domains.map(one => one.name),
      failures: () => failureNames(draft, view), ...Object.fromEntries(["placement", "max_scale", "loss_over_time"].map(type => [type, () => view.questions.filter(one => one.type === type).map(one => one.name)])),
      ...Object.fromEntries(["failure_study", "max_scale_study", "time_study"].map(one => [one, () => failureNames(draft, view)])), shared_through: () => ["start", ...(draft.value(["recipe"]) ?? []).map(one => stepOf(one).name)],
      campaign: () => section("campaigns"), maintenance_plan: () => section("maintenance"), health_policy: () => section("health"), component: () => section("components"), blueprint: () => section("blueprints"), campaigns: () => section("campaigns"), maintenance: () => section("maintenance"),
      scale: () => view.questions.filter(one => one.type === "max_scale").map(one => one.name),
    }[name];
    const { metros, dcs, ...rest } = sitesOf(view);
    const made = { file: () => desk.files().map(one => one.name), metros: () => view.places.filter(one => metros.includes(one.id)).map(one => [one.id, one.label ?? one.id]), power: () => dcs, matrix: () => [...new Set(["default", ...view.demands.map(one => one.name.split("/")[0])])], design: () => [...designs, ...section("blueprints")], cards: () => section("components") }[type];
    if (rest[type]) {
      const equipment = Object.entries(draft.section("components")).filter(([, one]) => {
        const ports = one?.["attrs.ports"] ?? one?.attrs?.ports;
        return typeof ports !== "number" || (type === "roles" ? ports > 1 : ports <= 1);
      }).map(([name]) => name);
      if (type !== "inside") return { rows: rest[type], choices: equipment };
      const fabric = desk.fabricChoices();
      return { rows: Object.keys(fabric.pairs).sort(), choices: equipment, installed: fabric.pairs,
        variant: fabric.variant, current: fabric.variant === null ? null : fabric.current, waits: fabric.checked < fabric.total };
    }
    return (made ?? all)?.() ?? [];
  }

  function put(path, value) {
    if (path[0] === "study" && reportBindings.includes(path[1])) return desk.changeBinding(path, value);
    if (path[0] === "domains" && path.slice(2).join() === "forwarding,routing" && value !== undefined) {
      const choose = () => read().pair(path.slice(0, 2)) ? desk.edit(draft => changes.routing(draft, { view: desk.view, name: path[1], routing: value })) : text.moved;
      // Only BGP needs the nodes of the domain, for their AS numbers.
      const field = path.join("/");
      if (value === "bgp") return desk.choose(field, choose);
      desk.unchoose(field);
      return choose();
    }
    return desk.edit(draft => {
      if (value === undefined) draft.clear(path); else draft.put(path, value);
    });
  }

  function unitFor(spec, path) {
    if (path[0] === "units" || !spec.unit) return "";
    const { view } = desk, options = unitChoices[spec.unit];
    if (spec.types[0] === "per_mega") return element("span", {}, words.perMega(view.units.rate));
    if (options && unused(view, spec.unit)) {
      const node = choice(view.units[spec.unit], unit => desk.edit(draft => changes.measure(draft, spec.unit, unit)), options.map(one => [one, one]));
      node.setAttribute("aria-label", words.unit);
      return node;
    }
    if (options) return element("span", {}, view.units[spec.unit]);
    return ["W", "percent"].includes(spec.unit) ? element("span", {}, words.units[spec.unit]) : "";
  }

  /** How many elements the selection at a path takes, as NetLab found in the network on the page, or nothing for another field. */
  function found(path) {
    const [section, name, field] = path, n = desk.checked && path.length === 3 ? desk.view.selections[section]?.[name]?.[field] : undefined;
    return n === undefined ? "" : element("small", { class: "found-count" }, text.elements[["source", "destination"].includes(field) ? "nodes" : field](n));
  }

  /** The name of a field, its control, and what else can be done with it. */
  function row(spec, path, value, set = next => put(path, next)) {
    const one = (now, change) => control(spec, now, change, namesFor(spec)), count = found(path);
    // The number is that of the variant on the page.
    const varied = desk.compare.varied(value, (now, change, option) => { const each = one(now, next => next === undefined ? words.needValue : change(next)); return count && desk.compare.shows(value, option) ? element("div", {}, each, count) : each; }), node = varied ?? one(value, set), unit = unitFor(spec, path), problems = desk.problems(path);
    const choice = varied ? null : node.matches("select") ? node : node.querySelector("select");
    if (choice) desk.waitWith(path.join("/"), choice);
    const name = tip(element("span", { class: "name" }, spec.label), spec.about ?? "", { lines: [spec.standard ?? without(spec)].filter(one => one != null).map(one => [words.default, String(one)]) });
    const more = value === undefined ? "" : button("⋯", event => choose(event.currentTarget, spec.label, [
      ...spec.needed ? [] : [[words.reset, () => set(undefined)]], [words.yaml, () => desk.reveal(read().lineOf(read().pair(path).key.range[0]))], ...desk.compare.items(path, value, spec.label, spec.types),
    ]), { class: "more", "aria-label": words.more(spec.label), "aria-haspopup": "menu" });
    return element("div", { class: `prop${problems.length ? " bad" : ""}`, "data-field": path.join("/") }, name, element("div", { class: "with-unit" }, node, unit), more, varied ? "" : count,
      ...problems.map(one => element("p", { class: "problem" }, one.message)));
  }

  /** The button that finds a field that is not on the screen. */
  function adder(specs, path) {
    const holder = element("div", { class: "adder" }), open = button(words.add, () => {
      const box = input({ placeholder: words.find, "aria-label": words.find }), list = element("div", { class: "menu-list" });
      const fill = () => {
        const query = box.value.trim().toLowerCase(), found = specs.filter(one => `${one.label} ${one.name}`.toLowerCase().includes(query));
        list.replaceChildren(...found.length ? found.map(one => button(one.label, () => { wanted(path).add(one.name); desk.repaint(); focusField([...path, one.name]); })) : [element("p", { class: "note" }, text.find.nothing)]);
      };
      box.addEventListener("input", fill);
      box.addEventListener("keydown", event => {
        if (event.key === "Enter") { event.preventDefault(); list.querySelector("button")?.click(); }
        if (event.key === "Escape") { event.stopPropagation(); holder.replaceChildren(open); focusOn(open); }
      });
      holder.replaceChildren(box, list);
      fill();
      box.focus();
    }, { class: "quiet" });
    holder.append(open);
    return specs.length ? holder : "";
  }

  function focusField(path) {
    const node = desk.side.querySelector(`[data-field="${CSS.escape(path.join("/"))}"]`), box = node?.querySelector("input, select, textarea, summary, button");
    box?.focus();
    node?.scrollIntoView({ block: "nearest" });
  }

  /** The fields of a record, with the records inside it as groups that open. */
  function fields(specs, path, value, { hide = [], after = {} } = {}) {
    const has = isMap(value) ? value : {}, known = new Set(specs.map(one => one.name)), open = wanted(path);
    const usable = specs.filter(one => !hide.includes(one.name)), shown = usable.filter(one => has[one.name] !== undefined || one.common || open.has(one.name));
    return [
      ...shown.flatMap(one => {
        const at = [...path, one.name], now = has[one.name], { inside } = desk.schema;
        const inner = one.inner ?? inside(one);
        if (!one.types.includes("record") || !inner.length || now !== undefined && !isMap(now) || now === undefined && one.types.length > 1) return [row(one, at, now), ...(after[one.name] ? [after[one.name]] : [])];
        return element("details", { class: "group", open: now !== undefined || open.has(one.name) ? "" : null, "data-field": at.join("/") }, element("summary", {}, one.label), ...fields(inner, at, now));
      }),
      // What the description does not know, such as a dotted path to an attribute.
      ...Object.keys(has).filter(name => !known.has(name) && !hide.includes(name)).map(name => row({ name, label: name.replace(/^attrs\./, ""), types: ["any"], allowed: [] }, [...path, name], has[name])),
      adder(usable.filter(one => !shown.includes(one)), path),
    ];
  }

  function title(path, taken) {
    const [section, name] = path, node = input({ value: name, class: "title", "aria-label": text.place.name });
    return entry(node, async () => {
      const next = clean(node.value);
      if (next === name) { node.value = name; return null; }
      if (!next || taken.includes(next)) return next ? text.taken(next) : text.needName;
      const result = await desk.edit(draft => {
        const lines = renameRecord(draft, path, next);
        return lines.length ? { problem: text.mixed(name, text.list(lines.map(String))) } : null;
      }, { after: () => desk.follow({ kind: "record", address: `${section}/${next}` }) });
      return result === false ? false : result?.problem ?? null;
    });
  }

  /** A record as one text, when it has no fields of its own. */
  const whole = (value, set) => { const node = raw(value, set); node.setAttribute("aria-label", words.value); return node; };

  function prices(fabric) {
    const own = read().section("components"), optics = text.optics;
    const available = Object.entries(fabric.components).filter(([name]) => !Object.hasOwn(own, name));
    if (!available.length) return null;
    return element("section", { class: "optic-prices" }, tip(element("strong", {}, optics.prices), optics.hint),
      ...available.map(([name, part]) => element("div", {},
        element("span", {}, [name, part.capex, part.power === undefined ? undefined : `${part.power} W`].filter(one => one !== undefined).join(" · ")),
        button(optics.change, () => {
          if (!desk.checked || !desk.editable || Object.hasOwn(read().section("components"), name)) return;
          desk.edit(draft => {
            if (!Object.hasOwn(draft.section("components"), name)) draft.add(["components"], name, part.definition);
          }, { after: () => desk.open(`components/${name}`, "capex") });
        }, { class: "quiet", "aria-label": optics.changePart(name) }))));
  }

  /** What can be done with a record as a whole, in a menu beside its name. */
  const actions = (label, items) => items.length ? button("⋯", event => choose(event.currentTarget, label, items), { class: "actions", "aria-label": words.actions, "aria-haspopup": "menu" }) : "";

  /** The panel of a step. The drawing shows the network right after it. */
  function step(path) {
    const [, at] = path, recipe = read().value(["recipe"]), entry = Array.isArray(recipe) ? recipe[at] : null;
    if (!entry) return null;
    const spec = stepOf(entry), inner = [...path, spec.name], value = entry[spec.name] ?? {};
    const move = to => desk.edit(draft => draft.shift(["recipe"], at, to), { after: () => desk.follow({ kind: "record", address: `recipe/${to}` }) });
    const fabric = spec.name === "equipment" ? desk.fabricChoices() : null;
    const incomplete = fabric && fabric.checked < fabric.total, none = fabric?.current && !Object.keys(fabric.current).length;
    const showFabric = fabric && (incomplete || Object.keys(fabric.pairs).length > 0);
    const about = !fabric || fabric.variant === null ? [] : [...none ? [[text.optics.noneIn(fabric.variant), text.optics.noneInTip]] : fabric.current ? [[text.optics.from(fabric.variant), text.optics.fromTip]] : [], ...incomplete ? [[text.optics.checked(fabric.checked, fabric.total), text.optics.checkedTip]] : []];
    const specs = fieldsFor(spec, value).map(one => showFabric && one.name === "fabric_optics" ? { ...one, common: true } : one);
    const after = fabric ? { fabric_optics: element("div", {},
      about.length ? element("small", { class: "note", role: "status" }, ...about.flatMap(([said, more], i) => [i ? " · " : "", tip(element("span", {}, said), more)])) : "",
      prices(fabric) ?? "") } : {};
    return [actions(spec.label, [
      [words.yaml, () => desk.reveal(read().lineOf(read().pair(path).value.range[0]))],
      ...at > 0 ? [[words.earlier, () => move(at - 1)]] : [], ...at < recipe.length - 1 ? [[words.later, () => move(at + 1)]] : [],
      [words.remove, () => desk.edit(draft => draft.remove(path), { deleted: spec.label, after: () => desk.afterDeletion(at) })],
    ]), element("small", { class: "kind" }, words.step(at + 1)), tip(element("h3", {}, spec.label), spec.about),
      ...spec.fields.length && isMap(value) ? fields(specs, inner, value, { after }) : [whole(value, next => put(inner, next ?? {}))]];
  }

  /** The field at a path of the file, in the panel of a comparison. */
  function fieldAt(path) {
    const home = read().homes.find(one => one.every((step, i) => step === path[i])), at = home ? path.slice(home.length) : path, [section] = at;
    const { fieldsOf, inside } = desk.schema, named = section === "recipe" ? text.record.step(at[1] + 1) : at[section === "network" ? 2 : 1];
    const from = section === "recipe" ? 3 : section === "network" ? 3 : 2, record = read().value(at.slice(0, from));
    let specs = section === "recipe" ? fieldsFor(stepOf(read().value(at.slice(0, 2))), record) : kindOf(section === "network" ? at[1] : section) ? fieldsOf(kindOf(section === "network" ? at[1] : section), record) : [], spec = null;
    for (const step of at.slice(from)) { spec = specs.find(one => one.name === step) ?? null; specs = spec ? spec.inner ?? inside(spec) : []; }
    const plain = { name: String(at.at(-1)), types: ["any"], allowed: [], ...spec };
    return { at, spec: { ...plain, label: `${named}: ${spec?.label ?? text.words(plain.name)}` } };
  }
  const variedRow = Object.assign(path => { const { at, spec } = fieldAt(path); return row(spec, at, read().value(at)); }, { label: path => fieldAt(path).spec.label });

  /** The panel of the metrics: what is measured, and the settings that this needs. */
  function metrics() {
    const now = read().value(["study"]) ?? {};
    return [tip(element("h3", {}, text.outline.metrics), text.outline.tips.metrics), desk.compare.metrics(), ...now.metrics ? fields(studyFields, ["study"], now, { hide: ["vars", "metrics", "baseline"] }) : []];
  }

  /** The menu of a record. What goes with a deleted record is known only when the page has the whole model. */
  function menu(path, value) {
    const [section, name] = path, draft = read(), pair = draft.pair(path), view = desk.view;
    const direct = ["components", "blueprints", "vars", "rules", "units"].includes(section);
    const found = path.length > 1 && (direct || !desk.partial) ? removal(draft, view, [path], { direct }) : null;
    const label = !found ? words.remove : direct ? words.referenced(found.references) : deleteLabel(section, found);
    const close = () => desk.select(null);
    const drop = () => {
      if (!direct) return desk.forms.remove(name, draft, view, found, close);
      if (draft !== read()) return desk.say(text.moved);
      desk.edit(found.remove, { deleted: name, after: close });
    };
    return actions(String(path.at(-1)), [
      ...pair ? [[words.yaml, () => desk.reveal(draft.lineOf(pair.key?.range[0] ?? pair.value.range[0]))]] : [],
      ...path.length > 1 && section !== "rules" ? [[words.duplicate, () => {
        const next = free(name, new Set(Object.keys(draft.section(section))));
        desk.edit(one => one.put([section, next], value), { after: () => desk.select({ kind: "record", address: `${section}/${next}` }) });
      }]] : [],
      ...found ? [[label, drop]] : [],
    ]);
  }

  return {
    focusField,
    /** The panel of the record at an address, or null if the text has none. */
    panel(address) {
      if (address.startsWith("list/")) return list(address.slice("list/".length));
      if (shown !== address) { shown = address; chosen = new Map(); }
      const path = pathOf(address), [section] = path, kind = kindOf(section), draft = read();
      if (section === "recipe") return desk.schema ? step(path) : null;
      if (section === "study") return !desk.schema ? null : path.length > 1 ? desk.compare.panel(path[2], variedRow) : metrics();
      const value = draft.value(path) ?? (draft.pair(path) || section === "units" ? {} : null);
      if (value === null || !desk.schema) return null;
      const said = section === "questions" ? words.asks[value.type] ?? text.outline[section] : text.outline[section];
      const about = section === "questions" ? words.askTips[value.type] : text.outline.tips[section];
      const named = path.length > 1 && section !== "rules", head = named ? title(path, Object.keys(draft.section(section))) : element("h3", {}, section === "rules" ? words.rule(path[1] + 1) : said);
      const change = next => put(path, next), all = () => desk.schema.fieldsOf(kind, value);
      const inner = section === "vars" ? [row({ name: path[1], label: words.value, types: ["any"], allowed: [] }, path, value)]
        : section === "failures" && Array.isArray(value.modes) ? mix(path, value, { put, desk, names: namesFor, own })
        : section === "failures" && isMap(value) ? [...whatFails(value, change, { names: namesFor, desk, own: own(""), count: desk.checked ? Object.values(desk.view.selections.failures?.[path[1]] ?? {})[0] : undefined }), ...fields(all().map(one => ({ ...one, common: false })), path, value, { hide: ["nodes", "links", "physical", "domains", "match", "any", "modes", "weight_by"] })]
        : kind && isMap(value) && section !== "blueprints" ? fields(all(), path, value) : [whole(value, change)];
      return [menu(path, value), named ? tip(element("small", { class: "kind" }, said), about ?? "") : "", head, ...inner,
        value?.type === "loss_over_time" ? element("div", { class: "buttons" }, button(text.times.open, () => askTimes(desk))) : ""];
    },
  };
}
