// What can fail: a choice of elements of one kind, or a mix of several kinds with their shares.
import { button, element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { axisOf, valueIn, variableOf } from "../../editing/vary.js";
import { flow } from "../../editing/yaml.js";
import { amount } from "./parts.js";
import { choice, control, line, raw, typed } from "./values.js";
import { text } from "./text.js";

const words = text.fail, kinds = ["links", "nodes", "physical", "domains"], every = value => value === "*" || value === "**";
const row = (label, about, ...nodes) => element("div", { class: "prop plain" }, tip(element("span", { class: "name" }, label), about ?? ""), element("div", { class: "with-unit" }, ...nodes));
const labelled = (node, label) => { (node.matches("input, select, textarea") ? node : node.querySelector("input")).setAttribute("aria-label", label); return node; };
const isMap = value => value !== null && typeof value === "object" && !Array.isArray(value), bare = name => String(name).replace(/^attrs\./, "");
const some = all => all.length > 12 ? `${all.slice(0, 12).join(", ")} ${text.more(all.length - 12)}` : all.join(", ");

const kindOf = value => kinds.find(one => value[one] !== undefined) ?? "links";
/** The attribute that a condition is about and its values, or null for a condition that needs more words. */
function attributeOf(match) {
  const [[key, test] = [], ...others] = isMap(match) ? Object.entries(match) : [];
  return key?.startsWith("attrs.") && !others.length && [test].flat().every(one => one !== null && typeof one !== "object") ? [bare(key), [test].flat()] : null;
}

/**
 * What can fail in a few words, as the outline and the settings show it. `read` gives the value of a field that a variable
 * stands for. `split` tells that a step splits the links between sites into wires, and then a name says which of them it means.
 */
export function failName(value, { read = one => one, split = false } = {}) {
  const now = read(value), again = one => failName(one, { read, split });
  if (typeof now === "string") return now;
  if (Array.isArray(now)) return now.length ? now.map(again).join(" + ") : words.nothing;
  if (!isMap(now)) return "";
  if (Array.isArray(now.modes)) return words.count(now.modes.length);
  const kind = kinds.find(one => now[one] !== undefined);
  if (!kind) return "";
  const named = read(now[kind]), match = read(now.match), attribute = attributeOf(match), any = read(now.any), chance = read(now.probability), by = read(now.weight_by);
  const pieces = kind === "physical" && attribute?.[0] === "kind" && attribute[1].join() === "segment";
  const what = pieces ? words.pieces : kind !== "links" ? words.kinds[kind] : named === "*" ? words.wholes : split ? words.wires : words.kinds.links;
  const which = [
    ...every(named) ? [] : [some([named].flat().map(one => typeof one === "object" ? words.condition.toLowerCase() : String(one)))],
    ...match === undefined || pieces ? [] : [attribute ? some(attribute[1].map(one => typed([one]))) : isMap(match) ? words.where(Object.keys(match).map(bare).join(", ")) : words.condition.toLowerCase()],
  ].join("; ");
  const many = any === "all" ? words.together(what.toLowerCase()) : any === undefined ? what.toLowerCase() : words.times(any, what.toLowerCase());
  const how = typeof chance === "number" ? words.chanceOf(Number((chance * 100).toPrecision(12))) : chance === undefined ? "" : words.uptime;
  return [`${many}${which ? `: ${which}` : ""}`, how, by === undefined ? "" : words.weight(bare(by)).toLowerCase()].filter(Boolean).join(", ");
}

/** The name of what can fail in a file. A value that differs between the runs has the number of its variants. */
export function nameIn(draft, value) {
  const read = one => {
    const variable = variableOf(one), axis = variable && axisOf(draft, variable);
    return axis ? axis.options ? text.vary.variants(axis.options.length) : axis.list.join(" / ") : variable ? draft.value(["vars", variable]) ?? one : one;
  };
  return failName(value, { read, split: (draft.value(["recipe"]) ?? []).some?.(one => one?.wiring) ?? false });
}

/**
 * The controls for one choice of elements. `set` gets the whole new value. `count` is the number of elements that NetLab
 * found for it, if that is known. `here` is false for a variant that is not on the page, whose elements are unknown.
 * `own` holds what a person has just chosen in these controls: a condition to write by hand, the first value of an
 * attribute with the text that it made, because the next click on another value replaces it, and beside names an attribute
 * whose value is still to be chosen. Any value could leave none of the named elements, so the page chooses none.
 */
export function whatFails(value, set, { names, desk, count, here = true, own }) {
  const kind = kindOf(value), isNamed = one => one !== undefined && !every(one), named = isNamed(value[kind]), known = here ? desk.view.attributes[kind] ?? {} : {};
  // Only the values that NetLab lists can be chosen by a click. The others are written as a condition.
  const found = attributeOf(value.match), listed = found && Object.hasOwn(known, found[0]) && !found[1].some(one => String(one).startsWith("$")), written = listed && own.byHand !== JSON.stringify(value.match) ? found : null, open = named && Object.hasOwn(known, own.open ?? "") ? own.open : null, attribute = open ? [open, []] : written;
  const way = attribute ? `by ${attribute[0]}` : value.match !== undefined ? "condition" : named ? "named" : "all";
  // Two controls can change one after the other before they are drawn again.
  let now = value;
  const put = next => { now = next; return set(next); }, change = facts => put(Object.fromEntries(Object.entries({ ...now, ...facts }).filter(([, one]) => one !== undefined)));
  const what = choice(kind, next => { own.open = null; return put({ [next]: "**", any: now.any ?? 1 }); }, kinds.map(one => [one, words.kinds[one]]));
  // A link between sites holds its wires. `*` takes such a link whole, and `**` takes each wire by itself.
  const split = kind === "links" && (value.links === "*" || desk.view.links.some(one => one.id.includes("/"))), whole = () => now[kindOf(now)] === "*" ? "*" : "**";
  const useful = Object.entries(known).filter(([name, values]) => !["name", "data_source"].includes(name) && (values.length > 1 || kind === "physical")).map(([name]) => name);
  function pick(next) {
    const chosen = kindOf(now);
    own.byHand = own.first = own.open = null;
    if (next === "all") return change({ [chosen]: whole(), match: undefined });
    if (next === "named") return change({ [chosen]: isNamed(now[chosen]) ? now[chosen] : names({ name: chosen }).slice(0, 1), match: undefined });
    if (next === "condition") {
      const match = now.match ?? { "attrs.name": "" };
      own.byHand = JSON.stringify(match);
      return change({ match });
    }
    const name = next.slice(3);
    if (isNamed(now[chosen])) {
      if (name !== attributeOf(now.match)?.[0]) own.open = name;
      return undefined;
    }
    const [[first]] = known[name], said = change({ [chosen]: now[chosen] ?? "**", match: { [`attrs.${name}`]: first } });
    own.first = { value: first, text: desk.source.draft.text };
    return said;
  }
  const which = choice(way, next => {
    const { text: before } = desk.source.draft, said = pick(next);
    // Where the text stays as it is, only the panel changes.
    if (desk.source.draft.text === before) desk.repaint();
    return said;
  }, [["all", words.all], ...[...new Set([...useful, ...[attribute, written].filter(Boolean).map(([name]) => name)])].map(name => [`by ${name}`, words.by(name)]), ["named", words.named], ["condition", words.condition]]);

  /** The values of the attribute, each with the number of elements that have it. NetLab counts them among all elements, so there is none for a narrower choice. */
  function chips() {
    const [name, chosen] = attribute, values = known[name], counted = desk.checked && value[kind] === "**", all = [...values, ...chosen.filter(one => !values.some(([each]) => each === one)).map(one => [one])];
    return element("div", { class: "chips", role: "group", "aria-label": words.by(name) }, ...all.map(([one, n]) => {
      const chip = button(typed([one]), () => {
        const { first } = own, only = first?.text === desk.source.draft.text && chosen.length === 1 && chosen[0] === first.value && one !== first.value, next = only ? [one] : all.map(([each]) => each).filter(each => each === one ? !chosen.includes(one) : chosen.includes(each));
        own.first = own.open = null;
        if (next.length) change({ match: { [`attrs.${name}`]: next.length === 1 ? next[0] : next } });
      }, { class: "chip", "aria-pressed": String(chosen.includes(one)) });
      if (counted && n !== undefined) chip.append(element("small", {}, n.toLocaleString("en-US")));
      return words.about[one] ? tip(chip, words.about[one]) : chip;
    }));
  }
  const spec = { name: kind, label: words.named, types: ["selection"], allowed: [] }, namesOf = () => control(spec, value[kind], next => change({ [kind]: next ?? "**" }), names({ name: kind }));
  const total = count === undefined ? "" : element("small", { class: "found-count" }, text.elements[kind](count)), limits = named && way !== "named" ? row(words.named, words.tips.named, namesOf()) : null, numbers = { links: ["capacity"], physical: ["length"] }[kind] ?? [];
  const chance = choice(value.weight_by, next => change({ weight_by: next }), [...new Set([...numbers, ...value.weight_by ? [value.weight_by] : []])].map(one => [one, words.weight(bare(one))]), words.equal);
  limits?.append(total);
  return [
    element("div", { class: "prop wide" }, tip(element("span", { class: "name" }, words.what), words.tips.what), element("div", { class: "pair-of" }, labelled(what, words.what), labelled(which, words.which)),
      attribute ? chips() : way === "named" ? namesOf() : way === "condition" ? labelled(raw(value.match, next => { own.byHand = JSON.stringify(next); return change({ match: next }); }), words.condition) : "",
      open ? element("p", { class: "note" }, tip(element("span", {}, words.choose), words.chooseTip(value.match && flow(value.match)))) : "", limits ? "" : total),
    limits ?? "",
    split && !named ? row(words.unit, words.tips.unit, labelled(choice(whole(), next => change({ links: next }), [["**", words.wire], ["*", words.bundle]]), words.unit)) : "",
    value.probability === undefined ? row(words.many, words.tips.many, labelled(line(value.any, next => change({ any: next }), {
      read: said => { const n = amount(said); return said.trim() === "all" ? "all" : Number.isInteger(n) && n > 0 ? n : said.trim().startsWith("$") ? said.trim() : undefined; }, bad: words.needMany, options: ["1", "2", "3", "all"],
    }), words.many)) : "",
    value.probability === undefined && typeof value.any === "number" ? row(words.chance, words.tips.chance, labelled(chance, words.chance)) : "",
  ];
}

/** What fails in one variant, which can be nothing. */
function orNothing(failures, set, more, option) {
  const some = Array.isArray(failures) && failures.length > 0, box = element("input", { type: "checkbox", checked: some ? null : "", "aria-label": `${words.nothing}, ${option}` });
  box.addEventListener("change", () => set(box.checked ? [] : [{ links: "**", any: 1 }]));
  return element("div", {}, element("label", { class: "mark-one" }, box, words.nothing), ...some ? choices(failures, set, more) : []);
}
/** The controls for a list of choices: those of its only one, or its text. */
const choices = (failures, set, more) => Array.isArray(failures) && failures.length === 1 && isMap(failures[0]) ? whatFails(failures[0], next => set([next]), more) : [labelled(raw(failures, next => set(next ?? [])), words.what)];

/** The name of a kind of failure in a table: what each variant takes, where the variants differ. */
function kindName(draft, value) {
  const variable = variableOf(value), axis = variable && axisOf(draft, variable), names = axis?.options ? [...new Set(axis.options.map(one => nameIn(draft, valueIn(draft, axis, one, variable))))] : [];
  return names.length && names.length < 4 ? names.join(" / ") : nameIn(draft, value);
}

/**
 * The table of a mix: the share of each kind of failure and what fails, and below the open row the controls for its
 * elements. One row is open at a time. `own(name)` holds what was just chosen in one of its fields, and which row is open.
 */
export function mix(path, { modes }, { put, desk, names, own }) {
  const name = path.slice(1).join("/"), shares = desk.checked ? desk.view.modeShares.get(name) : null, counts = desk.checked ? desk.view.selections.failures?.[name]?.modes : null, table = own("table");

  /** Leads back to a value that the model does not take, which stays in sight until the person has changed it or taken it back. A row that goes away takes its own along. */
  function held(node, gone) {
    const refused = [...node.closest(".mix").querySelectorAll("input, select, textarea")].find(one => !one.validity.valid && !gone?.contains(one));
    refused?.focus();
    return refused !== undefined;
  }

  function controls(failures, i, label) {
    const at = [...path, "modes", i], what = [...at, "failures"], more = { names, desk, own: own(`${i}`), count: counts?.[i]?.length === 1 ? counts[i][0] : undefined };
    // The numbers are those of the variant on the page.
    const each = desk.compare.varied(failures, (now, set, option) => orNothing(now, set, { ...more, own: own(`${i}/${option}`), ...desk.compare.shows(failures, option) ? {} : { here: false, count: undefined } }, option)), items = desk.compare.items(what, failures, words.what);
    return element("div", { class: "mode-fields" }, ...each ? [each] : choices(failures, next => put(what, next), more),
      element("div", { class: "buttons" }, items.length ? button(items[0][0], event => { if (!held(event.currentTarget)) items[0][1](); }) : "",
        modes.length > 1 ? button(words.remove, event => {
          const gone = event.currentTarget.closest(".mode");
          if (held(gone, gone)) return;
          table.open = null;
          desk.edit(draft => draft.remove(at), { deleted: label, after: () => desk.follow({ kind: "record", address: path.join("/") }, gone) });
        }, { class: "danger" }) : ""));
  }

  return [element("div", { class: "mix" },
    element("div", { class: "mix-head" }, tip(element("span", {}, words.share), words.tips.share), element("span", {}, words.what)),
    ...modes.map(({ weight, failures }, i) => {
      const at = [...path, "modes", i], label = kindName(desk.source.draft, failures), open = table.open === i;
      const share = line(weight, next => next === undefined ? words.needShare : put([...at, "weight"], next), { read: said => { const n = amount(said); return n >= 0 ? n : undefined; }, bad: words.needShare, inputmode: "decimal" });
      const opener = button(label, () => {
        if (held(opener)) return;
        table.open = open ? null : i;
        desk.repaint();
      }, { class: "mode-name", "aria-expanded": String(open) });
      return element("div", { class: `mode${desk.problems(at).length ? " bad" : ""}`, role: "group", "aria-label": label, "data-record": at.join("/") },
        element("span", { class: "with-unit" }, labelled(share, `${words.share}: ${label}`), shares?.length === modes.length ? element("small", {}, new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 }).format(shares[i].approx)) : ""),
        opener, open ? controls(failures, i, label) : "");
    }),
    button(`+ ${words.add}`, event => {
      if (held(event.currentTarget)) return;
      table.open = modes.length;
      desk.edit(draft => draft.insert([...path, "modes"], modes.length, { weight: 10, failures: [{ links: "**", any: 1 }] }), { after: () => desk.repaint() });
    }, { class: "quiet" }))];
}
