// One control for each kind of value of a model. A control shows a value and gives the new one to `set`, which gets
// undefined when a person has emptied the field, and says with a text why it cannot use what it got.
import { parseDocument } from "../../editor-deps.js";
import { element, input, select } from "../../frame/controls.js";
import { flow } from "../../editing/yaml.js";
import { entry } from "./entry.js";
import { amount, refusal, rounds, scaledAmount } from "./parts.js";
import { text } from "./text.js";

const words = text.record;
let lists = 0;

/** What a person typed as a value of YAML: a number, a list or a name. It is undefined if the page would round a number in it. */
export function loose(said) {
  const tree = parseDocument(said.trim());
  if (rounds(said)) return undefined;
  return tree.errors.length || /^[*&!|>%@`]/.test(said.trim()) ? said.trim() : tree.toJS() ?? undefined;
}

export const scalar = value => value !== null && typeof value !== "object";

/** The values of a list that a person typed, or null if fewer than two differ. A comma in quotes is part of its value. */
export function listed(said) {
  const parts = [...said.matchAll(/\s*("(?:\\.|[^"\\])*"|'(?:''|[^'])*'|[^,]*)\s*(?:,|$)/g)], all = parts.map(([, one]) => one.trim()).filter(Boolean).map(loose);
  return all.length > 1 && all.every(one => one !== undefined && scalar(one)) && new Set(all).size === all.length ? all : null;
}

/** The same list as text. A name has quotes where it would be read as something else without them. */
export const typed = values => values.map(one => typeof one !== "string" || /^['"]|,/.test(one) || loose(one) !== one ? flow(one) : one).join(", ");

/** The names of a list in brackets, or undefined if it is not a whole list of names in quotes. */
function quotedNames(said) {
  const tree = parseDocument(said), { items = [] } = tree.contents ?? {};
  return !tree.errors.length && items.length && items.every(one => /^QUOTE/.test(one.type)) ? tree.toJS() : undefined;
}

// A name or a pattern whose brackets are closed. A line that is all brackets is a pattern only if it has ranges, as [A-Z].
const closed = /^(?:\\.|[^[\]\\]|\[\^?\]?(?:\\.|[^\]\\])*\])+$/, ranges = /^\[\^?(?:[^\\\],]-[^\\\],])+\]$/;
const isName = said => closed.test(said) && !/^['"]|\[\s*['"]|^-(\s|$)/.test(said) && (!/^\[[^\]]*\]$/.test(said) || ranges.test(said));

/**
 * The names of a text with one on each line. It can also have lists as a file or a refusal writes them: names in quotes,
 * with brackets around them on the same line or on others. It is undefined if a part is neither a name nor such a list.
 */
function namesIn(said) {
  const rows = said.split("\n").map(one => one.trim()), found = [];
  for (let at = 0; at < rows.length; at += 1) {
    if (!rows[at] || isName(rows[at])) { if (rows[at]) found.push(rows[at]); continue; }
    let end = at, names = /^['"]/.test(rows[at]) ? quotedNames(`[${rows[at]}]`) : undefined;
    if (rows[at].startsWith("[")) for (; end < rows.length && !(names = quotedNames(rows.slice(at, end + 1).join("\n"))); end += 1);
    if (!names) return undefined;
    found.push(...names);
    at = end;
  }
  return found;
}

/** A field of several lines, with a name on each. The names of `spec` may have no commas if it says so. */
function lines(value, set, { comma }) {
  const alone = one => { const read = namesIn(one); return read?.length === 1 && read[0] === one; }, all = [value ?? []].flat().map(String);
  // One line with a variable is the whole list, so a list of one variable has quotes.
  const shown = all.map(one => alone(one) && !(Array.isArray(value) && all.length === 1 && one.startsWith("$")) ? one : JSON.stringify(one));
  const node = element("textarea", { rows: String(Math.min(14, Math.max(2, shown.length))), spellcheck: "false" }, shown.join("\n"));
  return entry(node, () => {
    const said = node.value.trim();
    if (!said) return set(undefined);
    if (/^\$.*$/.test(said)) return set(loose(said));
    const next = namesIn(said);
    if (!next) return words.needNames;
    return comma === false && next.some(one => one.includes(",")) ? words.needCodes : set(next);
  });
}

/** A field of one line. `read` gives undefined for what cannot be used, and then `bad` says why. */
export function line(value, set, { read = said => said.trim(), write = String, bad = words.needNumber, options = [], ...more } = {}) {
  const node = input({ value: value == null ? "" : write(value), ...more });
  entry(node, () => {
    const next = node.value.trim() ? read(node.value) : undefined;
    return next === undefined && node.value.trim() ? refusal(node.value, bad) : set(next);
  });
  if (!options.length) return node;
  const id = `options-${lists += 1}`;
  node.setAttribute("list", id);
  return element("span", { class: "with-list" }, node, element("datalist", { id }, ...options.slice(0, 400).map(one => element("option", { value: one }))));
}

/** A choice of [value, label]. A value that is not among them stays as it is written. */
export function choice(value, set, options, empty) {
  const known = options.findIndex(([one]) => one === value), other = value !== undefined && known < 0;
  const node = select([...empty === undefined ? [] : [["", empty]], ...other ? [["other", flow(value)]] : [], ...options.map(([, label], i) => [String(i), label])], other ? "other" : known < 0 ? "" : String(known));
  return entry(node, () => node.value === "other" ? null : set(node.value === "" ? undefined : options[Number(node.value)][0]));
}

/** Any value as YAML. */
export function raw(value, set) {
  const shown = value === undefined ? "" : pretty(value), node = element("textarea", { rows: String(Math.min(14, shown.split("\n").length)), spellcheck: "false" }, shown);
  return entry(node, () => {
    const tree = parseDocument(node.value);
    return tree.errors.length ? tree.errors[0].message.split("\n")[0] : rounds(node.value) ? text.needYaml : set(node.value.trim() ? tree.toJS() : undefined);
  });
}
function pretty(value, depth = 0) {
  const pad = "  ".repeat(depth), short = flow(value);
  if (!value || typeof value !== "object" || short.length + depth * 2 < 40) return short;
  const inner = one => { const said = pretty(one, depth + 1); return said.includes("\n") ? `\n${said}` : ` ${said}`; };
  if (Array.isArray(value)) return value.map(one => `${pad}-${inner(one)}`).join("\n");
  return Object.entries(value).map(([key, one]) => `${pad}${flow(key)}:${inner(one)}`).join("\n");
}

/** Some of the names, each with a box to mark. `names` are [name, label]. */
function several(value, set, names) {
  const chosen = new Set(value ?? []), labels = new Map(names), all = [...new Set([...labels.keys(), ...chosen])], label = one => labels.get(one) ?? one;
  return element("details", { class: "several" }, element("summary", { title: [...chosen].map(label).join("; ") }, chosen.size > 3 ? words.some(chosen.size, all.length) : [...chosen].map(label).join("; ") || words.unset),
    ...all.map(name => {
      const box = element("input", { type: "checkbox", checked: chosen.has(name) ? "" : null });
      box.addEventListener("change", () => { if (box.checked) chosen.add(name); else chosen.delete(name); set(all.filter(one => chosen.has(one))); });
      return element("label", { class: "mark-one" }, box, label(name));
    }));
}

/** A map from names to values, with a line for every name that the network has. */
function table(value, set, rows, cell, hint = () => "") {
  const all = [...new Set([...rows, ...Object.keys(value ?? {})])];
  let now = value ?? {};  // Two lines can change one after the other before they are drawn again.
  return element("table", { class: "pairs" }, ...all.map(name => {
    const node = cell(value?.[name], next => {
      now = Object.fromEntries(all.map(one => [one, one === name ? next : now[one]]).filter(([, one]) => one !== undefined));
      return set(Object.keys(now).length ? now : undefined);
    }, name);
    node.setAttribute("aria-label", name.replace("->", " → "));
    return element("tr", {}, element("th", { scope: "row" }, name.replace("->", " → "), hint(name)), element("td", {}, node));
  }));
}

const scaled = places => ({ read: said => scaledAmount(said, places), write: one => String(scaledAmount(String(one), -places)), inputmode: "decimal" });

/** One power for all data centres, and below it the power of each. */
function power(value, set, names) {
  const now = value ?? {}, all = names.length ? names : Object.keys(now), known = Object.values(now), same = all.every(one => now[one] === known[0]) ? known[0] : undefined;
  const each = line(same, one => one === undefined ? words.needNumber : set(Object.fromEntries(all.map(name => [name, one]))), { ...scaled(6), placeholder: known.length && same === undefined ? words.mixed : null });
  each.setAttribute("aria-label", words.everyDc);
  return element("div", { class: "stack" }, element("span", { class: "with-unit" }, each, element("span", {}, "MW")), all.length ? element("details", { class: "several" }, element("summary", {}, words.eachDc), table(value, set, all, (one, change) => line(one, change, scaled(6)))) : "");
}

const percents = { read: said => { const all = said.split(",").map(one => scaledAmount(one, -2)); return all.includes(undefined) ? undefined : all; }, write: all => all.map(one => scaledAmount(String(one), 2)).join(", ") };

const special = {
  shares: (value, set) => line(value, set, percents), level: (value, set) => line(value, set, scaled(-2)),
  metros: (value, set, names) => several(value, set, names), power, per_mega: (value, set) => line(value, set, scaled(-6)),
  file: (value, set, names) => choice(value, set, names.map(one => [one, one]), value === undefined ? words.choose : undefined),
  matrix: (value, set, names, spec) => choice(value, set, names.map(one => [one, one]), standard(spec)), design: (value, set, names, spec) => choice(value, set, names.map(one => [one, words.choices[one] ?? one]), standard(spec)),
  cards: (value, set, names) => table(value, set, names, (one, change) => line(one, change, { read: said => Number.isInteger(amount(said)) ? amount(said) : undefined, bad: words.needWhole, inputmode: "numeric" })),
};
/** The equipment of every role or pair of roles, with a choice for all visible rows when there are many. */
function equipment(value, set, { rows, choices, installed, current, variant, waits }, spec) {
  if (!rows.length && value === undefined) return element("small", {}, waits || variant ? "" : words.noneHere);
  const options = choices.map(each => [each, each]);
  const parts = table(value, set, rows, (one, change, pair) => choice(one, change, options,
    installed && one === undefined ? words.designed(installed[pair] ?? []) : words.unset), pair => {
    // What the row says is that of all variants. The one on the page is named where it differs from them.
    if (!current || !Object.keys(current).length || !Object.hasOwn(installed, pair)) return "";
    const names = Object.hasOwn(current, pair) ? current[pair] : [];
    if (names.length === installed[pair].length) return "";
    return element("small", { class: "variant-optic" }, names.length ? text.optics.inVariant(variant, names.join(", ")) : text.optics.otherVariants);
  });
  const between = spec.types[0] === "pairs";
  const every = between ? [...new Set([...rows, ...Object.keys(value ?? {})])] : rows;
  if (between ? every.length > 0 : every.length > 3) {
    const uses = new Set(every.map(pair => value?.[pair])), same = uses.size === 1;
    const all = choice(same ? uses.values().next().value : undefined, part => {
      const next = Object.fromEntries([...new Set([...every, ...Object.keys(value ?? {})])]
        .map(row => [row, every.includes(row) ? part : value[row]]).filter(([, one]) => one !== undefined));
      return set(Object.keys(next).length ? next : undefined);
    }, options, same ? installed ? words.designed([]) : words.unset : words.mixed);
    all.setAttribute("aria-label", words.all);
    parts.prepend(element("tr", { class: "all" }, element("th", { scope: "row" }, words.all), element("td", {}, all)));
  }
  parts.prepend(element("tr", { class: "head" }, element("th", { scope: "col" }, words.role),
    element("th", { scope: "col" }, spec.types[0] === "roles" ? words.platform : words.optic)));
  return parts;
}
for (const name of ["roles", "pairs", "inside"]) special[name] = equipment;

/** The word for a choice that the file names. */
export const readable = one => words.choices[one] ?? String(one)[0].toUpperCase() + String(one).slice(1).replaceAll("_", " ");
/** What NetLab-Model takes for a field that is not in the file, where it says so in words, or null where it can refuse the model without the field. */
export const without = spec => !spec.without || /refused|required/.test(spec.without) ? null
  : spec.without.replace(/\b[a-z]+(?:_[a-z]+)+\b/g, name => { const choice = words.choices[name]; return choice ? choice[0].toLowerCase() + choice.slice(1) : name; });
const plain = value => value === undefined || typeof value !== "object" || Array.isArray(value) && value.every(one => typeof one !== "object");
const standard = spec => spec.standard == null ? words.unset : words.standard(typeof spec.standard === "boolean" ? spec.standard ? words.yes : words.no : readable(spec.standard));

/** The control for a field of a record. `names` are what the field can name, if it names anything. */
export function control(spec, value, set, names = []) {
  const has = one => spec.types.includes(one), node = make();
  const box = node.matches("input, select, textarea") ? node : node.matches(".with-list") ? node.querySelector("input") : null;
  if (box) box.setAttribute("aria-label", spec.label); else node.setAttribute("aria-label", spec.label);
  return node;

  function make() {
    const own = special[spec.types[0]], listed = Array.isArray(value) || value === undefined;
    if (own && !(typeof value === "string" && value.startsWith("$") && spec.types[0] !== "design") && (spec.types[0] !== "metros" || listed)) return own(value, set, names, spec);
    if (!plain(value)) return raw(value, set);
    const variable = typeof value === "string" && value.startsWith("$");
    if (spec.types.length === 1 && !variable) {
      if (has("enum")) return choice(value, set, spec.allowed.map(one => [one, words.asks[one] ?? readable(one)]), spec.needed && value !== undefined ? undefined : standard(spec));
      if (has("flag")) return choice(value, set, [[true, words.yes], [false, words.no]], standard(spec));
    }
    if (has("reference") && names.length && names.length <= 200 && !variable && !Array.isArray(value)) return choice(value, set, names.map(one => [one, one]), standard(spec));
    if (has("reference") || has("selection")) {
      const read = said => said.includes(",") && !/^\s*[[{]/.test(said) ? said.split(",").map(one => one.trim()).filter(Boolean) : loose(said);
      return line(value, set, { read, write: one => [one].flat().join(", "), options: has("selection") ? ["**", ...names] : names });
    }
    if (has("number") || has("integer")) {
      const mixed = spec.types.length > 1 || variable;
      const read = said => {
        const number = amount(said);
        if (!Number.isNaN(number)) return has("number") || Number.isInteger(number) ? number : undefined;
        return mixed || said.trim().startsWith("$") ? loose(said) : undefined;
      };
      return line(value, set, { read, bad: has("number") ? words.needNumber : words.needWhole, placeholder: spec.standard ?? null, inputmode: mixed ? null : "decimal", options: [...spec.allowed, ...names], write: one => typeof one === "object" ? flow(one) : String(one) });
    }
    if (has("texts")) return lines(value, set, spec);
    if (["name", "text", "path", "share", "any", "Free", "file", "matrix", "design", "per_mega"].some(has)) return line(value, set, { read: loose, options: names, write: one => typeof one === "object" ? flow(one) : String(one) });
    return raw(value, set);
  }
}
