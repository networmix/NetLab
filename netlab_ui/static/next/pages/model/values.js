// One control for each kind of value of a model. A control shows a value and gives the new one to `set`, which gets
// undefined when a person has emptied the field.
import { parseDocument } from "../../../editor-deps.js";
import { element, input, select } from "../../frame/controls.js";
import { flow } from "../../editing/yaml.js";
import { amount } from "./parts.js";
import { text } from "./text.js";

const words = text.record;
let lists = 0;

/** What a person typed as a value of YAML: a number, a list or a name. */
export function loose(said) {
  const tree = parseDocument(said.trim());
  return tree.errors.length || /^[*&!|>%@`]/.test(said.trim()) ? said.trim() : tree.toJS() ?? undefined;
}

/** A field of one line. `read` gives undefined for what cannot be used, and then `bad` says why. */
export function line(value, set, { read = said => said.trim(), write = String, bad = words.needNumber, options = [], ...more } = {}) {
  const node = input({ value: value == null ? "" : write(value), ...more });
  node.addEventListener("input", () => node.setCustomValidity(""));
  node.addEventListener("change", () => {
    const next = node.value.trim() ? read(node.value) : undefined;
    if (next === undefined && node.value.trim()) { node.setCustomValidity(bad); node.reportValidity(); } else set(next);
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
  node.addEventListener("change", () => { if (node.value !== "other") set(node.value === "" ? undefined : options[Number(node.value)][0]); });
  return node;
}

/** Any value as YAML. */
export function raw(value, set) {
  const shown = value === undefined ? "" : pretty(value), node = element("textarea", { rows: String(Math.min(14, shown.split("\n").length)), spellcheck: "false" }, shown);
  node.addEventListener("input", () => node.setCustomValidity(""));
  node.addEventListener("change", () => {
    const tree = parseDocument(node.value);
    if (tree.errors.length) { node.setCustomValidity(tree.errors[0].message.split("\n")[0]); node.reportValidity(); } else set(node.value.trim() ? tree.toJS() : undefined);
  });
  return node;
}
function pretty(value, depth = 0) {
  const pad = "  ".repeat(depth), short = flow(value);
  if (!value || typeof value !== "object" || short.length + depth * 2 < 40) return short;
  const inner = one => { const said = pretty(one, depth + 1); return said.includes("\n") ? `\n${said}` : ` ${said}`; };
  if (Array.isArray(value)) return value.map(one => `${pad}-${inner(one)}`).join("\n");
  return Object.entries(value).map(([key, one]) => `${pad}${flow(key)}:${inner(one)}`).join("\n");
}

const readable = one => words.choices[one] ?? String(one)[0].toUpperCase() + String(one).slice(1).replaceAll("_", " ");
const plain = value => value === undefined || typeof value !== "object" || Array.isArray(value) && value.every(one => typeof one !== "object");
const standard = spec => spec.standard == null ? words.unset : words.standard(typeof spec.standard === "boolean" ? spec.standard ? words.yes : words.no : readable(spec.standard));

/** The control for a field of a record. `names` are what the field can name, if it names anything. */
export function control(spec, value, set, names = []) {
  const has = one => spec.types.includes(one), node = make();
  const box = node.matches("input, select, textarea") ? node : node.querySelector("input");
  box.setAttribute("aria-label", spec.label);
  return node;

  function make() {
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
    if (["name", "text", "path", "share", "any", "Free"].some(has)) return line(value, set, { read: loose, options: names, write: one => typeof one === "object" ? flow(one) : String(one) });
    return raw(value, set);
  }
}
