// What can fail: a choice of elements of one kind, or a mix of several kinds with their shares.
import { button, element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { amount } from "./parts.js";
import { choice, control, line, raw } from "./values.js";
import { text } from "./text.js";

const words = text.fail, kinds = ["links", "nodes", "physical", "domains"], every = value => value === "*" || value === "**";
const row = (label, about, ...nodes) => element("div", { class: "prop" }, tip(element("span", { class: "name" }, label), about ?? ""), element("div", { class: "with-unit" }, ...nodes));
const labelled = (node, label) => { (node.matches("input, select, textarea") ? node : node.querySelector("input")).setAttribute("aria-label", label); return node; };

/** The controls for one choice of elements. `set` gets the whole new value. */
export function whatFails(value, set, { names }) {
  const kind = kinds.find(one => value[one] !== undefined) ?? "links", way = value.match !== undefined ? "condition" : value[kind] === undefined || every(value[kind]) ? "all" : "named";
  const change = facts => set(Object.fromEntries(Object.entries({ ...value, ...facts }).filter(([, one]) => one !== undefined)));
  const what = choice(kind, next => { const { any } = value; set({ [next]: "**", any: any ?? 1 }); }, kinds.map(one => [one, words.kinds[one]]));
  const which = choice(way, next => change({
    all: { [kind]: "**", match: undefined }, named: { [kind]: names({ name: kind }).slice(0, 1), match: undefined }, condition: { match: { "attrs.name": "" } },
  }[next]), [["all", words.all], ["named", words.named], ["condition", words.condition]]);
  const spec = { name: kind, label: words.named, types: ["selection"], allowed: [] };
  return [
    row(words.what, words.tips.what, labelled(what, words.what)), row(words.which, null, labelled(which, words.which)),
    way === "named" ? row(words.named, null, control(spec, value[kind], next => change({ [kind]: next ?? "**" }), names({ name: kind }))) : "",
    way === "condition" ? row(words.condition, words.tips.condition, labelled(raw(value.match, next => change({ match: next })), words.condition)) : "",
    value.probability === undefined ? row(words.many, words.tips.many, labelled(line(value.any, next => change({ any: next }), {
      read: said => { const n = amount(said); return said.trim() === "all" ? "all" : Number.isInteger(n) && n > 0 ? n : said.trim().startsWith("$") ? said.trim() : undefined; }, bad: words.needMany, options: ["1", "2", "3", "all"],
    }), words.many)) : "",
  ];
}

/** What fails in one variant, which can be nothing. */
function orNothing(failures, set, names, option) {
  const some = Array.isArray(failures) && failures.length > 0, box = element("input", { type: "checkbox", checked: some ? null : "", "aria-label": `${words.nothing}, ${option}` });
  box.addEventListener("change", () => set(box.checked ? [] : [{ links: "**", any: 1 }]));
  return element("div", {}, element("label", { class: "mark-one" }, box, words.nothing), ...some ? choices(failures, set, names) : []);
}
/** The controls for a list of choices: those of its only one, or its text. */
const choices = (failures, set, names) => Array.isArray(failures) && failures.length === 1 && typeof failures[0] === "object" ? whatFails(failures[0], next => set([next]), { names }) : [labelled(raw(failures, next => set(next ?? [])), words.what)];

/** The controls for a mix: each kind of failure has a share and its own elements. */
export function mix(path, { modes }, { put, desk, names }) {
  const shares = desk.checked ? desk.view.modeShares.get(path.slice(1).join("/")) : null;
  return [
    ...modes.map(({ weight, failures }, i) => {
      const at = [...path, "modes", i], what = [...at, "failures"], each = desk.compare.varied(failures, (now, set, option) => orNothing(now, set, names, option)), items = desk.compare.items(what, failures, words.what);
      const share = line(weight, next => put([...at, "weight"], next ?? 0), { read: said => { const n = amount(said); return n >= 0 ? n : undefined; }, bad: words.needShare, inputmode: "decimal" });
      return element("fieldset", {}, element("legend", {}, words.mode(i + 1)),
        row(words.share, words.tips.share, labelled(share, words.share), shares?.length === modes.length ? element("span", {}, new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 }).format(shares[i].approx)) : ""),
        ...each ? [each] : choices(failures, next => put(what, next), names),
        element("div", { class: "buttons" }, items.length ? button(items[0][0], items[0][1], { class: "quiet" }) : "",
          modes.length > 1 ? button(words.remove, () => desk.edit(draft => draft.remove(at)), { class: "danger" }) : ""));
    }),
    button(words.add, () => desk.edit(draft => draft.insert([...path, "modes"], modes.length, { weight: 10, failures: [{ links: "**", any: 1 }] }))),
  ];
}
