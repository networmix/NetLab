// The dialog that makes a model of a pasted list of links. NetLab reads the list, and the dialog says what it has found.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { listed, modelText } from "../../editing/list.js";
import { amount, chosenUnit, unitOf } from "./parts.js";
import { emptyAnswer, modelView } from "../../editing/view.js";
import { Draft } from "../../editing/draft.js";
import { text } from "./text.js";

const words = text.paste, blank = modelView(emptyAnswer(), new Draft(""));
const example = new URL("arpanet.txt", import.meta.url);

export function pasteList(desk) {
  const box = element("textarea", { rows: "9", spellcheck: "false", placeholder: words.sample }), said = element("p", { role: "status" });
  const capacity = input({ size: 8, inputmode: "decimal" }), unit = unitOf(blank, "rate"), stated = element("span", { hidden: "" }), near = input({ value: "30", size: 5, inputmode: "numeric" });
  const capacityField = field(words.capacity, capacity, null, element("span", {}, unit, stated)), nearField = field(words.near, near, null, "km");
  let read = null, turn = 0, timer = null;
  const options = () => ({ cities: desk.cities?.cities ?? [] }), within = () => near.value.trim() ? amount(near.value) : 0;

  function describe() {
    const found = read && listed(read, options());
    if (!found) return;
    capacityField.hidden = !found.without.capacity;
    nearField.hidden = !found.places.length;
    // A list with some capacities of its own has a unit already.
    const own = found.without.capacity < found.links;
    unit.hidden = own;
    stated.hidden = !own;
    stated.textContent = read.document.units.rate;
    said.className = "note";
    said.textContent = text.list([...[[found.nodes, "node"], [found.links, "link"], [found.places.length, "place"]].filter(([n]) => n).map(([n, one]) => words.count(n, one)), ...found.places.length && found.without.coordinates ? [words.unplaced(found.without.coordinates)] : []]);
  }

  /** Reads what is in the box now. An answer about an older list is of no use. */
  async function readList() {
    const mine = turn += 1, list = box.value, km = within();
    clearTimeout(timer);
    read = null;
    said.textContent = "";
    if (!list.trim()) { capacityField.hidden = nearField.hidden = true; return null; }
    if (!(km >= 0)) return null;
    try {
      const answer = await desk.app.request("/import-list", { text: list, near_km: km });
      if (mine !== turn) return null;
      read = answer;
    } catch (error) {
      if (mine !== turn) return null;
      said.className = "problem";
      said.textContent = error.message;
    }
    describe();
    return read;
  }

  const sample = button(words.example, async () => {
    const answer = await fetch(example);
    box.value = await answer.text();
    capacity.value = "50";
    unit.value = "kb/s";
    await readList();
  });
  const body = form("paste", [field(words.label, box), sample, capacityField, nearField, said], desk.source.text.trim() ? words.replace : words.create, [button(text.cancel, () => sheet.close())], async () => {
    if (box.value.trim() && !(within() >= 0)) return words.needNear;
    const found = read ?? await readList();
    if (!found) return box.value.trim() ? null : words.need;
    const { without, links } = listed(found, options()), rate = amount(capacity.value);
    if (without.capacity && !(rate > 0)) return words.needCapacity;
    desk.write(modelText(found, { ...options(), capacity: rate, unit: without.capacity === links ? chosenUnit(unit) : undefined }));
    sheet.close();
    return null;
  });
  for (const one of [box, near]) one.addEventListener("input", () => { clearTimeout(timer); read = null; turn += 1; timer = setTimeout(readList, 250); });
  capacityField.hidden = nearField.hidden = true;
  const sheet = dialog(words.title, body, { onClose: () => { turn += 1; clearTimeout(timer); } });
  box.focus();
}
