// The field above the drawing. On the map it finds places, nodes, cities and airports. Inside a place, and in a
// diagram, it adds a node.
import { button, element, input } from "../../frame/controls.js";
import { findPlaces } from "../../map/cities.js";
import { matching, objectsOf } from "./lists.js";
import { text } from "./text.js";

const plain = name => name.toLowerCase().replace(/-/g, " ");

export function createFinder(desk) {
  const box = input({ class: "find" }), listed = element("ul", { class: "found", hidden: "" }), add = button(text.add, addNode), node = element("div", { class: "finder" }, box, add, listed);
  let nodes = null, checked = false;  // Whether the field adds nodes, and whether its drawing matches the draft.

  function addNode() {
    const said = desk.forms.newNode(box.value, desk.map.level.at);
    box.setCustomValidity(said ?? "");
    if (said) box.reportValidity(); else box.value = "";
    box.focus();
  }

  function found(typed) {
    const query = plain(typed.trim()), fits = name => plain(name).startsWith(query), { view, map } = desk;
    if (!query) return [];
    const other = what => query.length > 1 ? matching(objectsOf(view, what), typed).slice(0, 3).map(one => [one.label, one.note, () => desk.find(one.object)]) : [];
    const near = [
      ...view.places.filter(one => fits(one.label ?? one.id)).slice(0, 5).map(one => [one.label ?? one.id, text.find.show, () => desk.find({ kind: "physical", address: one.id })]),
      ...map.index.nodes.filter(one => fits(one.id)).slice(0, 5).map(one => [one.id, [one.place, text.find.show].filter(Boolean).join(", "), () => desk.find({ kind: "node", address: one.id })]),
      ...desk.cities ? findPlaces(desk.cities, typed).map(one => [one.code ? text.find.airport(one.code, one.city, one.area) : text.find.city(one.name, one.area), text.add, () => {
        const spot = [one.lat, one.lon];
        map.look(spot);
        desk.forms.newPlace(spot, one);
      }]) : [],
    ].slice(0, 9), sets = [...new Set(view.demands.map(one => one.name.split("/")[0]))];
    return [...near, ...other("links"), ...sets.flatMap(set => other(`demands/${set}`).filter(([label]) => label)).slice(0, 3)];
  }

  function suggest() {
    box.setCustomValidity("");
    if (nodes || !desk.checked) return;
    const all = found(box.value);
    listed.hidden = !box.value.trim();
    listed.replaceChildren(...all.length ? all.map(([label, about, run]) => {
      const choice = button(label, () => { box.value = ""; listed.hidden = true; run(); });
      choice.append(element("small", {}, about));
      return element("li", {}, choice);
    }) : [element("li", { class: "note" }, text.find.nothing)]);
  }
  box.addEventListener("input", suggest);
  node.addEventListener("keydown", event => {
    const choices = [...listed.querySelectorAll("button")], here = choices.indexOf(document.activeElement);
    const run = { Enter: here < 0 && document.activeElement === box ? () => nodes ? addNode() : choices[0]?.click() : null, ArrowDown: () => choices[Math.min(choices.length - 1, here + 1)]?.focus(),
      ArrowUp: () => (choices[here - 1] ?? box).focus(), Escape: () => { box.value = ""; suggest(); box.focus(); } }[event.key];
    if (run) { event.preventDefault(); run(); }
  });

  return {
    node,
    /** Tells the field whether it adds nodes to the drawing. */
    adds(on) {
      if (on === nodes) return;
      nodes = on;
      add.hidden = !on;
      listed.hidden = true;
      box.value = "";
      const label = on ? text.find.node : text.find.place;
      box.placeholder = label;
      box.setAttribute("aria-label", label);
    },
    refresh() {
      if (checked === desk.checked) return;
      checked = desk.checked;
      if (checked) suggest();
      else {
        listed.hidden = true;
        listed.replaceChildren();
      }
    },
    focus: () => box.focus(),
  };
}
