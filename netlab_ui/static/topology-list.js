// The list beside a diagram (VIS-SPEC С4): the objects of one group, line or band. The owner supplies the reading of
// a page of objects; the list keeps the pages, the filter and the keyboard focus. Opening it never changes the
// geometry of the diagram, and a reply that arrives for another list, frame or filter is dropped.
import { refKey } from "./topology-objects.js";
import { element } from "./dom.js";

const pageSize = 32;
const stateText = { down: "Down", partial: "Down in one direction" };
const filters = { all: "All", affected: "With effects", down: "Down links" };

const action = (label, run, attributes = {}) => {
  const button = element("button", { class: "action", type: "button", ...attributes }, label);
  button.addEventListener("click", () => run(button));
  return button;
};

// A request is { id, title, note, sections: [{ label, wires, options }] } for objects the owner reads, or
// { id, title, note, rows: [{ label, note, request }] } for lines of the frame, each with a list of its own. Its `own`
// gives what can be done now with all of it, { label, run }, or null.
export function createTopologyList({ signal, read, onSelect, onOutside, onClose }) {
  const heading = element("h4", { tabindex: "-1" });
  const note = element("p", { class: "topology-list-note" });
  const close = action("×", () => shut(true), { "aria-label": "Close list" });
  const whole = action("", () => request.own().run());
  const choices = element("div", { class: "topology-switch", role: "group", "aria-label": "Objects in the list" });
  const body = element("div", { class: "topology-list-body" });
  const root = element("section", { class: "topology-list", "aria-label": "Diagram list", hidden: "" },
    element("div", { class: "topology-list-heading" }, heading, whole, close), note, choices, body);
  const buttons = new Map(Object.entries(filters).map(([id, label]) => [id, action(label, () => { filter = id; load(); })]));
  choices.append(...buttons.values());
  let request = null, filter = "all", reading, effects = false;

  root.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    shut(true);
  }, { signal });

  function shut(follow = false) {
    if (!request) return;
    const { id } = request, inside = root.contains(document.activeElement);
    reading?.abort();
    request = null;
    root.hidden = true;
    body.replaceChildren();
    onClose(id, follow || inside);
  }

  function objectRow(row) {
    const { ref, label, ends, state, in_frame: shown } = row;
    const name = ends && !label.includes(" ↔ ") ? `${label} · ${ends.join(" ↔ ")}` : label;
    const notes = [stateText[state], shown ? null : "Outside the diagram"].filter(Boolean).join(" · ");
    const button = shown ? element("button", { class: "object-link", type: "button", "data-ref": refKey(ref) }, name) : element("span", {}, name);
    if (shown) button.addEventListener("click", () => onSelect(ref, button));
    return element("li", { "data-in-frame": String(shown) }, button, notes ? element("small", {}, notes) : "",
      shown ? "" : action("Open neighborhood", control => onOutside(ref, control), { "aria-label": `Open neighborhood of ${name}` }));
  }

  // One section with its own pages; pages add up, so no row is lost while another is read.
  function section({ label, options, wires }) {
    const own = reading.signal;
    const status = element("p", { class: "topology-list-note", role: "status" });
    const list = element("ul", { "aria-label": label, tabindex: "-1" });
    const more = action("Show more", () => next(true), { "aria-label": `Show more: ${label}`, hidden: "" });
    const seen = new Set();
    let offset = 0;
    async function next(follow = false) {
      status.textContent = "Reading…";
      more.disabled = true;
      try {
        const page = await read({ ...options, ...(filter === "all" ? {} : { [filter]: true }), offset, limit: pageSize },
          AbortSignal.any([signal, own]));
        if (own.aborted) return;
        offset = page.offset + page.items.length;
        const rows = page.items.filter(({ ref }) => !seen.has(JSON.stringify(ref)));
        for (const { ref } of rows) seen.add(JSON.stringify(ref));
        const added = rows.map(objectRow);
        list.append(...added);
        status.textContent = `${offset} of ${page.total}`;
        more.textContent = "Show more";
        more.hidden = offset >= page.total;
        if (follow) (added[0]?.querySelector("button") ?? list).focus({ preventScroll: true });
      } catch (error) {
        if (own.aborted || signal.aborted) return;
        status.textContent = `Unable to read the list. ${error.message}`;
        more.textContent = "Try again";
        more.hidden = false;
      } finally {
        more.disabled = false;
      }
    }
    next();
    return element("section", { ...(wires ? { "data-kind": "wire" } : {}) }, element("h5", {}, label), status, list, more);
  }

  function sync() {
    const own = request?.own?.();
    whole.hidden = !own;
    if (!own) return;
    whole.textContent = own.label;
    whole.setAttribute("aria-label", `${own.label} ${request.title}`);
  }

  function load() {
    sync();
    reading?.abort();
    reading = new AbortController();
    choices.hidden = !effects || !request.sections;
    for (const [id, button] of buttons) button.setAttribute("aria-pressed", String(id === filter));
    if (request.rows) {
      body.replaceChildren(element("ul", { "aria-label": request.title }, ...request.rows.map(row => {
        const button = element("button", { class: "object-link", type: "button" }, row.label);
        button.addEventListener("click", () => open(row.request));
        return element("li", {}, button, row.note ? element("small", {}, row.note) : "");
      })));
      return;
    }
    // Only links are down as links; the nodes of a group are asked for every other filter.
    body.replaceChildren(...request.sections.filter(item => item.wires || filter !== "down").map(section));
  }

  function open(next) {
    if (request?.id !== next.id) filter = "all";
    request = next;
    heading.textContent = next.title;
    note.textContent = next.note ?? "";
    note.hidden = !next.note;
    root.hidden = false;
    load();
    heading.focus({ preventScroll: true });
    root.scrollIntoView({ block: "nearest" });
  }

  return {
    root, open, close: shut, sync,
    get id() { return request?.id ?? null; },
    // The effects of a case exist only with a case.
    setEffects(value) { effects = value; },
    // The same objects under another case or load scope are read again; the title and note may state new counts.
    refresh(next) {
      request = next;
      heading.textContent = next.title;
      note.textContent = next.note ?? "";
      note.hidden = !next.note;
      load();
    },
  };
}
