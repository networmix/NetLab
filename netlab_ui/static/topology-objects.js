import { element, exactText } from "./dom.js";

export function objectKey(kind, ...parts) {
  return JSON.stringify([kind, ...parts]);
}

export function refKey(ref) {
  return ref.kind === "wire" ? objectKey(ref.kind, ...ref.id) : objectKey(ref.kind, ref.id);
}

export function keyRef(key) {
  const [kind, ...id] = JSON.parse(key);
  return { kind, id: kind === "wire" ? id : id[0] };
}

// The address of a generated link repeats its ends in escaped form. Its last segment is enough beside them.
export function linkName(address) {
  return address.includes("%") ? address.slice(address.lastIndexOf("/") + 1) : address;
}

// Full name for an answer or a pinned row, even when the drawing uses a shorter, unique caption.
export function lineName(object) {
  if (object?.kind === "Physical" && object.value.ends) return `${object.label} · ${object.value.ends.join(" ↔ ")}`;
  if (object?.kind !== "Link") return null;
  const { identity: [name, a, b], directions } = object.value;
  if (directions.length !== 1) return `${linkName(name)} · ${a} ↔ ${b}`;
  const [, from, to] = directions[0].identity;
  return `${linkName(name)} · ${from} → ${to}`;
}

export function scopeName({ kind, address }) {
  return `${kind} / ${address}`;
}

export function missingReading(loads) {
  if (loads?.status !== "observed") return "";
  return loads.value === null ? "Choose a load scope under Link loads to read this direction."
    : `Load in ${scopeName(loads.scope)} not received in this reply.`;
}

export function matchesObject(item, query) {
  return `${item.kind} ${item.label} ${(item.value.identity ?? item.value.ends)?.join(" ") ?? ""}`.toLowerCase().includes(query);
}

const nodeEffects = ["down", "drop", "hard_drain", "soft_drain"];

// The tooltip and the pinned rows describe the same frame. Physical routes have no
// measured direction of their own, even when they carry a loaded logical link.
function describe(frame, item) {
  const { kind, value } = item, { topology, loads } = frame.source;
  const effects = topology.effects;
  if (kind === "Link") {
    const directions = value.directions.map(({ identity, capacity, effects }) => {
      const [, from, to] = identity;
      const reading = loads?.value?.find(row => row.direction.every((part, i) => part === identity[i]));
      const state = effects?.length ? effects.join(", ").replaceAll("_", " ") : "";
      const load = reading ? `${exactText(reading.amount)} · ${scopeName(reading.utilization.scope)}` : missingReading(loads) || "No load data";
      return [`${from} → ${to}`, state, load, `Capacity ${exactText(capacity)}`].filter(Boolean).join(" · ");
    });
    const losses = (value.circuit_loss ?? []).map(({ carrier, circuits }) => `Circuits down · ${carrier} · ${circuits}`);
    return [value.state ?? "No case data", ...losses, ...directions].join("\n");
  }
  const state = [];
  if (effects && kind === "Physical") state.push(effects.physical_down.includes(value.address) ? "Down" : "Up");
  if (effects && kind === "Node") {
    for (const effect of nodeEffects) {
      if (effects[effect].nodes.includes(value.address)) state.push(effect.replaceAll("_", " "));
    }
    if (!state.length) state.push("Up");
  }
  return [value.role, ...state, !effects && "No case data", "No load data"].filter(Boolean).join(" · ");
}

export function createInspection(owner, signal, select, highlight) {
  const rows = element("ol", { class: "topology-pins", "aria-label": "Pinned objects", hidden: "" });
  const tip = element("div", { class: "topology-tip", role: "tooltip", hidden: "" });
  const pins = new Map();
  let frame, selected, dismissed, current;
  const name = item => lineName(item) ?? item.label;
  const height = new ResizeObserver(() => {
    if (rows.children.length > 3) {
      rows.style.maxHeight = `${[...rows.children].slice(0, 3).reduce((h, row) => h + row.getBoundingClientRect().height, 2)}px`;
    }
  });
  signal.addEventListener("abort", () => height.disconnect(), { once: true });

  function details(item) {
    return item ? describe(frame, item) : frame.mode === "neighborhood" ? "Outside this frame" : "Absent from this view";
  }

  // Print the entire frame, including objects folded into a group. Keep the
  // interactive rows intact so closing print preview preserves their scroll.
  const paper = element("section", { class: "topology-print" });
  window.addEventListener("beforeprint", () => {
    const root = rows.parentElement;
    if (!frame || !root?.getClientRects().length) return;
    const ids = new Set([...rows.children].map(row => row.dataset.ref));
    const effects = frame.source.topology.effects;
    if (effects) {
      for (const id of effects.physical_down) ids.add(objectKey("physical", id));
      for (const effect of nodeEffects) for (const id of effects[effect].nodes) ids.add(objectKey("node", id));
      for (const edge of frame.graph.logical.edges) if (edge.affected) ids.add(edge.id);
    }
    const list = element("ul");
    for (const id of ids) {
      const item = frame.index.objects.get(id);
      list.append(element("li", { "data-ref": id },
        element("strong", {}, item ? name(item) : pins.get(id)), element("div", {}, details(item))));
    }
    if (ids.size) paper.replaceChildren(element("h3", {}, "Selected, pinned and affected objects in this view"), list);
    for (const canvas of root.querySelectorAll(".topology-canvas")) {
      if (canvas.clientWidth) canvas.setAttribute("viewBox", `0 0 ${canvas.clientWidth} ${canvas.clientHeight}`);
    }
    root.append(paper);
  }, { signal });
  window.addEventListener("afterprint", () => {
    for (const canvas of owner.querySelectorAll(".topology-canvas[viewBox]")) canvas.removeAttribute("viewBox");
    paper.remove();
    paper.replaceChildren();
  }, { signal });

  function render() {
    const focused = rows.contains(document.activeElement);
    height.disconnect();
    const active = frame.index.objects.get(selected);
    const entries = new Map();
    // An initial selection (for example a physical failure) also needs its full
    // name when tight. It leaves no pin behind unless the person chooses it.
    if (active && selected !== dismissed && (pins.has(selected) || lineName(active))) entries.set(selected, name(active));
    for (const [id, label] of [...pins].reverse()) entries.set(id, label);
    rows.hidden = !entries.size;
    if (entries.size <= 3) rows.style.removeProperty("max-height");
    rows.replaceChildren(...Array.from(entries, ([id, label]) => {
      const item = frame.index.objects.get(id);
      const outside = !item && frame.mode === "neighborhood";
      const text = item ? name(item) : label;
      const show = element("button", { type: "button", class: "object-link", "data-ref": id,
        disabled: !item && !outside ? "" : null, "aria-label": `Show ${text}` },
        element("span", { class: id === selected ? "topology-choice" : null, "data-ref": id }, text));
      show.addEventListener("click", () => select(keyRef(id), show, outside));
      const remove = element("button", { type: "button", class: "action", "aria-label": `Remove ${text}` }, "×");
      remove.addEventListener("click", () => {
        const next = remove.parentNode.nextElementSibling ?? remove.parentNode.previousElementSibling;
        if (selected === id) dismissed = id;
        pins.delete(id);
        hide();
        height.unobserve(remove.parentNode);
        remove.parentNode.remove();
        rows.hidden = !rows.childElementCount;
        if (rows.childElementCount <= 3) rows.style.removeProperty("max-height");
        else height.observe(rows.children[2]);
        (next?.querySelector(".action") ?? owner.querySelector(".topology-reveal:not(:disabled), .topology-canvas:not([hidden])"))?.focus();
      });
      return element("li", { "data-ref": id }, element("div", {}, show, element("div", {}, details(item))), remove);
    }));
    if (focused) rows.querySelector(".object-link:not(:disabled)")?.focus({ preventScroll: true });
    rows.scrollTop = 0;
    if (rows.children.length > 3) for (const row of [...rows.children].slice(0, 3)) height.observe(row);
  }

  function hide() {
    if (!current) return;
    if (current.dataset.objectId) current.removeAttribute("aria-description");
    current = null;
    tip.hidden = true;
    tip.textContent = "";
    owner.removeAttribute("data-inspecting");
    for (const el of owner.querySelectorAll("[data-inspected]")) el.removeAttribute("data-inspected");
  }

  function inspect(event) {
    const target = event.target.closest("[data-object-id], [data-ref], [data-unplaced]");
    if (!target || target === current || !frame) return;
    hide();
    const id = target.dataset.objectId ?? target.dataset.ref ?? target.dataset.unplaced;
    const item = frame.index.objects.get(id);
    if (!item) return;
    current = target;
    owner.toggleAttribute("data-inspecting", true);
    const key = CSS.escape(id);
    for (const el of owner.querySelectorAll(`[data-object-id="${key}"], [data-ref="${key}"], [data-unplaced="${key}"]`)) {
      el.toggleAttribute("data-inspected", true);
    }
    highlight(item);
    if (rows.contains(target)) return;
    tip.textContent = `${name(item)}\n${describe(frame, item)}`;
    if (target.dataset.objectId) target.setAttribute("aria-description", tip.textContent);
    tip.hidden = false;
    position(event);
  }

  function position(event = {}) {
    const { left, top, bottom } = current.getBoundingClientRect();
    const x = event.clientX ?? left, y = event.clientY ?? bottom;
    tip.style.left = `${Math.max(4, Math.min(x, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${y + 14 + tip.offsetHeight < innerHeight ? y + 14 : Math.max(4, (event.clientY ?? top) - tip.offsetHeight - 8)}px`;
  }

  for (const type of ["focusin", "pointerover"]) owner.addEventListener(type, inspect, { signal });
  for (const type of ["focusout", "pointerout"]) owner.addEventListener(type, event => {
    if (current?.contains(event.target) && !current.contains(event.relatedTarget)) hide();
  }, { signal });
  owner.addEventListener("click", event => {
    if (event.pointerType === "touch" && event.target.closest("[data-object-id]")) inspect(event);
  }, { signal });
  owner.addEventListener("pointerdown", event => { if (!current?.contains(event.target)) hide(); }, { signal });
  owner.addEventListener("keydown", event => { if (event.key === "Escape") hide(); }, { signal });
  // Moving focus with the arrows may scroll both the diagram and the page.
  window.addEventListener("scroll", () => {
    if (!current) return;
    if (current.contains(document.activeElement)) {
      if (!tip.hidden) position();
    } else hide();
  }, { capture: true, signal });
  return {
    rows, tip,
    clear() { hide(); height.disconnect(); pins.clear(); rows.replaceChildren(); rows.hidden = true; dismissed = null; },
    pin(id) {
      if (!id) return;
      const item = frame.index.objects.get(id);
      const ref = keyRef(id);
      pins.delete(id);
      pins.set(id, item ? name(item) : ref.kind === "wire" ? ref.id.join(" · ") : ref.id);
      dismissed = null;
      if (selected === id || !item) render();
    },
    update(next, id) {
      hide();
      frame = next;
      if (id !== selected) dismissed = null;
      selected = id;
      render();
    },
  };
}
