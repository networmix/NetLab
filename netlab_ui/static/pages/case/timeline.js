// The lost traffic of one failure over time by cause, and below it the FIB updates that ended a loss, on one axis.
import { svgElement as svg } from "../../dom.js";
import { button, element, keepFocus } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { ticks, time } from "../../metrics/values.js";
import { axisPercent, quantityText, timeText } from "../../quantity.js";
import { text } from "./text.js";

const causes = ["down", "loop", "no_route", "capacity"];
/** The color of a kind of step. */
export const lookOf = { detection: "detection", hold: "detection", link_down: "detection", member_up: "detection", flooding: "propagation", bgp_update: "propagation", hello: "propagation",
  discovery: "session", adjacency: "session", session: "session", spf: "computation", bgp_decision: "computation", route_delete: "deletion", controller_read: "controller", controller: "controller", tunnel_installation: "install", fib_update: "install" };
export const causeName = cause => text.causes[cause] ?? cause;
/** The class of a cause. A cause that this page does not know has a color of its own. */
export const causeLook = cause => causes.includes(cause) ? `cause-${cause}` : "cause-other";
export const swatch = look => element("i", { class: `swatch ${look}` });
const short = (name, most) => name.length > most ? `${name.slice(0, most - 1)}…` : name;

/** The fields of an event sit beside its name on Run and in the history of a Case. */
export function eventFields({ display }, fallback) {
  if (!display) return element("span", {}, fallback);
  const fields = display.forecast ? [...display.fields, ...gateFields(display.forecast, display.more)] : display.fields;
  return element("span", { class: "event-fields" },
    ...display.subject ? [element("span", {}, display.subject), " · "] : [], display.name,
    ...fields.flatMap(field => [" · ", element("span", {}, field)]));
}

/** What a gate checked, at what time, and the forecast beside its limit. */
export function gateFields({ gate, at, message, metric, demands, study, value, limit }, more) {
  const reading = message ? ["Refused"] : [metric, demands, quantityText(value, "number", true), `Limit ${quantityText(limit, "number", true)}`, study];
  return [`Gate ${gate}`, timeText(at), ...reading, more ? `${more} more` : ""].filter(Boolean);
}

/** `down` has the elements that fail or recover here: { name, start, end }, null for what lies outside.
 * `without` has the loss at the same times without this failure, as steps { start, end, share }, and `withoutName` its name. `withoutUntil` says up to where it is known: { said, why }.
 * `axis` writes the times: { unit, text(at), ticks(start, end, most) } counts from the start of an event, or from that of the run. `unit` is that of a duration.
 * `onTime(at)` gets a time of the axis, and `onPick(update)` the update of a row. */
export function createTimeline({ course, axis, down = [], without = [], withoutName, withoutUntil = null, unit, onTime, onPick, onStep }) {
  const { start, end: last, settled } = course, node = element("div", { class: "timeline" }), curve = 92, most = 6;
  // Convergence takes most of the width. A run in which no route changes is shown whole.
  const end = settled === null || settled <= start ? last : Math.min(last, start + (settled - start) * 1.15);
  const parts = course.course.filter(part => part.start < end), steps = without.filter(one => one.start < end), least = Math.max(0, ...steps.map(one => one.share));
  const used = [...new Set(parts.flatMap(part => Object.keys(part.loss_shares).filter(cause => part.loss_shares[cause] > 0)))].sort((a, b) => (causes.indexOf(a) + 9) % 9 - (causes.indexOf(b) + 9) % 9);
  let width = 0, at = null, picked = null, all = false, scale = null, marker = null, dragged = false;

  function draw() {
    const small = width < 480, few = small ? 3 : most, updates = course.last_updates, shown = all ? updates : updates.slice(0, few);
    // The node stands before its steps and the time after them. Both stand above the steps where there is no room.
    const row = small ? 34 : 21, named = shown.length || down.length, left = small || !named ? 44 : 104, right = small || !named ? 16 : 128, drop = small ? 17 : 5;
    const marks = ticks(Math.max(0.001, least, ...parts.map(part => part.share)), 3), high = marks.at(-1), top = 26, floor = top + curve, y = share => floor - share / high * curve;
    const downs = floor + 44, bars = down.length ? downs + down.length * row : floor, first = bars + (down.length ? 24 : 44), height = shown.length ? first + shown.length * row + 2 : down.length ? bars + 2 : floor + 24, x = when => left + (Math.min(when, end) - start) / (end - start) * (width - left - right);
    scale = { x, when: place => Math.min(end, Math.max(start, start + (place - left) / (width - left - right) * (end - start))) };
    const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": text.chart.lost }, svg("text", { class: "axis", x: 0, y: 12 }, text.chart.lost));
    for (const mark of marks) root.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: y(mark), y2: y(mark) }), svg("text", { class: "axis", x: left - 6, y: y(mark) + 4, "text-anchor": "end" }, axisPercent(mark)));
    parts.forEach(part => {
      let sum = 0;
      for (const cause of used.filter(one => part.loss_shares[one] > 0)) {
        const share = part.loss_shares[cause];
        root.append(svg("rect", { class: causeLook(cause), x: x(part.start), y: y(sum + share), width: Math.max(1, x(part.end) - x(part.start)), height: y(sum) - y(sum + share) }));
        sum += share;
      }
    });
    // The line breaks where that loss is not known.
    if (least > 0) root.append(svg("path", { class: "healthy", fill: "none", d: steps.map((one, i) => `${i && steps[i - 1].end === one.start ? "L" : "M"}${x(one.start)} ${y(one.share)}H${x(one.end)}`).join("") }));
    root.append(...axis.ticks(start, end, small ? 4 : 6).map(one => svg("text", { class: "axis", x: x(one.at), y: floor + 16, "text-anchor": one.at > start ? "middle" : "start" }, one.text)),
      svg("text", { class: "axis", x: width, y: 12, "text-anchor": "end" }, text.chart.time(axis.unit)));
    const reach = svg("rect", { class: "reach", x: left, y: 0, width: width - left - right, height: floor + 22, tabindex: "0", role: "slider", "aria-label": text.when.title, "aria-valuemin": start, "aria-valuemax": end });
    root.append(reach);
    if (down.length) root.append(svg("text", { class: "axis", x: 0, y: downs - 8 }, text.chart.down));
    down.forEach(({ name, start: from, end: to }, i) => {
      const y = downs + i * row, a = x(Math.max(start, from ?? start)), b = x(to ?? end);
      root.append(svg("g", {}, svg("title", {}, name), svg("text", { class: "tail", x: 0, y: y + (small ? 13 : 15) }, short(name, small ? 44 : 15)), svg("rect", { class: "outage", x: a, y: y + drop, width: Math.max(2, b - a), height: 12 })));
    });
    const overlap = course.last_updates_overlap ? text.chart.overlap : null;
    shown.forEach((update, i) => {
      const from = first + i * row, after = `${axis.text(update.when)}, ${text.chart.demands(update.flows)}`, said = `${update.node}, ${after}`, base = from + (small ? 13 : 15);
      const line = svg("g", { class: update === picked ? "update chosen" : "update", tabindex: "0", role: "button", "aria-label": said, "aria-description": overlap },
        svg("title", {}, overlap ? `${said}. ${overlap}` : said),
        svg("rect", { class: "row", x: 0, y: from, width, height: row }),
        ...update.steps.map(step => svg("rect", { class: `step ${lookOf[step.kind]}`, x: x(step.start), y: from + drop, width: Math.max(1.5, x(step.end) - x(step.start) - 1), height: 12 },
          svg("title", {}, [`${text.steps[step.kind] ?? step.kind}, ${[step.node ?? text.looks.controller, step.to].filter(Boolean).join(" → ")}: ${time(step.duration, unit)}`, text.stepHelp[step.kind]?.join(" ")].filter(Boolean).join("\n")))),
        ...small ? [svg("text", { class: "tail", x: 0, y: base }, short(said, 44))]
          : [svg("text", { class: "tail", x: 0, y: base }, short(update.node, 15)), svg("text", { class: "tail", x: width - right + 8, y: base }, after)]);
      line.addEventListener("click", () => onPick(update));
      line.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onPick(update); } });
      root.append(line);
    });
    marker = svg("g", { class: "marker" }, svg("line", { y1: 22, y2: named ? height : floor }), svg("path", { d: "M-6 14h12l-6 9Z" }));
    root.append(marker);
    if (shown.length) root.append(tip(svg("text", { class: "axis updates-label", x: 0, y: first - 8 }, text.chart.last), [text.chart.lastTip, overlap].filter(Boolean).join(" ")));
    drag(reach, root);
    const looks = Object.keys(text.looks).filter(look => shown.some(update => update.steps.some(step => lookOf[step.kind] === look)));
    keepFocus(node, () => node.replaceChildren(root, element("div", { class: "more" }, updates.length > few ? button(all ? text.chart.fewer : text.chart.more(updates.length - few), () => { all = !all; draw(); }, { class: "quiet" }) : "",
      element("p", { class: "key" }, ...used.map(cause => element("span", {}, swatch(causeLook(cause)), causeName(cause))), ...least > 0 ? [element("span", {}, swatch("healthy"), withoutName)] : [],
        ...looks.map(look => element("span", {}, swatch(look), text.looks[look]))), withoutUntil ? element("p", { class: "note" }, tip(element("span", {}, withoutUntil.said), withoutUntil.why)) : "")));
    place();
  }

  function drag(reach, root) {
    const when = event => { const box = root.getBoundingClientRect(); return scale.when((event.clientX - box.left) * width / box.width); };
    reach.addEventListener("pointerdown", event => { reach.setPointerCapture(event.pointerId); dragged = true; onTime(when(event), false); });
    reach.addEventListener("pointermove", event => { if (dragged) onTime(when(event), false); });
    for (const name of ["pointerup", "pointercancel"]) reach.addEventListener(name, event => { if (dragged) { dragged = false; onTime(when(event), true); } });
    reach.addEventListener("keydown", event => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (step) { event.preventDefault(); onStep(step); }
    });
  }

  function place() {
    marker?.toggleAttribute("hidden", at === null);
    if (at === null || !marker) return;
    marker.setAttribute("transform", `translate(${scale.x(at)} 0)`);
    node.querySelector(".reach").setAttribute("aria-valuenow", at);
    node.querySelector(".reach").setAttribute("aria-valuetext", axis.text(at));
  }

  const observer = new ResizeObserver(() => { if (node.clientWidth && node.clientWidth !== width) { width = node.clientWidth; draw(); } });
  observer.observe(node);
  return {
    node,
    /** Moves the marker, or hides it for null, and marks the row of an update. */
    show(when, update) { const other = update !== picked; at = when; picked = update; if (other && width) draw(); else place(); },
    destroy() { observer.disconnect(); node.remove(); },
  };
}
