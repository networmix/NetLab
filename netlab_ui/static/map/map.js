// The map or the diagram of a network, for every page. `view` is the answer of `netlab.views.topology_view`. The
// network stays while its state changes: `show` neither places nor zooms anything again. What a person selects, opens or
// colors is told to the page, which keeps it in its address.
import { tupleKey } from "../identity.js";
import { button, element, keepFocus, openMenu } from "../frame/controls.js";
import { svgElement as svg } from "../dom.js";
import { placeLabels, planes, shortName } from "../network-layout.js";
import { indexModel, level, opened } from "../editing/levels.js";
import { arcOf, cameraFor, clearOf, loadLand, onMap, outline, partsOf, project, sideOf, unproject } from "./geo.js";
import { arrange, diagramUsesGrid, edgeLabelLimit, edgeNames, edgeStubs } from "./layout.js";
import { coloring, colorsOf, emptySystem, keepLooks, overlaysOf } from "./layers.js";
import { aside, length, pathOf, pointAt, trimmed } from "./lines.js";
import { networkOf } from "./network.js";
import { drawnOf, objectOf } from "./objects.js";
import { readState } from "./state.js";
import { text } from "./text.js";

const classes = (...names) => names.filter(Boolean).join(" ");
const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
// A level with 5,270 marks took about 200 ms to reach the next two frames on the narrow viewport.
const recordMarkLimit = 5000;
// In a map of this height with its legend, the fitted network ends above the buttons that lie over the drawing.
const lowMap = 480;

/**
 * Makes a map in a host. `layers` is { color, hidden }: the id of the coloring, null for none and undefined for the
 * one that fits, and the ids of the overlays that are off. With `stacked` the links stand above the map with its cables. `edit` makes the drawing one that a person changes:
 * onLink(from, to) after a line is pulled, onEmpty({ spot, x, y }) after a click beside everything,
 * onLook() when looking around (it can consume a click beside everything), onDraw() after the marks are placed,
 * legendAction(layer, part) adds editing controls to the active legend, whose marked part is `part`, and onPart() tells
 * that a person marked another one. While assigning() gives the number of an AS, the map is colored by AS, that AS stands
 * out, and onAssign(item) gets each mark that a person picks in place of onSelect. An optional overlay shares the map's canvas
 * and keeps labels out of the area that it occupies.
 */
export function createMap(host, { view, network: prepared, layers = {}, onSelect = () => {}, onOpen = () => {}, onLayer = () => {}, edit = null, drawingFallback = null, legendBelow = false, overlay = null, shortFailureCounts = false }) {
  const landPath = svg("path", { class: "land" }), statePath = svg("path", { class: "states" }), sea = svg("rect", { class: "sea" }), ground = svg("g", {}, sea, landPath, statePath), marks = svg("g");
  const edge = svg("rect", {});  // The lower plane ends where the window of the flat map does.
  const root = svg("svg", { class: "drawing", role: "group", "aria-label": text.title }, svg("clipPath", { id: "map-plane" }, edge), ground, marks);
  const legend = element("div", { class: "legend", role: "group", "aria-label": text.layers.color });
  const crumbs = element("nav", { class: "crumbs", "aria-label": text.title }), tray = element("div", { class: "tray" }), tools = element("div", { class: "tools" });
  const credit = element("a", { class: "credit", href: "https://www.geonames.org/", target: "_blank", rel: "noopener", title: text.sources }, text.credit), credits = element("div", { class: "credits" });
  const viewport = element("div", { class: "viewport" }, root), fallback = element("div", { class: "map-unavailable", hidden: true });
  const canvas = element("div", { class: "canvas" }, viewport, crumbs, tray, fallback, ...(overlay ? [overlay] : []));
  const foot = element("div", { class: "map-foot" }, credits, tools), node = element("div", { class: classes("network", legendBelow && "legend-below") }, legend, canvas, foot);
  tools.addEventListener("click", () => edit?.onLook?.());
  host.append(node);

  let network, index, whole = null, now, state = null, look, at = [], plain = false, chosen = null, part, locked = false, marked = new Set(), sides = null;
  let sought = false;  // Whether the chosen object was asked for outside the drawing, which then has to bring it into sight.
  let seeking = false;  // Whether the next drawing has to do that.
  let returning = false;  // Whether a drawing gives the focus back to the mark that had it.
  let measurements = null;
  let rooms = null;  // The heights of the legend and of the line below, while the map waits for another state.
  let color = layers.color, hidden = new Set(layers.hidden), stacked = Boolean(layers.stacked);
  let land = null, width = 0, height = 0, page = 0, frame = 0, drag = null, last = { time: -1e9 };
  let camera = { x: 500, y: 390, scale: 1.2 }, moved = false;  // The view follows the size of the page until a person moves it.
  let side = 0;  // Where the map begins, in the units of the camera.
  let arcs = new Map(), spots = new Map(), plan = null;
  let choice, choiceLevel, choiceAddress;
  const allowedLevels = new Set();

  const assigning = () => edit?.assigning?.() ?? null;
  const flat = () => plain || !now.mappable && !(edit && !at.length && !now.items.length);

  const showsCables = () => overlaysOf(network).length > 0 && !hidden.has("cables");
  /** The cables to draw. Where they are hidden, those that failed, that carry a measured share or that are chosen stay. */
  const shownCables = () => showsCables() ? now.cables : now.cables.filter(group => look.cut(group) || isChosen(group) || measurements?.cable?.(group.cables));
  function exceedsDrawingBudget() {
    if (!drawingFallback) return false;
    const diagram = flat(), grid = diagram && diagramUsesGrid(now), picked = grid ? drawnChoice() : null;
    const lines = grid
      ? picked ? now.bundles.filter(one => one === picked || one.a === picked || one.b === picked).length : 0
      : now.bundles.length + shownCables().length + (diagram ? now.out.length : 0);
    return now.items.length + lines + (look.path?.steps.length ?? 0) > recordMarkLimit;
  }
  /** The planes of the links and of the cables, which are one plane unless they stand above each other. */
  const isStacked = () => stacked && !flat() && showsCables();
  const stack = () => planes(width, height, isStacked());
  const onPlane = (plane, [x, y]) => { const at = plane.at({ x, y }); return [at.x, at.y]; };
  /** The point of the flat map under a point of the window. In the stacked view that is a point of the nearer plane. */
  function flatPoint(x, y) {
    const { links, routes } = stack(), [a, , c, d, e, f] = (y > height / 2 ? routes : links).matrix, down = (y - f) / d;
    return [(x - e - c * down) / a, down];
  }

  // Places on the screen ---------------------------------------------------------------------------------------
  const pixel = ([x, y]) => [(x - camera.x) * camera.scale + width / 2, (y - camera.y) * camera.scale + height / 2];
  const toScreen = spot => { const [x, y] = project(spot); return pixel([onMap(x, side), y]); };
  const toWorld = (x, y) => unproject([(x - width / 2) / camera.scale + camera.x, (y - height / 2) / camera.scale + camera.y]);
  const placedSpots = () => now.items.map(item => item.spot).filter(Boolean);
  const lowest = () => Math.max(width / 1000, 0.6);

  /** The level with what failed of its cables apart from the others. */
  const withState = () => ({ ...whole, cables: look.parted(whole.cables) });
  function see(next) {
    state = next;
    look = readState(state, network, shortFailureCounts);
    now = withState();
  }
  /** Prepares a level: its arcs and the side of the map. A place that is added can move the side, and the middle of the window stays. */
  function enter() {
    index = indexModel(network);
    whole = level(index, at);
    now = withState();
    const next = sideOf(placedSpots());
    if (next !== side) { side = next; camera.x = onMap(camera.x, side); }
    arcs = new Map();
    plan = null;
  }
  /** The line between two marks, in the direction from the first to the second. */
  function lineOf(a, b, plane = stack().links) {
    if (flat()) { const [p, q] = [spots.get(a.key), spots.get(b.key)]; return [[[p.x, p.y], [q.x, q.y]]]; }
    const turned = a.key > b.key, key = tupleKey(turned ? [b.key, a.key] : [a.key, b.key]);
    if (!arcs.has(key)) arcs.set(key, partsOf(turned ? arcOf(b.spot, a.spot) : arcOf(a.spot, b.spot), side));
    const parts = arcs.get(key).map(points => points.map(point => onPlane(plane, pixel(point))));
    return turned ? parts.reverse().map(points => points.reverse()) : parts;
  }

  function clamp() {
    camera.scale = Math.min(60000, Math.max(lowest(), camera.scale));
    const across = width / 2 / camera.scale;
    camera.x = side + (across > 500 ? 500 : Math.min(1000 - across, Math.max(across, camera.x - side)));
    camera.y = Math.min(900, Math.max(60, camera.y));
  }
  function zoomBy(factor, x = width / 2, y = height / 2) {
    moved = true;
    sought = false;
    const before = [(x - width / 2) / camera.scale + camera.x, (y - height / 2) / camera.scale + camera.y];
    camera.scale *= factor;
    clamp();
    camera.x = before[0] - (x - width / 2) / camera.scale;
    camera.y = before[1] - (y - height / 2) / camera.scale;
    clamp();
    draw();
  }
  /** Whether the credits and the buttons stand below the drawing, because over it they would cover what fits in it. */
  const isLow = () => node.classList.contains("low");
  /** The place that they take over the drawing. */
  function covered() {
    const controls = isLow() ? [] : [credits, tools];
    if (overlay && !overlay.hidden) controls.push(overlay);
    if (!controls.length) return [];
    const { left, top } = viewport.getBoundingClientRect();
    return controls.map(one => one.getBoundingClientRect()).map(box => [box.left - left, box.top - top, box.right - left, box.bottom - top]);
  }
  /** Zooms in on the middle. The map then moves if that brought a mark or a cross under the credits or the buttons. */
  function zoomIn() {
    zoomBy(1.6);
    const crosses = [...marks.querySelectorAll(".broken circle")].map(one => ({ x: Number(one.getAttribute("cx")), y: Number(one.getAttribute("cy")), reach: 10 }));
    const [dx, dy] = clearOf([...spots.values(), ...crosses], covered(), width, height);
    if (!dx && !dy) return;
    camera.x -= dx / camera.scale;
    camera.y -= dy / camera.scale;
    clamp();
    draw();
  }
  function fit() {
    moved = false;
    const points = placedSpots().map(project).map(([x, y]) => [onMap(x, side), y]);
    if (!points.length) camera = { x: side + 500, y: 400, scale: lowest() };
    else {
      const [xs, ys] = [0, 1].map(axis => points.map(point => point[axis])), [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      const room = size => Math.max(size - 170, 0.7 * size);
      camera = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, scale: Math.min(room(width) / Math.max(x1 - x0, 2), room(height) / Math.max(y1 - y0, 2)) };
      // Buttons over the map take its bottom, and the marks at the top stay whole.
      if (!isLow()) camera.y += Math.min(22, Math.max(0, (height - (y1 - y0) * camera.scale) / 2 - 24)) / camera.scale;
    }
    clamp();
  }
  /** Brings what was asked for outside the drawing into sight: inside the window, and a line longer than its ends are wide. */
  function reveal(drawn = sought ? drawnChoice() : null) {
    const ends = !drawn ? [] : drawn.a ? [drawn.a, drawn.b] : [drawn];
    if (!width || !ends.length || !ends.every(end => spots.has(end.key))) return;
    if (flat()) {
      const ys = ends.map(end => spots.get(end.key).y), room = drawn.a ? 40 : spots.get(drawn.key).height / 2;
      const [low, high] = [Math.min(...ys) - room, Math.max(...ys) + room];
      if (low < viewport.scrollTop || high > viewport.scrollTop + height) viewport.scrollTop = (low + high - height) / 2;
      return;
    }
    const points = drawn.a ? partsOf(arcOf(drawn.a.spot, drawn.b.spot), side).flat() : [project(drawn.spot)].map(([x, y]) => [onMap(x, side), y]);
    const next = cameraFor(camera, points, width, height);
    if (next === camera) return;
    moved = true;
    camera = next;
    clamp();
    draw();
  }

  // Marks and lines --------------------------------------------------------------------------------------------
  const pickable = (attributes, said, ...children) => svg("g", { tabindex: "0", role: "button", "aria-label": said.replaceAll("\n", ", "), ...attributes }, svg("title", {}, said), ...children);
  function drawnChoice() {
    if (choiceLevel !== now || choiceAddress !== chosen) {
      choiceLevel = now;
      choiceAddress = chosen;
      choice = drawnOf(now, chosen);
    }
    return choice;
  }
  const isChosen = drawn => drawnChoice() === drawn;
  const cross = ({ x, y }) => svg("path", { class: "cross", d: `M${x - 7} ${y - 7}l14 14m0 -14l-14 14` });
  /** How far a line goes under the mark at its end. */
  const room = (item, turn) => {
    const { width: w, height: h, reach } = spots.get(item.key), [c, s] = [Math.abs(Math.cos(turn)), Math.abs(Math.sin(turn))];
    return w ? Math.min(c > 1e-6 ? w / 2 / c : Infinity, s > 1e-6 ? h / 2 / s : Infinity) : reach;
  };
  /** The middle of what the marks at its ends leave of a line, or of the whole line if they leave nothing. */
  function middleOf(parts, a, b) {
    const whole = length(parts), start = room(a, pointAt(parts, 0).turn), end = room(b, pointAt(parts, whole).turn);
    return pointAt(parts, start + end < whole ? (whole + start - end) / 2 : whole / 2);
  }
  /** The crosses of failed links and cables. They stand above the marks, which cover the lines of near places. */
  const crosses = groups => groups.flatMap(({ drawn, said, parts }) => {
    if (!said.failed) return [];
    const at = middleOf(parts, drawn.a, drawn.b);
    return [svg("g", { class: "broken", "data-key": drawn.key, "aria-hidden": "true" }, svg("title", {}, said.said), svg("circle", { cx: at.x, cy: at.y, r: 10 }), cross(at))];
  });

  /** Whether all that a mark stands for is on the colored side of a boundary. */
  const onSide = ({ nodes }) => Boolean(sides && nodes.length) && nodes.every(node => sides.nodes.has(node.id));

  /** A dot in the colors of its nodes, which share it like a pie. */
  function dot(reach, paints) {
    const [first] = paints ?? [], turn = (r, share) => `${r * Math.sin(share * 2 * Math.PI)} ${-r * Math.cos(share * 2 * Math.PI)}`;
    const base = svg("circle", { class: classes("dot", first?.look, first?.pale && paints.length === 1 && "pale"), r: reach });
    if (!(paints?.length > 1)) return [base];
    let from = first.share;
    return [base, ...paints.slice(1).map(({ look: name, share }) => {
      const start = from, r = reach - 0.9;
      from += share;
      return svg("path", { class: classes("slice", name), d: `M0 0L${turn(r, start)}A${r} ${r} 0 ${share > 0.5 ? 1 : 0} 1 ${turn(r, from)}Z` });
    })];
  }

  /** The outline of a line with the focus: a wide line and a narrower one over it. */
  const around = d => [svg("path", { class: "around", d }), svg("path", { class: "around", d })];
  function wire(bundle, paint) {
    const said = look.bundle(bundle), parts = lineOf(bundle.a, bundle.b), d = pathOf(parts), on = isChosen(bundle);
    const count = said.some ?? (!state && bundle.links.length > 1 && (now.bundles.length <= 40 || on) ? bundle.links.length.toLocaleString("en-US") : null);
    const painted = said.failed ? null : paint?.bundle(bundle);
    const measured = measurements?.bundle(bundle.links);
    return { drawn: bundle, said, parts, count, line: pickable({ class: classes("wire", painted?.look, painted?.pale && "pale", on && "chosen", said.failed && "failed", bundle.links.some(link => marked.has(link.key)) && "used", bundle.links.some(link => sides?.wires.has(link.key)) && "across"), "data-key": bundle.key }, measured ? `${said.said}\n${measured.label}` : said.said,
      ...around(d), svg("path", { class: "reach", d }), svg("path", { class: "line", d }),
      ...measured ? [svg("path", { class: "measure-wire", d, "stroke-width": 2 + 5 * measured.share })] : []) };
  }

  /** How many links a line has, in its middle. What failed of them stands beside the line where a cross or the marks take
   * the middle. Gives the labels, and the boxes of what failed, which the names of the nodes leave free. */
  function countsOf(wires, lost) {
    const tall = flat() ? plan.height : height, all = [...spots.values()].map(one => ({ ...one, w: one.width / 2 || one.reach, h: one.height / 2 || one.reach })), taken = [];
    const groups = new Set();
    const counted = wires.filter(({ count, said: { countGroup } }) => {
      if (!count || groups.has(countGroup)) return false;
      if (countGroup !== undefined) groups.add(countGroup);
      return true;
    });
    const labels = counted.map(({ drawn: { a, b, key }, said, parts, count }) => {
      const half = count.length * 4 + 6, middle = middleOf(parts, a, b), { turn } = middle, [from, to] = [spots.get(a.key), spots.get(b.key)];
      const near = Math.hypot(from.x - to.x, from.y - to.y) - room(a, turn) - room(b, turn) < 2 * half;
      let at = middle;
      if (said.some && (near || lost.some(one => one.between.includes(a) && one.between.includes(b)))) {
        const up = Math.cos(turn) < 0 ? -1 : 1, [nx, ny] = [up * Math.sin(turn), -up * Math.cos(turn)], across = (w, h) => Math.abs(nx) * w + Math.abs(ny) * h;
        const mark = ({ width: w, height: h, reach }) => w ? across(w / 2, h / 2) : reach + 5, away = across(half, 9) + (near ? Math.max(10, mark(from), mark(to)) : 10) + 4;
        const places = [away, -away].map(far => ({ x: middle.x + far * nx, y: middle.y + far * ny })).filter(one => one.x >= half && one.x <= width - half && one.y >= 9 && one.y <= tall - 9);
        at = places.find(one => all.every(other => Math.abs(one.x - other.x) >= half + other.w || Math.abs(one.y - other.y) >= 9 + other.h)) ?? places[0] ?? middle;
      }
      if (said.some) taken.push([at.x - half, at.y - 9, at.x + half, at.y + 9]);
      return svg("g", { class: "many", "data-key": key, "aria-hidden": "true", transform: `translate(${at.x} ${at.y})` }, svg("title", {}, said.said), svg("rect", { x: -half, y: -9, width: 2 * half, height: 18, rx: 4 }), svg("text", { y: 4 }, count));
    });
    return { labels, taken };
  }

  /** A cable lies beside the links, so that both can be seen and picked. */
  function cable(group) {
    const said = look.cable(group), thin = now.cables.length > 40, offset = thin ? 3.5 : 7;
    const beside = (said.gap ? -offset : isStacked() ? 0 : offset) + (showsCables() ? (group.beside ?? 0) * offset : 0), parts = aside(lineOf(group.a, group.b, stack().routes), beside), d = pathOf(parts);
    const measured = measurements?.cable?.(group.cables);
    return { drawn: group, said, parts, line: pickable({ class: classes("cable", thin && "thin", said.gap && "gap", isChosen(group) && "chosen", said.failed && "failed", said.either && "either", group.cables.some(one => marked.has(one.id)) && "used"), "data-key": group.key }, measured ? `${said.said}\n${measured.label}` : said.said,
      ...around(d), svg("path", { class: "line", d }), ...measured ? [svg("path", { class: "measure-wire", d, "stroke-width": 2 + 5 * measured.share })] : []) };
  }
  const drawnCables = () => shownCables().filter(group => spots.has(group.a.key) && spots.has(group.b.key)).map(cable);

  /** The way of one demand: its lines, and the crosses where its traffic is lost, which stand above the marks.
   * An arrow stops short of its node, and each direction of a link keeps to its own side. A failed link has a cross already. */
  function ways(id, wires) {
    if (id !== "path" || !look.path) return { lines: [], lost: [] };
    const lost = [], failed = (a, b) => wires.some(({ drawn, said }) => said.failed && [drawn.a, drawn.b].includes(a) && [drawn.a, drawn.b].includes(b));
    const home = new Map(now.items.flatMap(item => item.nodes.map(one => [one.id, item]))), seen = item => item && spots.has(item.key);
    const ends = [...new Set((look.path.ends ?? []).map(name => home.get(name)))].filter(seen).map(item => {
      const { x, y, width: w, height: h, reach } = spots.get(item.key);
      return w ? svg("rect", { class: "way-end", x: x - w / 2 - 4, y: y - h / 2 - 4, width: w + 8, height: h + 8, rx: 9 }) : svg("circle", { class: "way-end", cx: x, cy: y, r: reach + 5 });
    });
    const lines = look.path.steps.flatMap(({ from, to, kind }) => {
      const [a, b] = [home.get(from), home.get(to)];
      if (!seen(a) || !seen(b) || a === b) return [];
      const parts = aside(lineOf(a, b), 3), whole = length(parts), start = room(a, pointAt(parts, 0).turn), end = room(b, pointAt(parts, whole).turn) + 3;
      if (kind === "blackhole" && !failed(a, b)) lost.push({ between: [a, b], mark: svg("g", { class: "way way-blackhole" }, cross(middleOf(parts, a, b))) });
      const line = trimmed(parts, start, end + 8);
      if (!line || whole - start - end < 12) return [];
      const { x, y, turn } = pointAt(parts, whole - end), corner = away => `${x - 11 * Math.cos(turn) - away * Math.sin(turn)} ${y - 11 * Math.sin(turn) + away * Math.cos(turn)}`;
      return [svg("g", { class: `way way-${kind}` }, svg("path", { class: "line", d: pathOf(line) }), svg("path", { class: "head", d: `M${x} ${y}L${corner(6)}L${corner(-6)}Z` }))];
    });
    return { lines: [...ends, ...lines], lost };
  }

  function drawMap(paint, id) {
    if (land) {
      const paths = outline(land, camera, width, height);
      landPath.setAttribute("d", paths.land);
      statePath.setAttribute("d", paths.states);
    }
    const { links: upper, routes: lower } = stack(), apart = isStacked(), inside = ([x, y]) => x >= 0 && x <= width && y >= 0 && y <= height;
    // Beyond the edge of a plane there is nothing.
    const placed = now.items.filter(item => item.spot && (!apart || inside(toScreen(item.spot))));
    if (apart) { ground.setAttribute("transform", `matrix(${lower.matrix.join(" ")})`); ground.setAttribute("clip-path", "url(#map-plane)"); } else { ground.removeAttribute("transform"); ground.removeAttribute("clip-path"); }
    for (const one of [sea, edge]) { one.setAttribute("width", width); one.setAttribute("height", height); }
    spots = new Map(placed.map(item => {
      const count = item.nodes.length, [x, y] = onPlane(apart && !count ? lower : upper, toScreen(item.spot));
      return [item.key, { x, y, reach: item.way ? 2 : count > 1 ? 11 : 6.5 }];
    }));
    // A point on the way of a cable is a part of it, and is drawn with it.
    const ends = new Set(shownCables().flatMap(group => [group.a, group.b]));
    const shown = placed.filter(item => !item.way || ends.has(item) || isChosen(item) || look.item(item).failed);
    const drawn = shown.map(item => {
      const { x, y, reach } = spots.get(item.key), count = item.nodes.length, said = look.item(item), aside = onSide(item), paints = said.failed || !count || aside ? null : paint?.item(item);
      const measured = measurements?.item(item.nodes, item.placeId);
      return pickable({ class: classes("mark", isChosen(item) && "chosen", !count && "empty", item.way && "bend", aside && "aside", said.failed ? "failed" : said.some && "partly", paints?.[0].look === "as-none" && "unnumbered"), "data-key": item.key, transform: `translate(${x} ${y})` }, measured ? `${said.said}\n${measured.label}` : said.said,
        ...measured ? [svg("circle", { class: "measure-node", r: reach + 3 + 15 * Math.sqrt(measured.share) })] : [],
        ...id !== "path" && said.missing > 0 ? [svg("circle", { class: "missing", r: reach + 4 + 20 * Math.sqrt(said.missing) })] : [],
        svg("circle", { class: "reach", r: item.way ? 6 : 17 }), ...dot(reach, paints), ...count > 1 ? [svg("text", { y: 4 }, String(count))] : [],
        ...shortFailureCounts && said.some ? [svg("text", { class: "some", y: reach + 13 }, said.some)] : []);
    });
    const wires = now.bundles.filter(one => spots.has(one.a.key) && spots.has(one.b.key)).map(one => wire(one, paint)), cables = drawnCables(), way = ways(id, wires), counts = countsOf(wires, way.lost), lines = all => all.map(one => one.line);
    const names = placeLabels(placed.filter(item => !item.way).map(item => ({ ...spots.get(item.key), label: `${shortName(item.name, 22)}    ` })), width, height, [...counts.taken, ...covered()])
      .map(({ box: [left, , right], base, label }) => svg("text", { class: "name", x: (left + right) / 2, y: base }, label.trim()));
    const feet = apart ? placed.filter(item => item.nodes.length).map(item => [spots.get(item.key), onPlane(lower, toScreen(item.spot))]) : [];
    marks.replaceChildren(...apart ? [...lines(cables), ...feet.flatMap(([top, [x, y]]) => [svg("line", { class: "upright", x1: top.x, y1: top.y, x2: x, y2: y }), svg("circle", { class: "foot", cx: x, cy: y, r: 3 })]),
      svg("rect", { class: "plane", width, height, transform: `matrix(${upper.matrix.join(" ")})` }), ...lines(wires)] : [...lines(wires), ...lines(cables)], ...counts.labels,
      ...drawn.filter((_, i) => shown[i].way), ...way.lines, ...names, ...drawn.filter((_, i) => !shown[i].way && !(sought && isChosen(shown[i]))),
      ...drawn.filter((_, i) => !shown[i].way && sought && isChosen(shown[i])), ...crosses([...wires, ...cables]), ...way.lost.map(one => one.mark));
    // A generated map can have many places without nodes, and the outline lists them.
    const away = now.items.filter(item => !item.spot), off = away.filter(item => item.nodes.length), bare = away.length - off.length;
    tray.hidden = !away.length;
    tray.replaceChildren(element("strong", {}, text.noPlace), ...off.slice(0, 40).map(item => {
      const mark = button(item.nodes.length > 1 ? `${item.name} (${item.nodes.length})` : item.name, () => pick(item), { "data-key": item.key, class: isChosen(item) ? "chosen" : null });
      mark.addEventListener("dblclick", () => item.inner && open(item));
      return mark;
    }), off.length > 40 ? text.more(off.length - 40) : "", ...[bare && text.bare(bare), now.unplaced && text.undrawn(now.unplaced)].filter(Boolean).map(one => element("span", { class: "note" }, one)));
  }

  function drawDiagram(paint, id) {
    tray.hidden = true;
    const items = now.items.map(item => ({ item, key: item.key, name: item.name, label: `${shortName(item.name, 20)}${item.copies > 1 ? ` ×${item.copies}` : ""}` }));
    // The place of each mark depends on the network and the size of the page only.
    if (!plan || plan.for[0] !== width || plan.for[1] !== height) {
      const out = diagramUsesGrid(now) ? now.out : measureEdges(now.out);
      const placed = arrange(items, now.bundles, out, width, height);
      const stubs = placed.grid ? [] : edgeStubs(out, placed.spots, width, placed.height);
      plan = { ...placed, stubs, for: [width, height] };
    }
    root.style.height = plan.height > height ? `${plan.height}px` : "";
    spots = plan.spots;
    const picked = drawnChoice(), near = plan.grid ? now.bundles.filter(one => one === picked || one.a === picked || one.b === picked) : now.bundles;
    const stubs = plan.stubs.map(stub => {
      const beside = ["left", "right"].includes(stub.side), [dx, dy] = { left: [8, 0], right: [-8, 0], top: [0, 12], bottom: [0, -20] }[stub.side];
      return svg("g", { class: `stub ${stub.side}` }, svg("line", { x1: stub.from.x, y1: stub.from.y, x2: stub.x + dx, y2: stub.y + dy }),
        edgeText(stub, stub.x, stub.y - (beside ? 8 : 6), beside ? 22 : 14));
    });
    const wires = near.map(one => wire(one, paint)), lines = [...wires, ...plan.grid ? [] : drawnCables()], way = ways(id, wires);
    marks.replaceChildren(...stubs, ...lines.map(one => one.line), ...countsOf(wires, way.lost).labels, ...way.lines, ...items.map(({ item, label }) => {
      const { x, y, width: w, height: h } = spots.get(item.key), said = look.item(item), paints = said.failed ? null : paint?.item(item), [only] = paints?.length === 1 ? paints : [];
      const measured = measurements?.item(item.nodes);
      return pickable({ class: classes("box", item.kind, only && only.look !== "as-none" && !only.pale && `painted ${only.look}`, isChosen(item) && "chosen", onSide(item) && "aside", said.failed && "failed"), "data-key": item.key, transform: `translate(${x} ${y})` }, measured ? `${said.said}\n${measured.label}` : said.said,
        svg("rect", { x: -w / 2, y: -h / 2, width: w, height: h, rx: 6 }),
        ...measured ? [svg("circle", { class: "measure-node", cx: w / 2 - 10, cy: -h / 2 + 7, r: 3 + 7 * Math.sqrt(measured.share) })] : [],
        ...id !== "path" && said.missing > 0 ? [svg("rect", { class: "missing", x: -w / 2 + 1, y: h / 2 - 5, width: Math.max(3, (w - 2) * said.missing), height: 4 })] : [],
        svg("text", { y: 4 }, label), ...said.some ? [svg("text", { class: "some", y: h / 2 + 16 }, said.some)] : []);
    }), ...crosses(lines), ...way.lost.map(one => one.mark));
  }

  function edgeText(stub, x, y, step) {
    const [city, name] = edgeNames(stub);
    return svg("text", { x, y }, svg("tspan", { class: "far", ...stub.fit?.[0] }, city), svg("tspan", { x, dy: step, ...stub.fit?.[1] }, name));
  }

  function measureEdges(out) {
    if (!out.length) return out;
    const samples = out.map(stub => edgeText(stub, 0, 0, 14));
    const measure = svg("g", { class: "stub", visibility: "hidden", "aria-hidden": "true" }, ...samples);
    root.append(measure);
    const limit = edgeLabelLimit(width);
    const measured = out.map((stub, i) => {
      const lengths = Array.from(samples[i].children, span => span.getComputedTextLength());
      const fit = lengths.map(length => length > limit ? { textLength: limit, lengthAdjust: "spacingAndGlyphs" } : {});
      return { ...stub, labelWidth: Math.min(limit, Math.ceil(Math.max(...lengths))), fit };
    });
    measure.remove();
    return measured;
  }

  // Beside the drawing -------------------------------------------------------------------------------------------
  function drawLegend(layer) {
    const parts = layer?.legend(network, state) ?? [], target = assigning();
    if (target !== null && !parts.some(one => one.id === target)) {
      const next = parts.findIndex(one => typeof one.id !== "number" || one.id > target);
      parts.splice(next < 0 ? parts.length : next, 0, emptySystem(network, target));
    }
    if (!parts.some(one => one.id === part)) part = undefined;
    const row = ({ id, label, look: name, count, shape }) => {
      const inside = [element("i", { class: classes(name, shape === "line" && "line") }), element("span", {}, label), count === undefined ? "" : element("small", {}, count.toLocaleString("en-US"))];
      if (id === undefined) return element("span", {}, ...inside);
      const node = button("", () => { const again = part === id && assigning() === null; edit?.onPart?.(); part = again ? undefined : id; draw(); }, { "aria-pressed": String(part === id), "aria-label": label });
      node.append(...inside);
      return node;
    };
    // The map of a model has its cables in the outline, and a result names them where they are drawn.
    const cables = edit || flat() && diagramUsesGrid(now) ? [] : shownCables(), cut = cables.filter(look.cut);
    const key = (name, label) => element("span", {}, element("i", { class: name }), element("span", {}, label));
    const gridHint = drawingFallback && flat() && diagramUsesGrid(now) && now.bundles.length;
    const action = layer && !locked ? edit?.legendAction?.(layer.id, part) : null;
    const rows = [...layer ? [element("strong", {}, layer.title?.(state) ?? text.layers[layer.id]), ...parts.map(row), ...action ?? []] : [], ...cables.length > cut.length ? [key("line cables", text.overlays.cables)] : [], ...look.shows.down ? [key("line failed", text.failed)] : [],
      ...cut.some(group => look.cable(group).failed) ? [key("line failed cables", text.failedCable)] : [], ...look.shows.either ? [key("line either", text.either)] : [],
      ...gridHint ? [element("span", { class: "note" }, text.gridHint)] : [],
      ...look.shows.missing && layer?.id !== "path" ? [key("ring", text.missing)] : [], ...Object.values(network.omitted ?? {}).some(Boolean) ? [element("span", { class: "note omitted" }, text.omitted(network.omitted))] : []];
    legend.classList.toggle("with-actions", Boolean(action));
    legend.hidden = !rows.length && !rooms?.[0];
    [legend, foot].forEach((node, i) => { node.style.minHeight = rooms?.[i] ? `${rooms[i]}px` : ""; });
    keepFocus(legend, () => legend.replaceChildren(...rows));
  }

  function layersMenu(event) {
    const now = coloring(network, state, color)?.id ?? null, choice = (type, label, checked, change) => {
      const box = element("input", { type, name: "coloring", checked: checked ? "" : null });
      // The arrow keys go on through the choices, so the menu stays for them.
      box.addEventListener("change", () => { if (!box.matches(":focus-visible")) close(); change(box.checked); });
      return element("label", {}, box, label);
    };
    const colors = colorsOf(network, state), more = overlaysOf(network), anchor = event.currentTarget;
    const close = openMenu(anchor, text.layers.title, [
      ...colors.length ? [element("strong", {}, text.layers.color), choice("radio", text.layers.none, now === null, () => layer(null)), ...colors.map(one => choice("radio", text.layers[one.id], one.id === now, () => layer(one.id)))] : [],
      ...more.length ? [element("strong", {}, text.layers.show), ...more.map(one => choice("checkbox", text.overlays[one.id], !hidden.has(one.id), on => { if (on) hidden.delete(one.id); else hidden.add(one.id); changed(); })),
        ...!flat() && showsCables() ? [choice("checkbox", text.overlays.stacked, stacked, on => { stacked = on; changed(); })] : []] : [],
    ]);
    const menu = document.querySelector(".menu");
    menu.classList.add("layers-menu");
    menu.style.top = `${Math.max(8, anchor.getBoundingClientRect().top - menu.offsetHeight - 4)}px`;
    (menu.querySelector("input:checked") ?? menu.querySelector("input")).focus();
  }
  function changed() { draw(); onLayer({ color: color === undefined ? undefined : color, hidden: [...hidden], stacked }); }
  /** Colors the network by a layer, by none for null, or by the one that fits for undefined. */
  function layer(id) { color = id; part = undefined; changed(); }

  function drawTools(map) {
    const sign = (label, mark, run) => button(mark, run, { title: label, "aria-label": label });
    keepFocus(tools, () => tools.replaceChildren(
      ...colorsOf(network, state).length || overlaysOf(network).length ? [button(text.layers.title, layersMenu, { class: "layers-button", "aria-haspopup": "menu" })] : [],
      ...map ? [sign(text.zoomIn, "+", zoomIn), sign(text.zoomOut, "−", () => zoomBy(1 / 1.6)), sign(text.fit, "⤢", () => { sought = false; fit(); draw(); })] : []));
  }

  function drawCrumbs() {
    crumbs.hidden = !at.length;
    if (!at.length) { crumbs.replaceChildren(); return; }
    // A blueprint holder often bears the name of its place. The separator can still open that place.
    const repeatsPlace = i => edit && at[i]?.kind === "place" && at[i + 1]?.kind === "node" && at[i].name === at[i + 1].name;
    const inside = at.flatMap(({ name }, i) => {
      if (repeatsPlace(i)) return [];
      const path = at.slice(0, i + 1);
      const separator = repeatsPlace(i - 1) ? button("›", () => go(path.slice(0, -1)),
        { class: "quiet", title: text.backTo(name), "aria-label": text.backTo(name) }) : element("span", { "aria-hidden": "true" }, "›");
      return [separator, i === at.length - 1 ? element("strong", {}, name) : button(name, () => go(path), { class: "quiet" })];
    });
    keepFocus(crumbs, () => crumbs.replaceChildren(button(text.all, () => go([]), { class: "quiet" }), ...inside));
  }

  function draw() {
    cancelAnimationFrame(frame);
    if (!width || !network) return;
    const levelKey = JSON.stringify(at);
    const blocked = !allowedLevels.has(levelKey) && exceedsDrawingBudget();
    if (drawingFallback && (blocked !== !fallback.hidden)) {
      fallback.hidden = !blocked;
      node.classList.toggle("drawing-blocked", blocked);
      if (blocked) {
        marks.replaceChildren();
        fallback.replaceChildren(drawingFallback(), button(text.drawAnyway, () => {
          allowedLevels.add(levelKey);
          draw();
        }));
      }
    }
    if (blocked) { drawTools(false); drawCrumbs(); return; }
    const focused = node.contains(document.activeElement) ? document.activeElement.dataset?.key : null, map = !flat(),
      // A state that has gone leaves only the colors of the network itself, and only where they were chosen.
      layer = coloring(network, state, assigning() !== null ? "as" : rooms && !colorsOf(network, state).some(one => one.id === color) ? null : color,
        layers.defaultColor), paint = layer?.paint(network, part, look.loads);
    canvas.classList.toggle("map", map);
    canvas.classList.toggle("stacked", isStacked());
    canvas.classList.toggle("pale", locked);
    ground.toggleAttribute("hidden", !map);
    credits.hidden = !map;
    drawLegend(layer);
    drawTools(map);
    drawCrumbs();
    if (map) { root.style.height = ""; drawMap(paint, layer?.id); } else drawDiagram(paint, layer?.id);
    if (drag?.item) pull();
    returning = true;
    if (focused) [...node.querySelectorAll("[data-key]")].find(one => one.dataset.key === focused)?.focus({ preventScroll: true });
    returning = false;
    if (seeking) { seeking = false; reveal(); }
    edit?.onDraw?.();
  }
  function redraw() { cancelAnimationFrame(frame); frame = requestAnimationFrame(draw); }
  const paintState = drawingFallback ? redraw : draw;

  // What a person does -------------------------------------------------------------------------------------------
  function pick(drawn) {
    if (assigning() !== null) {
      last = { time: -1e9 };  // Two quick clicks are two marks, and open nothing.
      if (drawn.nodes) edit.onAssign(drawn);
      return;
    }
    chosen = isChosen(drawn) ? null : objectOf(drawn);
    sought = false;
    draw();
    onSelect(chosen, chosen ? drawn : null);
  }
  function go(path) { chosen = null; show(path); onOpen(at); }
  const open = item => go(opened(index, item.path));
  function show(path) {
    const left = at.length > path.length && node.querySelector(":focus-visible") ? tupleKey([at[path.length].kind, at[path.length].name]) : null;
    at = path;
    enter();
    if (width) fit();
    draw();
    if (left) [...marks.querySelectorAll("[data-key]")].find(one => one.dataset.key === left)?.focus({ preventScroll: true });
  }

  const itemOf = target => now.items.find(item => item.key === target.closest?.("[data-key]")?.dataset.key);
  const lineAt = target => [...now.bundles, ...now.cables].find(one => one.key === target.closest?.("[data-key]")?.dataset.key);
  const where = event => { const box = root.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
  // Marks of close cities overlap: the nearest center wins, not the one drawn last.
  const nearest = (x, y) => now.items.filter(item => spots.has(item.key)).map(item => [Math.hypot(x - spots.get(item.key).x, y - spots.get(item.key).y), item]).sort((a, b) => a[0] - b[0])[0][1];
  function under(x, y) {
    let best = null, near = 24;
    for (const item of now.items) {
      const spot = spots.get(item.key);
      if (!spot || item === drag?.item) continue;
      const away = Math.hypot(Math.max(0, Math.abs(x - spot.x) - (spot.width ?? 0) / 2), Math.max(0, Math.abs(y - spot.y) - (spot.height ?? 0) / 2));
      if (away < near) { near = away; best = item; }
    }
    return best;
  }
  /** Draws the line that a person pulls from one mark to another. */
  function pull() {
    const from = spots.get(drag.item.key), over = under(drag.x, drag.y), to = over ? spots.get(over.key) : drag;
    marks.querySelector(".pull")?.remove();
    marks.prepend(svg("line", { class: "pull", x1: from.x, y1: from.y, x2: to.x, y2: to.y }));
    for (const one of marks.querySelectorAll("[data-key]")) one.classList.toggle("target", [over?.key, drag.item.key].includes(one.dataset.key));
  }

  root.addEventListener("pointerdown", event => {
    if (event.button || !network) return;
    // The first click can open a panel beside the drawing, which moves what is under the pointer. The second one still means the same mark.
    if (event.timeStamp - last.time < 450 && Math.hypot(event.clientX - last.at[0], event.clientY - last.at[1]) < 6) {
      const item = now.items.find(one => one.key === last.key);
      last = { time: -1e9 };
      if (item?.inner) { open(item); return; }
    }
    const [x, y] = where(event), item = itemOf(event.target);
    drag = { x, y, from: [x, y], camera: { ...camera }, item: null, start: item && !flat() ? nearest(x, y) : item, line: lineAt(event.target), moved: false };
    root.setPointerCapture(event.pointerId);
  });
  root.addEventListener("pointermove", event => {
    if (!drag) return;
    [drag.x, drag.y] = where(event);
    if (!drag.moved && Math.hypot(drag.x - drag.from[0], drag.y - drag.from[1]) < 5) return;
    drag.moved = true;
    if (drag.start && edit && !locked) { drag.item = drag.start; pull(); return; }
    if (flat()) return;
    const [from, to] = [drag.from, [drag.x, drag.y]].map(([x, y]) => { const [a, , c, d] = stack().routes.matrix; return [(x - c * y / d) / a, y / d]; });
    camera.x = drag.camera.x - (to[0] - from[0]) / camera.scale;
    camera.y = drag.camera.y - (to[1] - from[1]) / camera.scale;
    moved = true;
    sought = false;
    root.classList.add("moving");
    clamp();
    redraw();
  });
  const finish = event => {
    if (!drag) return;
    const done = drag, up = event.type === "pointerup", target = done.item && up ? under(done.x, done.y) : null;
    drag = null;
    root.classList.remove("moving");
    if (done.item) { draw(); if (target) edit.onLink(done.item, target); return; }
    if (done.moved || !up) return;
    if (done.start) { last = { key: done.start.key, time: event.timeStamp, at: [event.clientX, event.clientY] }; pick(done.start); }
    else if (done.line) pick(done.line);
    else {
      if (edit?.onLook?.()) return;
      if (chosen) { chosen = null; draw(); onSelect(null, null); return; }
      edit?.onEmpty({ spot: flat() || isStacked() ? null : toWorld(done.x, done.y), x: done.x, y: done.y });
    }
  };
  root.addEventListener("pointerup", finish);
  root.addEventListener("pointercancel", finish);
  root.addEventListener("wheel", event => {
    if (flat()) return;
    event.preventDefault();
    edit?.onLook?.();
    zoomBy(Math.exp(-event.deltaY * (event.ctrlKey ? 0.012 : 0.0022)), ...flatPoint(...where(event)));
  }, { passive: false });
  // With the keyboard the focus can go to what lies outside the drawing. An SVG element that listens for the focus becomes
  // a Tab stop, so its host listens.
  viewport.addEventListener("focusin", event => { if (!returning && event.target.matches(":focus-visible")) reveal(itemOf(event.target) ?? lineAt(event.target)); });
  root.addEventListener("keydown", event => {
    const item = itemOf(event.target), drawn = item ?? lineAt(event.target);
    if (!drawn || event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    if (event.key === "Enter" && item?.inner && isChosen(item)) open(item); else pick(drawn);
  });

  /** The height with the credits and the buttons over the drawing. A page that gives the drawing its height makes the map higher where they stand below it. */
  function heightWithout() {
    if (!isLow()) return node.clientHeight;
    const { scrollTop } = viewport;
    node.classList.remove("low");
    const found = node.clientHeight;
    node.classList.add("low");
    if (scrollTop) viewport.scrollTop = scrollTop;
    return found;
  }
  function resize() {
    node.classList.toggle("low", heightWithout() < lowMap);
    const change = viewport.clientWidth - width, beside = width && change && page === innerWidth;
    [width, height, page] = [viewport.clientWidth, viewport.clientHeight, innerWidth];
    if (!network || !width) return;
    // A panel that opens beside the map covers a part of it. What a person moved to stays, unless the chosen mark would be hidden.
    if (beside && moved && !flat()) {
      camera.x += change / 2 / camera.scale;
      const spot = now.items.find(isChosen)?.spot, x = spot ? toScreen(spot)[0] : 0;
      if (x > width - 40) camera.x += (x - width + 80) / camera.scale;
    } else if (!moved) fit(); else clamp();
    seeking = sought;
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(node);
  observer.observe(viewport);
  loadLand().then(found => { land = found; draw(); }, () => {});  // Without the outline the network is still there.

  /** Shows another version of the network, as after an edit. The view stays unless `whole` asks for all of it.
   *  A page that has read the network already gives it, and then finds its own records in what is drawn. */
  function replace(next, { whole = false, read = networkOf(next) } = {}) {
    const before = network;
    network = read;
    if (edit) keepLooks(network, whole ? null : before);
    look = readState(state, network, shortFailureCounts);
    credits.replaceChildren(...network.dataSources.map(one => element("span", { class: "credit" }, text.source(one))), credit);
    enter();
    while (at.length && !now.items.length) { at = at.slice(0, -1); enter(); }
    if (whole && width) fit();
    draw();
  }
  replace(view, { read: prepared ?? networkOf(view) });

  return {
    node,
    /** Shows a state on top of the network, or the network alone for null. `state.js` describes it. */
    show(next) { rooms = null; see(next); paintState(); },
    /** Takes away all that belongs to the state, until the next one is there. The drawing and the view do not move. */
    clear() { rooms ??= [legend.offsetHeight, foot.offsetHeight]; see(null); marked = new Set(); paintState(); },
    /** Marks an object, or nothing for null, and brings it into sight unless `find` is false. */
    select(object, { find = true } = {}) { if (!same(object, chosen)) { chosen = object; sought = seeking = find && Boolean(object); paintState(); } },
    /** Keeps a diagram node in sight when a card has changed the room available to the drawing. */
    keepVisible(object) {
      if (!object || !flat()) return;
      const drawn = drawnOf(now, object);
      if (!drawn?.nodes) return;
      if (viewport.clientWidth !== width || viewport.clientHeight !== height) resize();
      reveal(drawn);
    },
    /** Marks links and cables that belong to what is selected, by the keys of `network.js`. */
    mark(keys) { marked = new Set(keys); paintState(); },
    /** Colors the two sides of a boundary: the links across, by the keys of `network.js`, and the nodes of one side. */
    sides({ wires, nodes }) { sides = { wires: new Set(wires), nodes: new Set(nodes) }; paintState(); },
    /** Overlays a measured share and its label on a bundle or group of nodes. */
    measure(next) { measurements = next; paintState(); },
    /** Marks a part of the legend by its id, or none for undefined. */
    part(id) { part = id; draw(); },
    layer(id) { if (id !== color) { color = id; part = undefined; paintState(); } },
    /** Shows or hides what lies over the network: { hidden, stacked } as in `layers`. */
    overlays({ hidden: off = [], stacked: on = false }) { if (on !== stacked || !same([...hidden], off)) { hidden = new Set(off); stacked = on; paintState(); } },
    /** Shows a level: the steps to a place or a family, and none for the whole network. */
    open(path) { if (!same(path, at)) show(path); },
    /** Shows the diagram in place of the map. */
    diagram(on) { if (on !== plain) { plain = on; draw(); } },
    replace,
    /** Makes the drawing pale and lets nothing be pulled, as while the text of the model has an error. */
    lock(on) { if (on !== locked) { locked = on; draw(); } },
    /** Moves to a point, and closer when cities would lie on each other. */
    look(spot) {
      const [x, y] = toScreen(spot), seen = x > 60 && y > 60 && x < width - 60 && y < height - 60;
      if (seen && camera.scale > 6) return;
      moved = true;
      camera = { x: onMap(project(spot)[0], side), y: project(spot)[1], scale: Math.max(camera.scale, 9) };
      clamp();
      draw();
    },
    point: spot => onPlane(stack().links, toScreen(spot)),
    bounds(object) {
      const key = drawnOf(now, object)?.key;
      return key && marks.querySelector(`[data-key="${CSS.escape(key)}"]`)?.getBoundingClientRect();
    },
    /** What the drawing shows now: { at, items, bundles, cables, out, mappable }. */
    get level() { return now; },
    get index() { return index; },
    get chosen() { return chosen; },
    get canvas() { return canvas; },
    destroy() { observer.disconnect(); cancelAnimationFrame(frame); node.remove(); },
  };
}
