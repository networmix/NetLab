// The drawing of a network and of what one case did to it: a map, or rows of sites without coordinates.
// It draws an answer and reports what the person picks; the selection itself lives in the link.
import { element, svgElement } from "./dom.js";
import { absent, distinctTexts, quantityText, unitText } from "./quantity.js";
import { corridorsOf, insetSize, layoutNetwork, placeInsets, placeLabels, planes, scaleBar, shortName, standInRows, stretch } from "./network-layout.js";

// A window narrower than this many km shows no outline: its detail is some kilometers.
const outlineKm = 150;
const largestLoss = 24;
const worse = { up: 0, reduced: 1, down: 2 };

const path = ({ paths }) => paths.map(line => `M${line.join(" ")}`).join("");
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// What failed has a cross: a line has its own, unless it is down only because its end is.
const failed = (line, ends, x, y) => line.state === "down" && !ends.some(end => end.state === "down") ? [cross(x, y)] : [];
const tooltip = (...lines) => svgElement("title", {}, lines.flat().join("\n"));
const cross = (x, y, r = 5) => svgElement("path", { class: "net-cross", d: `M${x - r} ${y - r}l${2 * r} ${2 * r}m0 ${-2 * r}l${-2 * r} ${2 * r}` });
// A line that lost only some of its links keeps that color as an edge around the color of its load.
const wire = (className, { state, load }, d, width) => [
  ...(state === "reduced" && load !== undefined ? [svgElement("path", { class: "net-edge", d, "stroke-width": Number(width) + 4 })] : []),
  svgElement("path", { class: className, d, "stroke-width": width })];
// The stretch of a followed group shows around a line whatever became of it.
const halo = (marked, d, width) => marked ? [svgElement("path", { class: "net-mark", d, "stroke-width": Number(width) + 10 })] : [];
// Sites of one row that do not stand side by side are joined by an arc, the others by a straight line.
const course = (a, b) => {
  const lift = a.row != null && a.row === b.row && a.network === b.network && Math.abs(a.y - b.y) < 1 ? Math.min(46, Math.abs(a.x - b.x) / 4) : 0;
  const at = t => [a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t - 2 * lift * t * (1 - t)];
  return { at, middle: at(.5), d: lift ? `M${a.x} ${a.y}Q${(a.x + b.x) / 2} ${a.y - lift} ${b.x} ${b.y}` : `M${a.x} ${a.y}L${b.x} ${b.y}` };
};
// All edges come before all gaps, so that lines that meet have one outline.
const edges = lines => [["net-corridor", 9], ["net-corridor-inside", 4]].flatMap(([className, more]) =>
  lines.map(([d, width]) => svgElement("path", { class: className, d, "stroke-width": (width + more).toFixed(2) })));
const corridorText = (capacity, load) => load ? distinctTexts(load, capacity).join(" of ") : quantityText(capacity);
const wide = (capacity, most, span = 4) => most ? 1 + span * Math.sqrt(capacity / most) : 1.5;
const titleOf = ({ label, text, omitted: { parts, bundles } }) => [label, ...text,
  ...(parts + bundles ? [`${parts} nodes and ${bundles} connections not drawn`] : [])].join(" · ");

// What a pick keeps: a filter of the objects it stands for, so the list beside the drawing asks for it as it is.
export function createDrawing({ signal, onPick, onOpen }) {
  const canvas = svgElement("svg", { class: "net-canvas", role: "img" });
  const tools = element("div", { class: "net-tools" }, ...[["Zoom in", "+", 1.5], ["Zoom out", "−", 1 / 1.5], ["Show the whole network", "Fit", 0]]
    .map(([label, text, factor]) => {
      const control = element("button", { class: "action", type: "button", "aria-label": label, title: label }, text);
      control.addEventListener("click", () => {
        const scale = factor ? Math.min(40, Math.max(1, camera.scale * factor)) : 1, by = scale / camera.scale;
        camera = scale === 1 ? { x: 0, y: 0, scale } : { x: camera.x * by, y: camera.y * by, scale };
        draw();
      });
      return control;
    }));
  const root = element("div", { class: "net-drawing" }, canvas, tools);
  let view, chosen = {}, targets = new Map();
  let camera = { x: 0, y: 0, scale: 1 };
  // The part of the drawing that only moves with the camera, and where the insides stand from their places.
  let ground, offsets;

  const refsOf = line => line.ends.map(i => view.sites[i].ref);

  // Everything that can be clicked has a number, and the number leads to what a click does.
  function active(node, action) {
    node.setAttribute("data-target", targets.size);
    targets.set(String(targets.size), action);
    return node;
  }

  function drawGround(corridors) {
    const { outline, routes } = view.map, capacity = i => routeCapacity(view, i);
    const lost = new Map(view.routes.map(item => [item.route, item]));
    const { picked } = chosen;
    const line = picked?.sites?.length === 2 && view.lines.find(item => same(refsOf(item), picked.sites));
    const marked = new Set(chosen.marks?.routes ?? (line ? line.routes : picked?.route === undefined ? [] : [picked.route]));
    const most = Math.max(...routes.map((_, i) => capacity(i)));
    const order = routes.map((_, i) => i).sort((a, b) => lost.has(a) - lost.has(b) || marked.has(a) - marked.has(b));
    return svgElement("g", { class: "net-ground" }, svgElement("g", { class: "net-outline" }, ...(outline ? [
      svgElement("path", { class: "net-land", d: outline.land.map(ring => `M${ring.join(" ")}Z`).join("") }),
      svgElement("path", { class: "net-state", d: outline.states.map(arc => `M${arc.join(" ")}`).join("") })] : [])),
    ...edges([...corridors].map(i => [path(routes[i]), wide(capacity(i), most)])),
    ...order.map(i => active(svgElement("g", { class: "net-route", "data-state": lost.has(i) ? "reduced" : "up", "data-load": view.routeLoads?.[i]?.load,
      "data-source": routes[i].source, "data-picked": marked.has(i) ? "" : null },
    tooltip(routeText(view, i)),
    svgElement("path", { class: "net-hit", d: path(routes[i]) }),
    ...halo(chosen.marks && marked.has(i), path(routes[i]), wide(capacity(i), most)),
    ...wire("net-course", { state: lost.has(i) ? "reduced" : "up", load: view.routeLoads?.[i]?.load }, path(routes[i]), wide(capacity(i), most).toFixed(2))),
    () => onPick({ route: i }))),
    ...view.breaks.map(item => svgElement("path", { class: "net-break", d: path(item) })));
  }

  // Points along the routes that are in the window, one for each square of the step.
  function pointsOf(routes, place, width, height, step) {
    const found = new Map();
    for (const line of routes.flatMap(i => view.map.routes[i].paths)) for (let i = 2; i < line.length; i += 2) {
      const [a, b, x, y] = [0, 1, 2, 3].map(k => (k % 2 ? place.y : place.x) + line[i - 2 + k] * place.perKm);
      const steps = Math.min(200, Math.ceil(Math.hypot(x - a, y - b) / step));
      for (let k = 0; k < steps; k += 1) {
        const at = [a + (x - a) * (k + .5) / steps, b + (y - b) * (k + .5) / steps];
        if (at[0] > 0 && at[1] > 0 && at[0] < width && at[1] < height) found.set(at.map(value => Math.round(value / step)).join(), at);
      }
    }
    return found;
  }

  // Where the amount of each corridor may stand, the best first: around the middle of the part that no other corridor
  // runs along. If there is none, only its far end tells it from the others.
  function spotsOf(corridors, place, width, height) {
    const step = 10, near = [-1, 0, 1].flatMap(x => [-1, 0, 1].map(y => [x, y]));
    const lines = corridors.map(({ routes }) => pointsOf(routes, place, width, height, step));
    const own = lines.map(line => [...line].filter(([key]) => {
      const [x, y] = key.split(",").map(Number);
      return !lines.some(other => other !== line && near.some(([dx, dy]) => other.has(`${x + dx},${y + dy}`)));
    }).map(([, point]) => point));
    return corridors.map(({ end }, i) => {
      const mean = axis => own[i].reduce((sum, point) => sum + point[axis], 0) / own[i].length;
      const [x, y] = own[i].length ? [mean(0), mean(1)] : [end.x, end.y];
      const far = ([a, b]) => Math.hypot(a - x, b - y);
      const points = own[i].length ? own[i] : [...lines[i].values()].filter(point => far(point) < 2 * step);
      return { spots: points.sort((a, b) => far(a) - far(b)).slice(0, 12), others: own.flatMap((line, k) => k === i ? [] : line) };
    });
  }

  // The amounts of the corridors, each at the first of its spots with room for it. It stands over or under the line and
  // off the others, or it would seem to be theirs. One without room is left to the table until the drawing is closer.
  function placeAmounts(corridors, marks, width, height) {
    const around = (points, reach) => points.map(([x, y]) => [x - reach, y - reach, x + reach, y + reach]);
    const taken = around(marks.map(({ x, y }) => [x, y]), 7);
    return corridors.flatMap(({ spots, others, capacity, load }) => {
      const boxes = [...taken, ...around(others, 3)];
      for (const side of ["over", "under"]) for (const [x, y] of spots) {
        const [found] = placeLabels([{ x, y, reach: 4, side, label: corridorText(capacity, load) }], width, height, boxes);
        if (!found) continue;
        taken.push(found.box);
        return [found];
      }
      return [];
    });
  }

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!view || !width) return;
    canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const { points, marks, place } = layoutNetwork(view, width, height, camera);
    const layered = chosen.layered && place !== null;
    const plane = planes(width, height, layered);
    const on = (which, spot) => spot.loose ? spot : { ...spot, ...plane[which].at(spot) };
    const shown = marks.map(mark => on("routes", mark));
    const links = layered ? marks.map(mark => on("links", mark)) : shown;
    const upper = points.map(spot => links[marks.indexOf(spot)]);
    const held = chosen.boundary && corridorsOf(view, chosen.boundary, links);
    const room = layered ? height : place?.room ?? height;
    // The local scale is taken at the latitude in the middle of the window.
    const perKm = place && place.perKm * stretch(view.map.projection, (place.room / 2 - place.y) / place.perKm);
    // On a map the routes show the corridors; elsewhere, and between the layers, their lines do.
    const straight = item => layered || !item.routes.length;
    const along = held && !layered ? spotsOf(held.corridors, place, width, room) : [];
    const corridors = (held?.corridors ?? []).map((item, i) => {
      const { d, at } = course(item.from, item.to);
      return { ...item, d, ...straight(item) ? { spots: [.5, .6, .4, .7, .3].map(at), others: [] } : along[i] };
    });
    const labels = placeAmounts(corridors, links, width, room);
    if (!ground) {
      targets = new Map();
      ground = place && drawGround(new Set(corridors.flatMap(item => item.routes)));
      ground?.setAttribute("data-count", targets.size);
    }
    const kept = Number(ground?.getAttribute("data-count") ?? 0);
    targets = new Map([...targets].slice(0, kept));
    const layers = [];
    const put = (...nodes) => layers.push(...nodes);
    if (place) {
      ground.setAttribute("transform", `matrix(${plane.routes.matrix.join(" ")}) translate(${place.x} ${place.y}) scale(${place.perKm})`);
      ground.toggleAttribute("data-close", width / perKm < outlineKm);
      put(layered ? svgElement("g", { "clip-path": "url(#net-lower)" }, ground) : ground);
      if (layered) layers.unshift(...drawPlanes(plane, width, height));
      if (place.room < height && !layered) {
        put(svgElement("rect", { class: "net-strip", x: 0, y: place.room, width, height: height - place.room }));
      }
    }
    const spots = points.map(spot => shown[marks.indexOf(spot)]);
    const ends = demandEnds(marks);
    const insets = layered ? [] : standInsets(shown, spots, width, height);
    const filled = new Set(insets.filter(item => item.whole).map(item => item.mark));

    if (held) put(...held.inside.map(({ x, y }) => svgElement("circle", { class: "net-side", cx: x, cy: y, r: 15 })));
    put(...edges(corridors.filter(straight).map(({ d }) => [d, 3])));
    put(...drawLosses(shown), ...drawLines(upper, layered, place), ...drawDemand(ends, links));
    if (layered) put(...drawUprights(marks, shown, links, ends));
    for (const [index, mark] of shown.entries()) if (!filled.has(mark)) put(drawMark(mark, ends[index]));
    if (layered) for (const [index, mark] of links.entries()) if (!mark.loose) put(drawMark(mark, ends[index]));
    if (place) put(...drawBreaks(marks, spot => on("routes", spot), place));
    // The amounts of the corridors stand first, and the names keep off them.
    const amounts = labels.map(item => item.box);
    put(...drawNames(shown, ends, width, room, insets, filled, layered ? [] : amounts));
    if (layered) put(...drawNames(links, ends, width, height, [], filled, amounts));
    if (place && !layered) {
      const bar = scaleBar(perKm, 110), y = place.room - 12;
      put(svgElement("path", { class: "net-scale", d: `M12 ${y}h${bar.width}` }),
        svgElement("text", { class: "net-label", x: 18 + bar.width, y: y + 4 }, bar.text));
    }
    put(...labels.map(({ left, base, label }) => svgElement("text", { class: "net-label net-amount", x: left, y: base }, label)));
    put(...insets.map(drawInset));
    canvas.replaceChildren(...layers);
  }

  function drawPlanes({ links, routes }, width, height) {
    const outline = points => `M${points.map(({ x, y }) => `${x} ${y}`).join("L")}Z`;
    const corners = plane => [[0, 0], [width, 0], [width, height], [0, height]].map(([x, y]) => plane.at({ x, y }));
    const [upper, lower] = [corners(links), corners(routes)];
    const label = (text, y) => svgElement("text", { class: "net-plane-name", x: 16, y }, text);
    return [svgElement("clipPath", { id: "net-lower" }, svgElement("path", { d: outline(lower) })),
      svgElement("path", { class: "net-plane", d: outline(upper) }), svgElement("path", { class: "net-plane", d: outline(lower) }),
      label("Links", upper[0].y + 14), label("Routes", lower[0].y + 14)];
  }

  // Which marks the chosen demand starts from and goes to.
  function demandEnds(marks) {
    const has = (mark, ends) => mark.sites.some(i => ends.some(end => same(end.ref, view.sites[i].ref)));
    return marks.map(mark => ["from", "to"].filter(side => view.demand && has(mark, view.demand[side])));
  }

  // All that was lost on the way to a place, under everything else. One scale serves all cases of a run.
  function drawLosses(marks) {
    return marks.flatMap(({ x, y, delivery, name }) => {
      const lost = delivery?.lost.approx;
      if (!lost) return [];
      const r = Math.max(4, largestLoss * Math.sqrt(lost / view.losses.scale.approx));
      return [svgElement("circle", { class: "net-lost", cx: x, cy: y, r: r.toFixed(1) }, tooltip(name))];
    });
  }

  // On a map a connection between cities follows its routes, unless the links have a plane of their own.
  function drawLines(points, layered, place) {
    const most = Math.max(...view.lines.map(line => line.capacity ?? 0));
    const marked = new Set(chosen.marks?.lines.map(i => view.lines[i]));
    return [...view.lines].sort((a, b) => worse[a.state] - worse[b.state]).flatMap(line => {
      const [a, b] = line.ends.map(end => points[end]);
      if (!layered && line.routes.length || a === b || a.x === b.x && a.y === b.y) return [];
      const picked = same(chosen.picked?.sites, refsOf(line)) || line.routes.includes(chosen.picked?.route) || marked.has(line);
      const { d, middle } = course(a, b);
      return [active(svgElement("g", { class: "net-line", "data-state": line.state, "data-load": line.load, "data-picked": picked ? "" : null },
        tooltip(line.ends.map(i => view.sites[i].name).join(" ↔ "), line.text),
        svgElement("path", { class: "net-hit", d }),
        ...halo(marked.has(line), d, wide(line.capacity ?? 0, most, 2)),
        ...wire("net-wire", line, d, wide(line.capacity ?? 0, most, 2).toFixed(2)),
        // Without a map a broken piece of the followed group stands on its line, even if other links of it are up.
        ...failed(marked.has(line) && !place && line.state !== "up" ? { state: "down" } : line, line.ends.map(i => view.sites[i]), ...middle)),
      () => onPick({ sites: refsOf(line) }))];
    });
  }

  function drawDemand(ends, marks) {
    const at = side => marks.filter((_, i) => ends[i].includes(side));
    return at("from").flatMap(a => at("to").flatMap(b => {
      if (a === b) return [];
      const bend = { x: (a.x + b.x) / 2 - (b.y - a.y) / 6, y: (a.y + b.y) / 2 + (b.x - a.x) / 6 };
      return [svgElement("path", { class: "net-demand", d: `M${a.x} ${a.y}Q${bend.x} ${bend.y} ${b.x} ${b.y}` })];
    }));
  }

  // The same place on both planes, for the places that the case or the chosen demand is about.
  function drawUprights(marks, lower, upper, ends) {
    const hurt = new Set(view.lines.filter(line => line.state !== "up").flatMap(line => line.ends));
    return marks.flatMap((mark, i) => mark.loose || !(ends[i].length || mark.state !== "up" || mark.sites.some(site => hurt.has(site))) ? []
      : [svgElement("path", { class: "net-upright", d: `M${lower[i].x} ${lower[i].y}V${upper[i].y}` })]);
  }

  function pickOf(mark) {
    return mark.city != null && !mark.loose && mark.sites.length > 1 ? { city: mark.city } : { sites: [view.sites[mark.sites[0]].ref] };
  }

  function drawMark(mark, ends) {
    const { x, y, state, source } = mark, pick = pickOf(mark);
    const sites = mark.sites.length > 1 ? [`${mark.sites.length} sites`] : [];
    const place = source === "estimated" ? ["place estimated from lengths"] : source === "unplaced" ? ["direction unknown"] : [];
    return active(svgElement("g", { class: "net-place", "data-state": state, "data-source": source, "data-ends": ends.join(" ") || null,
      "data-picked": same(pick, chosen.picked) || chosen.marks?.sites.some(site => mark.sites.includes(site)) ? "" : null },
    tooltip(mark.name, sites, mark.text, place),
    svgElement("circle", { class: "net-hit", cx: x, cy: y, r: 12 }),
    svgElement("circle", { class: "net-dot", cx: x, cy: y, r: ends.length ? 6 : 4 }),
    ...(state === "down" ? [cross(x, y, 6)] : [])), () => onPick(pick, true));
  }

  // A break can be shorter than a pixel, so its middle has a cross of a fixed size.
  function drawBreaks(marks, on, place) {
    return view.breaks.flatMap(({ name, paths, city }) => {
      // The inside of a city shows what broke in it.
      if (city != null) return [];
      const line = paths[Math.floor(paths.length / 2)];
      // The middle point, or the middle between two.
      const [a, b] = [2 * Math.floor((line.length / 2 - 1) / 2), 2 * Math.floor(line.length / 4)];
      const { x, y } = on({ x: place.x + (line[a] + line[b]) / 2 * place.perKm, y: place.y + (line[a + 1] + line[b + 1]) / 2 * place.perKm });
      return [svgElement("g", {}, tooltip(`${name}: down`), cross(x, y))];
    });
  }

  // Names that would cover each other are left to the tooltip; those the case is about come first.
  function drawNames(marks, ends, width, height, insets, filled, others) {
    const side = { from: " · from", to: " · to" };
    const weight = i => ends[i].length ? 0 : marks[i].state !== "up" || marks[i].delivery?.lost.approx ? 1 : 2;
    const named = marks.map((mark, i) => ({ ...mark, weight: weight(i), reach: 4,
      label: shortName(mark.label) + ends[i].map(end => side[end]).join("") }))
      .filter((mark, i) => !filled.has(marks[i])).sort((a, b) => a.weight - b.weight);
    const taken = [...others, ...insets.map(({ left, top, width: w, height: h }) => [left - 4, top - 18, left + w + 4, top + h + 2])];
    return placeLabels(named, width, height, taken).map(({ left, base, label, weight: first }) =>
      svgElement("text", { class: "net-label", x: left, y: base, "data-first": first === 0 ? "" : null }, label));
  }

  // Insides stand beside their places and keep that distance while the camera moves.
  function standInsets(marks, points, width, height) {
    const insets = view.insets.map((inset, index) => {
      const at = inset.city == null ? points[view.sites.findIndex(site => same(site.ref, inset.ref))]
        : marks.find(mark => mark.city === inset.city && !mark.loose);
      return at && { ...inset, index, ...insetSize(inset), title: titleOf(inset), x: at.x, y: at.y, mark: at };
    }).filter(Boolean);
    // Sites that no link joins are nothing but their insides, so these take the window.
    if (view.map.layout !== "map" && !view.lines.length) {
      const each = width / Math.max(1, marks.length);
      return insets.map(inset => {
        const size = { width: Math.min(each - 32, 900), height: height - 76, round: false };
        return { ...inset, ...size, left: inset.x - size.width / 2, top: inset.y - size.height / 2 + 8, whole: true };
      });
    }
    const key = JSON.stringify([camera.scale, width, height, insets.map(inset => inset.ref)]);
    if (offsets?.key !== key) {
      const spots = placeInsets(insets, marks, width, height, [[width - 140, 0, width, 48]]);
      offsets = { key, by: spots.map((spot, i) => spot && { left: spot.left - insets[i].x, top: spot.top - insets[i].y }) };
    }
    return insets.flatMap((inset, i) => offsets.by[i]
      ? [{ ...inset, left: inset.x + offsets.by[i].left, top: inset.y + offsets.by[i].top }] : []);
  }

  function drawInset(inset) {
    const { ref, title, parts, bundles, index, left, top, width, height, round, whole, x, y } = inset;
    const middle = { x: left + width / 2, y: top + height / 2 };
    const inner = round ? [left + 8, top + 34, left + width - 8, top + height - 38]
      : [left + 22, top + 24, left + width - 22, top + height - 28];
    const at = standInRows(parts, inner);
    const most = Math.max(...bundles.map(bundle => bundle.capacity));
    const close = active(svgElement("g", { class: "net-close" }, tooltip("Close"),
      svgElement("circle", { cx: round ? left + width - 14 : left + width, cy: round ? top + 14 : top, r: 8 }),
      cross(round ? left + width - 14 : left + width, round ? top + 14 : top, 3)), () => onOpen(ref, false));
    const marked = new Set(chosen.marks?.insets[index]?.map(i => bundles[i]));
    const lines = [...bundles].sort((a, b) => worse[a.state] - worse[b.state]).map(bundle => {
      const [a, b] = bundle.ends.map(end => at[end]);
      const arc = parts[bundle.ends[0]].row != null && parts[bundle.ends[0]].row === parts[bundle.ends[1]].row && Math.abs(a.x - b.x) > 1.5 * width / parts.length;
      const lift = arc ? Math.min(30, Math.abs(a.x - b.x) / 4) : 0;
      const d = `M${a.x} ${a.y}Q${(a.x + b.x) / 2} ${(a.y + b.y) / 2 - lift} ${b.x} ${b.y}`;
      const pick = { sites: bundle.ends.map(end => parts[end].ref) };
      return active(svgElement("g", { class: "net-line", "data-state": bundle.state, "data-load": bundle.load, "data-picked": same(pick, chosen.picked) || marked.has(bundle) ? "" : null },
        tooltip(bundle.ends.map(end => parts[end].label).join(" ↔ "), bundle.text), svgElement("path", { class: "net-hit", d }),
        ...halo(marked.has(bundle), d, wide(bundle.capacity, most) * .6),
        ...wire("net-wire", bundle, d, (wide(bundle.capacity, most) * .6 + .6).toFixed(2)),
        ...failed(bundle, bundle.ends.map(end => parts[end]), (a.x + b.x) / 2, (a.y + b.y) / 2 - lift / 2)),
      () => onPick(ref.kind === "city" ? pick : { sites: [ref] }));
    });
    const dots = parts.map((part, i) => {
      const { x: cx, y: cy } = at[i];
      return active(svgElement("g", { class: "net-place", "data-state": part.state, "data-ends": part.ends.join(" ") || null,
        "data-picked": same({ sites: [part.ref] }, chosen.picked) ? "" : null },
      tooltip(part.name, part.text), svgElement("circle", { class: "net-hit", cx, cy, r: 9 }),
      svgElement("circle", { class: "net-dot", cx, cy, r: part.ends.length ? 5.5 : 4 }),
      ...(part.state === "down" ? [cross(cx, cy, 6)] : [])),
      () => ref.kind === "city" && part.nodes > 1 ? onOpen(part.ref, true, ref) : onPick({ sites: [ref.kind === "city" ? part.ref : ref] }));
    });
    // Names stand under their dots, where a row is not too dense for them.
    const names = placeLabels(parts.map((part, i) => ({ ...at[i], reach: 4, label: shortName(part.label, 12) })),
      left + width, top + height).map(({ left: from, base, label: name }) => svgElement("text", { class: "net-label", x: from, y: base }, name));
    return svgElement("g", { class: "net-inset", "data-state": joint(parts, bundles) },
      ...(whole ? [] : [svgElement("path", { class: "net-leader", d: leader(middle, { x, y }, width, height, round) })]),
      svgElement("rect", { class: "net-inside", x: left, y: top, width, height, rx: round ? width / 2 : 10 }),
      svgElement("text", { class: "net-title", x: middle.x, y: top - 7 },
        title),
      ...lines, ...dots, ...names, ...(whole ? [] : [close]));
  }

  const joint = (parts, bundles) => [...parts, ...bundles].some(item => item.state !== "up") ? "reduced" : "up";

  // The line from a place to the edge of the drawing of its inside.
  function leader(middle, { x, y }, width, height, round) {
    const dx = x - middle.x, dy = y - middle.y, far = Math.hypot(dx, dy) || 1;
    const reach = round ? width / 2 / far : Math.min(width / 2 / Math.abs(dx || 1e-9), height / 2 / Math.abs(dy || 1e-9));
    return reach >= 1 ? "" : `M${middle.x + dx * reach} ${middle.y + dy * reach}L${x} ${y}`;
  }

  let grip, dragged = false;
  canvas.addEventListener("click", event => {
    if (dragged) return;
    const target = event.target.closest("[data-target]")?.getAttribute("data-target");
    if (target === undefined) onPick(undefined);
    else targets.get(target)();
  });
  canvas.addEventListener("pointerdown", event => {
    dragged = false;
    if (event.button === 0) grip = { x: event.clientX - camera.x, y: event.clientY - camera.y, id: event.pointerId };
  });
  canvas.addEventListener("pointermove", event => {
    if (grip?.id !== event.pointerId) return;
    const x = event.clientX - grip.x, y = event.clientY - grip.y;
    if (!dragged && Math.hypot(x - camera.x, y - camera.y) < 4) return;
    if (!dragged) canvas.setPointerCapture(event.pointerId);
    dragged = true;
    camera = { ...camera, x, y };
    draw();
  });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => { grip = undefined; });
  const size = new ResizeObserver(draw);
  size.observe(canvas);
  signal?.addEventListener("abort", () => size.disconnect(), { once: true });

  return {
    root,
    // choice is { picked, marks, layered, boundary }, where marks are positions in the view and a boundary has its lines of text. fresh starts from the whole network, as for another record.
    show(next, choice, fresh) {
      if (fresh) camera = { x: 0, y: 0, scale: 1 };
      view = next;
      chosen = choice;
      ground = undefined;
      canvas.setAttribute("aria-label", ["Network", ...view.text, ...choice.boundary?.lines ?? []].join(". "));
      draw();
    },
    clear() {
      view = ground = undefined;
      canvas.replaceChildren();
      canvas.setAttribute("aria-label", "Network");
    },
  };
}

export const sign = (className, text, ...shapes) => element("li", {},
  svgElement("svg", { class: `net-sign ${className}`, viewBox: "0 0 20 14", "aria-hidden": "true" }, ...shapes), text);

// The signs that a network has with and without a case.
export function drawingKey(view) {
  const estimated = view.map.layout === "map" && (view.map.routes.some(route => route.source !== "stated") || view.sites.some(site => site.source === "estimated"));
  return [...(view.demand ? [sign("net-sign-from", "from", svgElement("circle", { class: "net-from", cx: 10, cy: 7, r: 4.5 })),
    sign("net-sign-to", "to", svgElement("circle", { class: "net-to", cx: 10, cy: 7, r: 5.5 }))] : []),
  element("li", {}, "width: capacity"),
  ...(estimated ? [sign("net-sign-guess", "place estimated from lengths", svgElement("path", { class: "net-guess", d: "M1 7h18" }))] : [])];
}

export function undrawnText({ omitted }) {
  const parts = [[omitted.sites, "sites"], [omitted.lines, "connections"]].filter(([count]) => count);
  return parts.length ? `not drawn: ${parts.map(([count, name]) => `${count} ${name}`).join(", ")}` : "";
}

// What a pick stands for: its name, its text and the picks of its parts.
export function describePick(view, picked) {
  const refsOf = line => line.ends.map(i => view.sites[i].ref);
  const { sites, city: index, route, query, down, failed } = picked;
  const line = sites?.length === 2 && view.lines.find(item => same(refsOf(item), sites));
  const site = sites?.length === 1 && view.sites.find(item => same(item.ref, sites[0]));
  const city = index === undefined ? undefined : view.cities[index];
  return {
    title: site?.name ?? city?.name ?? (sites ? sites.map(item => item.id).join(" ↔ ")
      : route !== undefined ? "Shared route" : down || failed ? "Failed links" : `Found by “${query}”`),
    text: site?.text ?? line?.text ?? city?.text ?? (route === undefined ? [] : routeText(view, route)),
    parts: city ? view.sites.filter(item => item.city === index).map(item => ({ name: item.name, text: item.text, picked: { sites: [item.ref] } }))
      : route === undefined ? []
        : view.lines.filter(item => item.routes.includes(route)).map(item =>
          ({ name: item.ends.map(i => view.sites[i].name).join(" ↔ "), text: item.text, picked: { sites: refsOf(item) } })),
  };
}

// The place whose inside a pick can show, if it has one.
export function placeOf(view, { city, sites }) {
  if (city !== undefined) return { kind: "city", id: city };
  const site = sites?.length === 1 && view.sites.find(item => same(item.ref, sites[0]));
  return site && site.nodes > 1 ? site.ref : undefined;
}

// The places that are open after one more opens or closes. An opened site of a city takes the place of
// the city, which its Close gives back.
export function openedAfter(view, ref, opens, from) {
  const others = view.insets.map(inset => inset.ref).filter(item => !same(item, ref) && !same(item, from));
  if (opens) return [...others, ref];
  const site = ref.kind !== "city" && view.sites.find(item => same(item.ref, ref));
  return site && site.city != null && view.sites.filter(item => item.city === site.city).length > 1
    ? [...others, { kind: "city", id: site.city }] : others;
}

// How many links pass an object, and what they carry.
export function passingText({ text, capacity, unit }) {
  return capacity ? `${text} · capacity ${quantityText({ exact: null, approx: capacity, unit }, "number", true)}` : text;
}

// The load of the fullest link beside what the case leaves of its capacity, and its whole capacity if that differs.
// A drain or a drop closes a link whose circuits still work: they stand apart from the capacity left.
export function loadText({ load, capacity, physical, configured, utilization }) {
  const unit = unitText(load.unit);
  if (absent(utilization)) return physical.exact === "0/1" ? "link load: unavailable, no capacity left"
    : `link load: unavailable, closed to traffic, ${quantityText(physical)} ${unit} physically left`;
  const [used, left, whole] = distinctTexts(load, capacity, configured);
  return `fullest link: ${used} of ${left} ${unit} (${quantityText(utilization, "percent")})${capacity.exact === configured.exact ? "" : `, ${whole} ${unit} configured`}`;
}

// The map is that of the model, and the view has the capacities that campaigns have given links by then.
const routeCapacity = (view, index) => view.route_capacities?.[index] ?? view.map.routes[index].capacity;

// What a shared route carries, in the words of the answer.
export function routeText(view, index) {
  const { links } = view.map.routes[index], capacity = routeCapacity(view, index);
  const lost = view.routes.find(item => item.route === index);
  const rate = amount => quantityText({ exact: null, approx: amount, unit: view.unit }, "number", true);
  return [...(lost ? lost.text ? [lost.text].flat() : [] : [`${links} ${links === 1 ? "link" : "links"}`]),
    lost?.down ? `capacity ${rate(capacity)}, ${rate(lost.down)} of it down` : `capacity ${rate(capacity)}`,
    ...(view.routeLoads?.[index]?.text ?? [])];
}
