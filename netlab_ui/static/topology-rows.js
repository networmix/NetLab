// Declared rows of a logical layer (VIS-SPEC П3, П5, В1–В5). One column per level, group blocks in model order,
// a step and corridor chosen before Fit from the measured text, one bend profile per corridor and complete blocks
// drawn as one band. Lengths are CSS px at the planned scale; the module has no DOM.

const halfRoot3 = Math.sqrt(3) / 2;
// Screen directions of the plan axes for each projection; the plan keeps its axes, isometric matches topology.js.
export const rowAxes = { plan: { x: [1, 0], y: [0, 1] }, isometric: { x: [halfRoot3, .5], y: [-halfRoot3, .5] } };

// A 12 px label has 14 px letters; a side label box starts 13 px from its node centre and keeps 3 px padding.
// Lines of one text block stand 18 px apart, the height of a label box.
const textHeight = 14, sideGap = 13, labelPad = 3, lineStep = 18;
// The widest wire stroke in styles.css is the one of a wire under the pointer or in focus, so nodes stay clear of
// wires in every state. Labels keep clear of the selected stroke.
export const widestWire = 5;
const wireStroke = 4, nodeStroke = 1.75;
const maxStep = 74, maxCorridor = 168, partGap = 24;

// Without any declared tier, a component whose nodes all have one of these roles, and not all the same one,
// is drawn in this order.
const closRoles = ["superspine", "spine", "leaf"];

// Columns from declarations, top first: tiers when every node has one, Clos roles when no node has a tier.
// Present levels only, so tiers 1 and 3 are adjacent; a column keeps the model order. Otherwise null.
// Tiers from 2^53 arrive as decimal strings, so levels compare as BigInt.
export function declaredColumns(members) {
  const roles = new Set(members.map(node => node.role));
  const level = members.every(node => node.tier != null) ? node => BigInt(node.tier)
    : roles.size > 1 && members.every(node => node.tier == null && closRoles.includes(node.role))
      ? node => BigInt(closRoles.indexOf(node.role)) : null;
  if (!level) return null;
  const columns = new Map();
  for (const node of members) {
    const key = level(node);
    if (!columns.has(key)) columns.set(key, []);
    columns.get(key).push(node.id);
  }
  return [...columns.keys()].sort((a, b) => a < b ? -1 : a > b ? 1 : 0).map(key => columns.get(key));
}

// Connected parts in model order, the part of start first, as breadth-first ranks from the first node. A part
// with declared levels uses them instead. Parts that share a group are one part when their members together have
// declared levels, so a group gets one block and one frame. Null when no part has declared levels: such a layer
// has no rows.
export function rowParts(nodes, edges, start) {
  const order = new Map(nodes.map((node, index) => [node.id, index]));
  const neighbours = new Map(nodes.map(({ id }) => [id, new Set()]));
  for (const { from, to } of edges) {
    neighbours.get(from).add(to);
    neighbours.get(to).add(from);
  }
  const visited = new Set();
  const components = [];
  for (const root of neighbours.has(start) ? [start, ...neighbours.keys()] : neighbours.keys()) {
    if (visited.has(root)) continue;
    const ranks = [];
    const queue = [[root, 0]];
    visited.add(root);
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const [id, rank] = queue[cursor];
      (ranks[rank] ??= []).push(id);
      for (const next of neighbours.get(id)) {
        if (visited.has(next)) continue;
        visited.add(next);
        queue.push([next, rank + 1]);
      }
    }
    components.push({ members: queue.map(([id]) => nodes[order.get(id)]), ranks });
  }
  const parent = components.map((_, index) => index);
  const root = index => parent[index] === index ? index : (parent[index] = root(parent[index]));
  const holder = new Map();
  components.forEach(({ members }, index) => {
    for (const { group } of members) {
      if (!group) continue;
      if (holder.has(group)) parent[root(index)] = root(holder.get(group));
      else holder.set(group, index);
    }
  });
  const sets = new Map();
  components.forEach((component, index) => sets.set(root(index), [...sets.get(root(index)) ?? [], component]));
  const sorted = list => list.sort((a, b) => order.get(a.id) - order.get(b.id));
  const parts = [];
  for (const list of sets.values()) {
    const declared = list.length > 1 && declaredColumns(sorted(list.flatMap(({ members }) => members)));
    if (declared) {
      parts.push({ columns: declared, declared: true });
      continue;
    }
    for (const { members, ranks } of list) {
      const own = declaredColumns(sorted([...members]));
      parts.push({ columns: own ?? ranks, declared: Boolean(own) });
    }
  }
  return parts.some(part => part.declared) ? parts : null;
}

function unit([x, y]) {
  const length = Math.hypot(x, y);
  return [x / length, y / length];
}

function normal(axes, along) {
  const [x, y] = axes[along];
  return unit([-y, x]);
}

// Screen room of a horizontal text box w × h across lines that run along one plan axis (PLACEMENT §2.4).
export function textRoom(axes, along, w, h = textHeight) {
  const [nx, ny] = normal(axes, along);
  return (w + 3) * Math.abs(nx) + (h + 3) * Math.abs(ny) + 4;
}

// The plan length along step that moves a point the screen distance room across lines along the other axis.
export function planLength(axes, along, step, room) {
  const [nx, ny] = normal(axes, along);
  const [sx, sy] = axes[step];
  return room / Math.abs(sx * nx + sy * ny);
}

// The least screen length of one plan unit, so a plan distance d is at least d times this on screen.
function shrink({ x: [a, c], y: [b, d] }) {
  const t = a * a + b * b + c * c + d * d, det = a * d - b * c;
  return Math.sqrt((t - Math.sqrt(Math.max(0, t * t - 4 * det * det))) / 2);
}

// Screen node radius for a row step, and the plan distances that keep wires clear of foreign centres (П7).
export function rowSizes(axes, step) {
  const sigma = shrink(axes);
  const radius = Math.min(6, Math.max(4, sigma * step / 3));
  const clear = (radius + widestWire / 2 + 1) / sigma;
  return { sigma, radius, clear, stub: clear + 1.5 / sigma };
}

// A step keeps 8 px nodes, their strokes and 2 px between them along the projected column.
const minStep = axes => (8 + nodeStroke + 2) / Math.hypot(...axes.y);

// Group blocks of one part. Columns that share a group form a cluster; a cluster stacks its blocks in model order
// and aligns a group across its columns. A node outside every drawn group with two members is a block of its own.
export function partBlocks(part, groupOf, order) {
  const columnOf = new Map(part.columns.flatMap((column, index) => column.map(id => [id, index])));
  const parent = part.columns.map((_, index) => index);
  const root = index => parent[index] === index ? index : (parent[index] = root(parent[index]));
  const keyColumn = new Map();
  for (const [id, column] of columnOf) {
    const key = groupOf(id);
    if (key === null) continue;
    if (keyColumn.has(key)) parent[root(column)] = root(keyColumn.get(key));
    else keyColumn.set(key, column);
  }
  const blocks = new Map();
  for (const id of [...columnOf.keys()].sort((a, b) => order.get(a) - order.get(b))) {
    const column = columnOf.get(id);
    const key = groupOf(id) ?? `node:${id}`;
    if (!blocks.has(key)) blocks.set(key, { key, group: groupOf(id), cluster: root(column), members: new Map() });
    const members = blocks.get(key).members;
    if (!members.has(column)) members.set(column, []);
    members.get(column).push(id);
  }
  for (const block of blocks.values()) {
    const columns = [...block.members.keys()];
    block.first = Math.min(...columns);
    block.last = Math.max(...columns);
    block.rows = Math.max(...[...block.members.values()].map(ids => ids.length));
  }
  return [...blocks.values()];
}

export function pairKey(a, b) {
  return JSON.stringify(a < b ? [a, b] : [b, a]);
}

// A band needs two contiguous rows of at least two nodes, six pairs or more and exactly one configured wire per
// pair with no parallel anywhere in the model. The wires must agree on their directions, their state must be
// readable as counts and, where a load scope is read, every direction must have its row.
function completeBlock(left, right, graph, wiresByPair) {
  if (left.length < 2 || right.length < 2 || left.length * right.length < 6) return null;
  const wires = [];
  for (const a of left) {
    for (const b of right) {
      const pair = pairKey(a, b);
      const found = wiresByPair.get(pair) ?? [];
      if (found.length !== 1 || graph.parallels.has(pair)) return null;
      wires.push(found[0]);
    }
  }
  const lefts = new Set(left);
  const counts = new Set(wires.map(edge => edge.directions.length));
  if (counts.size !== 1) return null;
  const [count] = counts;
  const forward = new Set(wires.map(edge => edge.directions.every(([sender]) => lefts.has(sender))));
  if (count === 1 && forward.size !== 1) return null;
  const states = new Set(wires.map(edge => edge.state));
  if (states.has(null) && states.size > 1 || [...states].some(state => ![null, "up", "down", "partial"].includes(state))) {
    return null;
  }
  const load = graph.load;
  if (load?.rows && !wires.every(edge => edge.directions.every(([, , key]) => load.rows.has(key)))) return null;
  const pairs = wires.length;
  const lines = [`${left.length} × ${right.length}, all ${pairs} pairs`];
  const facts = [count === 2 ? "both directions" : forward.has(true) ? "one direction →" : "one direction ←"];
  if (!states.has(null)) {
    const down = wires.filter(edge => edge.state === "down").length;
    const partial = wires.filter(edge => edge.state === "partial").length;
    const other = wires.filter(edge => edge.affected && edge.state !== "down" && edge.state !== "partial").length;
    facts.push(...down || partial || other ? [down ? `${down} down` : "", partial ? `${partial} partial` : "", other ? `${other} other` : ""].filter(Boolean)
      : ["all up"]);
  }
  const causes = wires.filter(edge => graph.countedCauses?.has(edge.id)).length;
  if (causes) facts.push(`${causes} ${causes === 1 ? "cause" : "causes"}`);
  lines.push(facts.join(" · "));
  if (load) {
    const directions = wires.flatMap(edge => edge.directions.map(([, , key]) => key));
    lines.push(load.rows ? `load on ${directions.filter(key => load.rows.get(key)).length} of ${directions.length} directions`
      : `load ${load.status}`);
  }
  return { left, right, wires: new Set(wires.map(edge => edge.id)), lines };
}

// Bands of one declared part: a complete pair of adjacent levels first; otherwise complete rows of one group
// across the pair, where the frame shows every member of the group.
export function partBands(part, blocks, graph, wiresByPair) {
  if (!part.declared) return [];
  const bands = [];
  for (let column = 0; column + 1 < part.columns.length; column++) {
    const whole = graph.mode === "full" && completeBlock(part.columns[column], part.columns[column + 1], graph, wiresByPair);
    if (whole) {
      bands.push({ ...whole, column, block: null });
      continue;
    }
    for (const block of blocks) {
      const left = block.members.get(column), right = block.members.get(column + 1);
      const group = block.group && graph.groups.get(block.group);
      if (!left || !right || !(graph.mode === "full" || group?.total === group?.shown)) continue;
      const found = completeBlock(left, right, graph, wiresByPair);
      if (found) bands.push({ ...found, column, block });
    }
  }
  return bands;
}

// Sizes of a part for a step and corridor: rooms for outer labels and for headings, block extents in rows.
function partShape(part, blocks, bands, metrics, step, corridor) {
  const { axes } = metrics;
  const { radius, sigma } = rowSizes(axes, step);
  const last = part.columns.length - 1;
  const outer = width => planLength(axes, "y", "x", sideGap + textRoom(axes, "y", width + 2 * labelPad));
  const across = (width, lines = 1) => planLength(axes, "y", "x", textRoom(axes, "y", width + 2 * labelPad, lines * lineStep - 3));
  // The texts of a frame, or of a band without one, stand as one block of lines, so a slanted projection pays half
  // the widest line once instead of once per line.
  const block = (width, lines) => planLength(axes, "x", "y", textRoom(axes, "x", width + 2 * labelPad, lines * lineStep - 3));
  const edge = (radius + 4) / sigma;
  // Rooms come from the widest text of each kind at the same place in every part with as many columns, so parts
  // that differ only in names have one shape and stay translations of each other. A row of horizontal text across a slanted projection costs about
  // half the text width in height.
  const { widths } = metrics;
  // Half a text row for the widest member name keeps member labels inside their frame (11 px on the plan).
  const margin = planLength(axes, "x", "y", textRoom(axes, "x", widths.member + 2 * labelPad) / 2);
  const count = part.columns.length;
  let left = outer(widths.caption.get(`0 ${count}`)), right = last ? outer(widths.caption.get(`${last} ${count}`)) : 0;
  const heads = new Map(), widen = new Map();
  for (const block of blocks) {
    if (block.group === null) continue;
    const texts = [widths.heading.get(`${block.first} ${block.last} ${count}`)];
    for (const band of bands) if (band.block === block) texts.push(...band.lines.map((_, index) => widths.lines[index]));
    heads.set(block, texts);
  }
  // A heading row spans its frame; a frame at an outer column reaches over the room for outer labels. A frame of
  // one outer column keeps its text in that room, clear of the wires that leave the column.
  for (const [block, texts] of heads) {
    const need = across(Math.max(...texts), texts.length);
    if (block.first === block.last && (block.first === 0 || block.last === last)) {
      if (block.first === 0) left = Math.max(left, need);
      else right = Math.max(right, need);
      continue;
    }
    const span = (block.last - block.first) * corridor + (block.first ? edge : left) + (block.last < last ? edge : right);
    if (need <= span) continue;
    if (block.last === last) right += need - span;
    else if (block.first === 0) left += need - span;
    // A frame between outer columns widens on both sides for its heading, within half of each corridor.
    else widen.set(block, (need - span) / 2);
  }
  for (const [item] of heads) {
    // Include the free half of either adjoining corridor in the frame, even when
    // the other side of the block already reaches the edge of the canvas.
    if (item.first || item.last < last) {
      const room = Math.min(outer(widths.member), corridor / 2 - 1);
      widen.set(item, Math.max(widen.get(item) ?? 0, room - edge));
    }
  }
  const invalid = [...widen.values()].some(extra => edge + extra > corridor / 2);
  const wholeRows = bands.filter(band => !band.block)
    .map(band => [block(Math.max(...band.lines.map((_, index) => widths.lines[index])), band.lines.length)]);
  const top = wholeRows.flat().reduce((sum, height) => sum + height, 0);
  const gap = 4 / sigma;
  const clusters = new Map();
  for (const item of blocks) {
    const framed = item.group !== null;
    const texts = heads.get(item) ?? [];
    const rows = framed ? [block(Math.max(...texts), texts.length)] : [];
    const text = rows.reduce((sum, value) => sum + value, 0);
    // The text block sits at the top of the frame; a margin of half a label keeps member labels inside it.
    const height = (item.rows - 1) * step + (framed ? text + 2 * margin : step);
    const list = clusters.get(item.cluster) ?? [];
    list.push({ block: item, rows, lines: texts.length, height, head: framed ? text + margin : step / 2 });
    clusters.set(item.cluster, list);
  }
  let height = 0;
  for (const list of clusters.values()) {
    let total = 0;
    list.forEach((item, index) => {
      if (index && (item.block.group !== null || list[index - 1].block.group !== null)) total += gap;
      item.offset = total;
      total += item.height;
    });
    list.total = total;
    height = Math.max(height, total);
  }
  return { left, right, top, clusters, height: top + height, width: left + last * corridor + right, wholeRows, edge, margin,
    widen, invalid };
}

export function project(axes, [x, y]) {
  return [x * axes.x[0] + y * axes.y[0], x * axes.x[1] + y * axes.y[1]];
}

export function unproject({ x: [a, c], y: [b, d] }, [u, v]) {
  const det = a * d - b * c;
  return [(d * u - b * v) / det, (a * v - c * u) / det];
}

// Parts side by side or stacked on screen: each part is moved in the plan so its projected box takes the next
// place, so on the isometric surface stacked parts lie one below the other, not along a slanted axis.
function arrangement(shapes, stacked, axes) {
  const boxes = shapes.map(({ width, height }) => {
    const points = [[0, 0], [width, 0], [width, height], [0, height]].map(point => project(axes, point));
    const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
    return { left: Math.min(...xs), top: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) };
  });
  const sum = key => boxes.reduce((total, box) => total + box[key], 0) + partGap * (boxes.length - 1);
  const most = key => Math.max(...boxes.map(box => box[key]));
  const width = stacked ? most("width") : sum("width"), height = stacked ? sum("height") : most("height");
  let cursor = 0;
  const offsets = boxes.map(box => {
    const at = stacked ? [(width - box.width) / 2, cursor] : [cursor, (height - box.height) / 2];
    cursor += (stacked ? box.height : box.width) + partGap;
    return unproject(axes, [at[0] - box.left, at[1] - box.top]);
  });
  return { width, height, offsets };
}

// Picks the step, the corridor and side by side or stacked parts. The canvas grows from its base height until
// every node has a text row, past the visible height if need be; the
// layout with the most room for text within it wins. With nothing fitting the width, the comfortable step
// overflows and the canvas scrolls (В1).
function chooseSizes(parts, blocks, bands, metrics, room) {
  const { axes, measure } = metrics;
  const lines = bands.flat().map(band => band.lines);
  const most = (map, key, value) => map.set(key, Math.max(map.get(key) ?? 0, value));
  const widths = { caption: new Map(), heading: new Map(),
    member: Math.max(0, ...blocks.flat().filter(block => block.group !== null).flatMap(block => [...block.members.values()].flat())
      .map(metrics.caption)),
    lines: [0, 1, 2].map(index => Math.max(0, ...lines.filter(list => list[index]).map(list => measure(list[index])))) };
  parts.forEach((part, index) => {
    const count = part.columns.length;
    for (const column of [0, count - 1]) for (const id of part.columns[column]) most(widths.caption, `${column} ${count}`, metrics.caption(id));
    for (const block of blocks[index]) {
      if (block.group !== null) most(widths.heading, `${block.first} ${block.last} ${count}`, metrics.heading(block.group));
    }
  });
  metrics = { ...metrics, widths };
  const sigma = shrink(axes);
  // The comfortable step gives every node a text row and is the least step: node names are content (В2).
  const comfortable = Math.max(minStep(axes), 21 / Math.abs(axes.y[1]));
  const steps = [];
  for (let step = Math.max(maxStep, comfortable); step > comfortable; step /= 1.06) steps.push(step);
  steps.push(comfortable);
  const corridors = step => {
    const { stub } = rowSizes(axes, step);
    const least = 2 * stub + 4 / sigma;
    const list = [];
    for (let corridor = maxCorridor; corridor > least; corridor /= 1.08) list.push(corridor);
    list.push(least);
    return list;
  };
  const layouts = [];
  const evaluate = (stacked, step, corridor) => {
    const shapes = parts.map((part, index) => partShape(part, blocks[index], bands[index], metrics, step, corridor));
    const { width, height, offsets } = arrangement(shapes, stacked, axes);
    return { stacked, step, corridor, shapes, offsets, width, height, invalid: shapes.some(shape => shape.invalid) };
  };
  for (const stacked of parts.length > 1 ? [false, true] : [false]) {
    for (const step of steps) {
      for (const corridor of corridors(step)) {
        const item = evaluate(stacked, step, corridor);
        if (item.width > room.width || item.invalid) continue;
        layouts.push(item);
        break;
      }
    }
  }
  // Nothing fits the width: the canvas scrolls (В1). The comfortable step keeps a text row for every node, with the
  // narrowest corridor and the narrower of side by side or stacked parts; its text stays whole.
  if (!layouts.length) {
    return (parts.length > 1 ? [false, true] : [false]).map(stacked => evaluate(stacked, comfortable, corridors(comfortable).at(-1)))
      .sort((a, b) => a.width - b.width)[0];
  }
  // Reserve space for the nodes. An unplaceable wire name goes in the answer or the selection row.
  const target = Math.max(room.base, Math.min(...layouts.map(item => item.height)));
  const fitting = layouts.filter(item => item.height <= target);
  const space = item => Math.min(item.step, item.corridor);
  return fitting.sort((a, b) => space(b) - space(a) || a.height - b.height)[0];
}

function lerp(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

// A polyline as cubic pieces with control points on its segments, so the drawing and splitting code takes it.
export function cubicPath(points) {
  const path = [points[0]];
  for (let i = 1; i < points.length; i++) path.push(lerp(points[i - 1], points[i], 1 / 3), lerp(points[i - 1], points[i], 2 / 3), points[i]);
  return path;
}

// One profile for all wires of a corridor (В2 of M2): straight when every straight wire clears the nearest
// neighbour of both ends, otherwise bends at x0 + e and x1 − e on shared abscissae. The first and last segments
// stay below the slope that clears a neighbour one step away, and the middle segment keeps e from both columns,
// so no wire comes nearer than the clearance to a foreign centre. Order at both abscissae matches the ends, so two
// wires cross only when their ends are interleaved, and no two wires share a segment.
function corridorRoutes(wires, step, sizes) {
  const { clear, stub } = sizes;
  const slope = Math.sqrt(Math.max(0, (step / clear) ** 2 - 1));
  const lanes = new Map();
  for (const wire of wires) {
    const key = pairKey(wire.from, wire.to);
    lanes.set(key, (lanes.get(key) ?? 0) + 1);
  }
  const seen = new Map();
  const straight = [...lanes.values()].every(count => count === 1) && wires.every(({ a, b }) =>
    step * (b[0] - a[0]) / Math.hypot(b[0] - a[0], b[1] - a[1]) > clear * (1 + 1e-9));
  const routes = new Map();
  if (straight) {
    for (const { id, a, b } of wires) routes.set(id, [a, b]);
    return routes;
  }
  const lane = 3 / sizes.sigma;
  const widest = Math.max(...lanes.values());
  const reach = Math.max(1e-9, ...wires.map(({ a, b }) => Math.abs(b[1] - a[1])));
  const share = Math.max(0, Math.min(.45, .95 * (stub * slope - lane * (widest - 1) / 2) / reach));
  for (const { id, a, b, from, to } of wires) {
    const key = pairKey(from, to);
    const index = seen.get(key) ?? 0;
    seen.set(key, index + 1);
    const offset = (index - (lanes.get(key) - 1) / 2) * lane;
    const rise = (b[1] - a[1]) * share;
    routes.set(id, [a, [a[0] + stub, a[1] + rise + offset], [b[0] - stub, b[1] - rise + offset], b]);
  }
  return routes;
}

// A wire inside one level leaves its column into the next corridor, runs along it and returns. Each such wire of
// a column keeps its own distance and exit slope, so none shares a segment with another.
function levelRoutes(wires, x, side, sizes, step) {
  const { clear, stub } = sizes;
  const slope = Math.sqrt(Math.max(0, (step / clear) ** 2 - 1));
  const routes = new Map();
  [...wires].sort((p, q) => Math.abs(p.a[1] - p.b[1]) - Math.abs(q.a[1] - q.b[1])).forEach(({ id, a, b }, index) => {
    const out = side * (stub + index * 3 / sizes.sigma);
    const rise = Math.sign(b[1] - a[1]) * Math.abs(out) * slope * .9 * (index + 1) / (wires.length + 1);
    routes.set(id, [a, [x + out, a[1] + rise], [x + out, b[1] - rise], b]);
  });
  return routes;
}

// A wire that skips levels crosses the columns between its ends on one horizontal run, at the free height nearest
// its straight line: clear of every node there and of the runs already taken. Two bends; a run that no free
// height reaches with clear end segments keeps the bent corridor route.
function skipRoutes(wires, xs, columns, columnAt, positions, sizes, step) {
  const { clear, sigma } = sizes;
  const lane = 3 / sigma;
  const taken = new Map();
  const routes = new Map();
  const clean = (a, p) => Math.abs(p[0] - a[0]) * step / Math.hypot(p[0] - a[0], p[1] - a[1]) > clear * (1 + 1e-9);
  for (const wire of wires) {
    const { id, a, b, from, to } = wire;
    const first = columnAt.get(from) + 1, last = columnAt.get(to) - 1;
    const blocked = [];
    for (let column = first; column <= last; column++) {
      for (const node of columns[column]) blocked.push([positions.get(node)[1] - clear - lane, positions.get(node)[1] + clear + lane]);
      for (const y of taken.get(column) ?? []) blocked.push([y - lane, y + lane]);
    }
    const left = xs[first] - (xs[first] - xs[first - 1]) / 2, right = xs[last] + (xs[last + 1] - xs[last]) / 2;
    const target = a[1] + (b[1] - a[1]) * ((left + right) / 2 - a[0]) / (b[0] - a[0]);
    const free = y => blocked.every(([low, high]) => y <= low || y >= high);
    const heights = [target, ...blocked.flat()].filter(free).sort((p, q) => Math.abs(p - target) - Math.abs(q - target));
    const y = heights.find(height => clean(a, [left, height]) && clean(b, [right, height]));
    if (y === undefined) continue;
    for (let column = first; column <= last; column++) taken.set(column, [...taken.get(column) ?? [], y]);
    routes.set(id, [a, [left, y], [right, y], b]);
  }
  return routes;
}

// Lays out every part and returns geometry in CSS px at the planned scale, with the screen size it needs.
export function rowLayout(graph, parts, metrics, room) {
  const { axes } = metrics;
  const order = new Map(graph.nodes.map((node, index) => [node.id, index]));
  const drawn = new Map();
  for (const node of graph.nodes) if (node.group) drawn.set(node.group, (drawn.get(node.group) ?? 0) + 1);
  const groupOf = id => {
    const key = graph.nodes[order.get(id)].group;
    return key && drawn.get(key) > 1 ? key : null;
  };
  const wiresByPair = new Map();
  for (const edge of graph.edges) {
    const key = pairKey(edge.from, edge.to);
    if (!wiresByPair.has(key)) wiresByPair.set(key, []);
    wiresByPair.get(key).push(edge);
  }
  const blocks = parts.map(part => partBlocks(part, groupOf, order));
  const bands = parts.map((part, index) => partBands(part, blocks[index], graph, wiresByPair));
  const chosen = chooseSizes(parts, blocks, bands, metrics, room);
  const { step, corridor, shapes, offsets } = chosen;
  const sizes = rowSizes(axes, step);
  const positions = new Map(), columnAt = new Map(), routes = new Map(), outward = new Map(), lanes = new Map();
  const frames = [], bandShapes = [], reversed = new Set();
  parts.forEach((part, index) => {
    const shape = shapes[index];
    const [ox, oy] = offsets[index];
    const last = part.columns.length - 1;
    const xs = part.columns.map((_, column) => ox + shape.left + column * corridor);
    const content = shape.height - shape.top;
    for (const list of shape.clusters.values()) {
      const base = oy + shape.top + (content - list.total) / 2;
      for (const item of list) {
        const top = base + item.offset;
        const first = top + item.head;
        for (const [column, ids] of item.block.members) {
          const start = first + (item.block.rows - ids.length) * step / 2;
          ids.forEach((id, row) => {
            positions.set(id, [xs[column], start + row * step]);
            columnAt.set(id, column);
          });
        }
        if (item.block.group === null) continue;
        const extra = shape.widen.get(item.block) ?? 0;
        const left = item.block.first ? xs[item.block.first] - shape.edge - extra : ox;
        const right = item.block.last < last ? xs[item.block.last] + shape.edge + extra : ox + shape.width;
        let y = top;
        const rows = item.rows.map(height => {
          const outline = [[left, y], [right, y], [right, y + height], [left, y + height]];
          y += height;
          return outline;
        });
        frames.push({ key: item.block.group, members: [...item.block.members.values()].flat(), rows, lines: item.lines,
          outline: [[left, top], [right, top], [right, top + item.height], [left, top + item.height]] });
        item.frame = frames.at(-1);
      }
    }
    let wholeTop = oy;
    for (const band of bands[index]) {
      const left = band.left.map(id => positions.get(id)), right = band.right.map(id => positions.get(id));
      const outline = [left[0], right[0], right.at(-1), left.at(-1)];
      // The caption lines of a band take their places in the text block they share: after the heading and the
      // bands before it in its frame, or a block of their own.
      let caption, first = 0, total = band.lines.length;
      if (band.block) {
        const frame = [...shape.clusters.values()].flat().find(item => item.block === band.block).frame;
        caption = frame.rows;
        first = 1 + bands[index].slice(0, bands[index].indexOf(band)).filter(other => other.block === band.block)
          .reduce((sum, other) => sum + other.lines.length, 0);
        total = frame.lines;
      } else {
        const heights = shape.wholeRows[bandShapes.filter(item => item.part === index && !item.block).length];
        const [x0, x1] = [xs[band.column] - shape.edge, xs[band.column + 1] + shape.edge];
        caption = heights.map(height => {
          const outline = [[x0, wholeTop], [x1, wholeTop], [x1, wholeTop + height], [x0, wholeTop + height]];
          wholeTop += height;
          return outline;
        });
      }
      bandShapes.push({ part: index, block: band.block?.group ?? null, column: band.column, outline, caption, first, total,
        lines: band.lines, wires: band.wires, left: band.left, right: band.right,
        key: JSON.stringify([index, band.column, band.block?.group ?? null, band.left[0]]) });
    }
    // Routes: between adjacent columns, inside a column, and past columns for a wire that skips a level. They are
    // built from the left column; a wire whose model ends run the other way gets its points back in model order,
    // so arrows and splits along the curve keep the direction of the data.
    const corridors = new Map(), levels = new Map(), skips = [];
    const members = new Set(part.columns.flat());
    for (const edge of graph.edges) {
      if (!members.has(edge.from)) continue;
      let [from, to] = [edge.from, edge.to];
      if (columnAt.get(from) > columnAt.get(to)) {
        [from, to] = [to, from];
        reversed.add(edge.id);
      }
      const wire = { id: edge.id, from, to, a: positions.get(from), b: positions.get(to) };
      const gapColumns = columnAt.get(to) - columnAt.get(from);
      if (gapColumns === 1) {
        const key = columnAt.get(from);
        if (!corridors.has(key)) corridors.set(key, []);
        corridors.get(key).push(wire);
      } else if (gapColumns === 0 && from !== to) {
        const key = columnAt.get(from);
        if (!levels.has(key)) levels.set(key, []);
        levels.get(key).push(wire);
      } else if (gapColumns > 1) skips.push(wire);
    }
    // A node label keeps between the neighbouring columns (П3): one node of each names its column.
    part.columns.forEach((ids, column) => {
      for (const id of ids) lanes.set(id, { previous: part.columns[column - 1]?.[0] ?? null, next: part.columns[column + 1]?.[0] ?? null });
    });
    // Labels of the outer columns go outside (П3): a point one unit out along the plan normal marks the side.
    for (const id of part.columns[0]) outward.set(id, [positions.get(id)[0] - 1, positions.get(id)[1]]);
    if (last) for (const id of part.columns[last]) outward.set(id, [positions.get(id)[0] + 1, positions.get(id)[1]]);
    for (const wires of corridors.values()) for (const [id, route] of corridorRoutes(wires, step, sizes)) routes.set(id, route);
    for (const [column, wires] of levels) {
      const side = column < last ? 1 : -1;
      for (const [id, route] of levelRoutes(wires, xs[column], side, sizes, step)) routes.set(id, route);
    }
    const runs = skipRoutes(skips, xs, part.columns, columnAt, positions, sizes, step);
    const rest = skips.filter(wire => !runs.has(wire.id));
    for (const [id, route] of [...runs, ...corridorRoutes(rest, step, sizes)]) routes.set(id, route);
  });
  for (const edge of graph.edges) {
    if (routes.has(edge.id)) continue;
    const a = positions.get(edge.from);
    routes.set(edge.id, [a, [a[0] - 24, a[1] - 24], [a[0] + 24, a[1] - 24], a]);
  }
  for (const id of reversed) routes.set(id, [...routes.get(id)].reverse());
  const curves = new Map([...routes].map(([id, points]) => [id, points.length === 2
    ? [points[0], lerp(points[0], points[1], 1 / 3), lerp(points[0], points[1], 2 / 3), points[1]] : cubicPath(points)]));
  return {
    positions, curves, routes, frames, bands: bandShapes, outward, lanes, rows: true, crowdedBundles: false,
    // The nodes of each block in one column, in model order, for all or ends (Н3).
    runs: blocks.flat().flatMap(block => [...block.members.values()]),
    extent: [[0, 0], [chosen.width, 0], [chosen.width, chosen.height], [0, chosen.height]].map(point => unproject(axes, point)),
    step, corridor, radius: sizes.radius, size: [chosen.width, chosen.height],
  };
}

// The geometry with every point mapped, for the isometric projection and for plan units at another scale.
export function mapRows(geometry, map) {
  const points = list => list.map(map);
  return {
    ...geometry,
    positions: new Map([...geometry.positions].map(([id, point]) => [id, map(point)])),
    outward: new Map([...geometry.outward].map(([id, point]) => [id, map(point)])),
    curves: new Map([...geometry.curves].map(([id, curve]) => [id, points(curve)])),
    routes: new Map([...geometry.routes].map(([id, route]) => [id, points(route)])),
    frames: geometry.frames.map(frame => ({ ...frame, outline: points(frame.outline), rows: frame.rows.map(points) })),
    bands: geometry.bands.map(band => ({ ...band, outline: points(band.outline), caption: band.caption.map(points) })),
    extent: points(geometry.extent),
  };
}

// Screen geometry for labels: boxes are { left, right, top, bottom }; outlines are convex polygons.
// Boxes that only touch do not overlap. The margin absorbs the float32 rounding of measured text (15.00003 px for a
// 15 px line), so halos of neighbouring lines may touch; the letters then stay 3 px apart.
export function overlapsBox(a, b) {
  const e = .01;
  return a.left < b.right - e && a.right > b.left + e && a.top < b.bottom - e && a.bottom > b.top + e;
}

function inside(point, polygon) {
  let sign = 0;
  for (let i = 0; i < polygon.length; i++) {
    const [ax, ay] = polygon[i], [bx, by] = polygon[(i + 1) % polygon.length];
    const cross = (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax);
    if (Math.abs(cross) < 1e-9) continue;
    if (sign && Math.sign(cross) !== sign) return false;
    sign = Math.sign(cross);
  }
  return true;
}

const corners = box => [[box.left, box.top], [box.right, box.top], [box.right, box.bottom], [box.left, box.bottom]];

export function boxInside(box, polygon) {
  return corners(box).every(point => inside(point, polygon));
}

// Separating axes of a box and a convex polygon.
export function boxMeets(box, polygon) {
  const sets = [corners(box), polygon];
  for (const shape of sets) {
    for (let i = 0; i < shape.length; i++) {
      const [ax, ay] = shape[i], [bx, by] = shape[(i + 1) % shape.length];
      const axis = [ay - by, bx - ax];
      const range = list => list.map(([x, y]) => x * axis[0] + y * axis[1]);
      const p = range(sets[0]), q = range(sets[1]);
      if (Math.max(...p) <= Math.min(...q) + 1e-9 || Math.max(...q) <= Math.min(...p) + 1e-9) return false;
    }
  }
  return true;
}

function segmentMeets([ax, ay], [bx, by], box) {
  let low = 0, high = 1;
  for (const [start, delta, min, max] of [[ax, bx - ax, box.left, box.right], [ay, by - ay, box.top, box.bottom]]) {
    if (!delta) {
      if (start <= min || start >= max) return false;
      continue;
    }
    const u = (min - start) / delta, v = (max - start) / delta;
    low = Math.max(low, Math.min(u, v));
    high = Math.min(high, Math.max(u, v));
  }
  return low < high;
}

export function lineMeets(line, box) {
  return overlapsBox(box, line) && line.points.some((point, i) => i && segmentMeets(line.points[i - 1], point, box));
}

function pointBox([x, y], box) {
  return Math.hypot(Math.max(0, box.left - x, x - box.right), Math.max(0, box.top - y, y - box.bottom));
}

export function pointSegment([px, py], [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay, length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / length)) : 0;
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

function segmentBox(a, b, box) {
  if (segmentMeets(a, b, box)) return 0;
  return Math.min(pointBox(a, box), pointBox(b, box), ...corners(box).map(point => pointSegment(point, a, b)));
}

function bounds(points) {
  const box = { left: Infinity, right: -Infinity, top: Infinity, bottom: -Infinity };
  for (const [x, y] of points) {
    box.left = Math.min(box.left, x);
    box.right = Math.max(box.right, x);
    box.top = Math.min(box.top, y);
    box.bottom = Math.max(box.bottom, y);
  }
  return box;
}
const grow = (box, pad) => ({ left: box.left - pad, right: box.right + pad, top: box.top - pad, bottom: box.bottom + pad });

// Items by the grid cells their bounds cover; a query lists once each item whose bounds come within pad of a box.
function grid(cell = 48) {
  const cells = new Map();
  const span = (low, high) => [Math.floor(low / cell), Math.floor(high / cell)];
  let stamp = 0;
  return {
    add(item, box) {
      const entry = { item, box, stamp: 0 };
      const [i0, i1] = span(box.left, box.right), [j0, j1] = span(box.top, box.bottom);
      for (let u = i0; u <= i1; u++) {
        for (let v = j0; v <= j1; v++) {
          const list = cells.get(u * 65536 + v);
          if (list) list.push(entry);
          else cells.set(u * 65536 + v, [entry]);
        }
      }
    },
    near(box, pad = 0) {
      const area = grow(box, pad), found = [];
      const [i0, i1] = span(area.left, area.right), [j0, j1] = span(area.top, area.bottom);
      stamp++;
      for (let u = i0; u <= i1; u++) {
        for (let v = j0; v <= j1; v++) {
          for (const entry of cells.get(u * 65536 + v) ?? []) {
            if (entry.stamp === stamp) continue;
            entry.stamp = stamp;
            if (overlapsBox(area, entry.box)) found.push(entry.item);
          }
        }
      }
      return found;
    },
  };
}

// Points every step px along a polyline with their share of its length, middle first.
function along(points, step) {
  const lengths = points.slice(1).map((point, i) => Math.hypot(point[0] - points[i][0], point[1] - points[i][1]));
  const total = lengths.reduce((sum, length) => sum + length, 0);
  if (!total) return [];
  const count = Math.max(1, Math.round(total / step));
  const result = [];
  let segment = 0, start = 0;
  for (let k = 0; k <= count; k++) {
    const at = total * k / count;
    while (segment < lengths.length - 1 && start + lengths[segment] < at) start += lengths[segment++];
    const t = lengths[segment] ? (at - start) / lengths[segment] : 0;
    const [a, b] = [points[segment], points[segment + 1]];
    result.push({ point: [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], share: at / total });
  }
  return result.sort((p, q) => Math.abs(p.share - .5) - Math.abs(q.share - .5)).map(({ point }) => point);
}

const halo = 1.5;
// A wire text is nearer its own axis than any other by this much: the drawn curve may differ from
// its chords and the text from its measured place by SVG rounding (П4).
const ownMargin = .5;
// Text as drawn is checked to this slack in px. The browser reports boxes in float32 and the check flattens curves to
// a quarter of it, so a curve that meets a text meets its box grown by the slack, and an own axis nearer than a foreign
// one by the slack stays nearer on the curves themselves.
export const drawnSlack = .02;

// Places labels in the order given (VIS-SPEC П1, П3–П6, Н1–Н3, М1). A label is the measured ink rectangle of its
// text, `ink` relative to its anchor, with its halo around it. The halo stays inside the canvas, off placed text, node discs, arrow and failure-cross strokes and the fill of a closed band; for a row node it lies wholly
// in one corridor between its column and a neighbouring one with 4 px to spare there, or for an outer column wholly
// outside. A node label stays inside its own frame and out of every other; a heading meets its own frame and no
// other; a wire label may meet a frame but prefers free space. No highlighted line, its own included, crosses the
// ink. An optional label has no foreign line across it, a required one at most one.
// The ink must be strictly nearer its own object than any other.
export function rowPlacer({ width, height, obstacles, lines, frames, fills, byAxis = false }) {
  const shapes = grid(), segments = grid(), placed = grid(), named = new Set();
  // Frames and fills with their bounds, so a box far from them skips the polygon test.
  const areas = list => list.map(outline => ({ outline, box: bounds(outline) }));
  const framed = frames.map(frame => ({ ...frame, box: bounds(frame.outline) })), filled = areas(fills);
  // Loose frames and their headings survive the second pass over the drawn ink.
  for (const { heading } of framed) if (heading) placed.add(heading, heading);
  const meets = (box, area) => overlapsBox(box, area.box) && boxMeets(box, area.outline);
  for (const item of obstacles) {
    shapes.add(item, item.disc ? grow(bounds([item.disc]), item.disc[2]) : grow(bounds(item.segments.flat()), item.pad));
  }
  for (const line of lines) {
    for (let i = 1; i < line.points.length; i++) segments.add({ line, a: line.points[i - 1], b: line.points[i] }, bounds([line.points[i - 1], line.points[i]]));
  }
  const own = new Map(lines.filter(line => line.id).map(line => [line.id, line]));
  const widest = Math.max(wireStroke, ...lines.map(line => line.highlighted ? line.stroke ?? wireStroke : 0));
  // П3: the halo projected on the column normal stays in one corridor with 4 px to spare there.
  function inLane(box, { normal: [nx, ny], corridors }) {
    const values = corners(box).map(([x, y]) => x * nx + y * ny);
    const low = Math.min(...values), high = Math.max(...values);
    return corridors.some(([from, to]) => low >= from && high <= to && (!Number.isFinite(from + to) || to - from - (high - low) >= 4));
  }
  function fits(spot, label) {
    const box = spot.box;
    if (box.left < 0 || box.right > width || box.top < 0 || box.bottom > height) return false;
    if (label.lane && !inLane(box, label.lane)) return false;
    if (placed.near(box).some(other => overlapsBox(box, other))) return false;
    if (shapes.near(box).some(item => item.disc ? pointBox(item.disc, box) < item.disc[2]
      : item.segments.some(([a, b]) => segmentBox(a, b, box) < item.pad))) return false;
    if (filled.some(area => meets(box, area))) return false;
    if (label.accept && !label.accept(box)) return false;
    if (label.kind === "wire") return true;
    const frame = label.frame ?? (label.kind === "node" && label.frameKey && framed.find(item => item.key === label.frameKey)?.outline);
    if (frame && !boxInside(box, frame)) return false;
    if (label.meets && !boxMeets(box, label.meets)) return false;
    return framed.every(area => area.key === label.frameKey || !meets(box, area));
  }
  // A wire label prefers free space, a place that meets no frame.
  const frameContact = box => framed.some(area => meets(box, area));
  // Lines the ink meets: a highlighted one, the own included, rules the place out; counting stops past the limit.
  // Places tried one after another mostly fail at the same few highlighted lines, so the last eight are looked at first.
  const barriers = [];
  function crossings(ink, label, limit) {
    if (barriers.some(({ a, b }) => segmentMeets(a, b, ink))) return { count: 0, highlighted: true };
    const met = new Set(), reach = grow(ink, widest / 2);
    for (const item of segments.near(reach)) {
      const { line, a, b } = item;
      if (!line.highlighted && (met.has(line) || line.id === label.id) || !segmentMeets(a, b, reach)) continue;
      const half = byAxis && !line.highlighted ? 0 : (line.stroke ?? wireStroke) / 2, gap = segmentBox(a, b, ink);
      if (gap && gap >= half) continue;
      if (line.highlighted) {
        barriers.unshift(item);
        barriers.length = Math.min(barriers.length, 8);
        return { count: 0, highlighted: true };
      }
      met.add(line);
      if (met.size > limit) break;
    }
    return { count: met.size, highlighted: false };
  }
  // П4: the ink is strictly nearer its own node centre or wire axis than any other; a foreign axis by `margin` more.
  function owned(ink, label, margin = ownMargin) {
    if (label.kind === "node") {
      const d = pointBox(label.center, ink) + (label.required ? 0 : margin);
      return shapes.near(ink, d + .01).every(item => !item.node || item.owner === label.owner || pointBox(item.disc, ink) > d + .01);
    }
    if (label.kind !== "wire") return true;
    // At the height of a node, keep the space beside its disc for its name. A wire
    // caption there reads as the name of the node, even outside a column.
    // A percentage can also look like the name above or below a third node.
    // Reserve a line of text around it until the node has its own name.
    const { peak } = label;
    for (const { disc, owner } of shapes.near(ink, peak ? 16 : 12)) {
      if (!disc) continue;
      const gap = pointBox(disc, ink) - disc[2];
      if (gap < 12 && disc[1] >= ink.top - 2 && disc[1] <= ink.bottom + 2) return false;
      if (peak && gap < 16 && owner !== peak.from && owner !== peak.to && !named.has(owner)) return false;
    }
    const line = own.get(label.id);
    const d = Math.min(...line.points.slice(1).map((point, i) => segmentBox(line.points[i], point, ink)));
    return segments.near(ink, d + margin).every(item => item.line === line || !item.line.id || segmentBox(item.a, item.b, ink) > d + margin);
  }
  const halfOf = label => ({ half: (label.ink.right - label.ink.left) / 2 + halo, rise: (label.ink.bottom - label.ink.top) / 2 + halo });
  // The spot whose halo box has its centre at (x, y): the anchor, the ink and the halo.
  function spotAt(label, x, y) {
    const { half, rise } = halfOf(label);
    const ax = x - (label.ink.left + label.ink.right) / 2, ay = y - (label.ink.top + label.ink.bottom) / 2;
    return { x: ax, y: ay, box: { left: x - half, right: x + half, top: y - rise, bottom: y + rise },
      ink: { left: ax + label.ink.left, right: ax + label.ink.right, top: ay + label.ink.top, bottom: ay + label.ink.bottom } };
  }
  function* candidates(label) {
    const { half, rise } = halfOf(label);
    const result = (label.slots ?? []).map(([x, y, slot], index) => ({ ...spotAt(label, x, y), slot: slot ?? index }));
    // A line of a text block tries the place of the line before it first, so the block stays one column of lines.
    if (label.after !== undefined) {
      const index = result.findIndex(spot => spot.slot === label.after);
      if (index > 0) result.unshift(...result.splice(index, 1));
    }
    yield* result;
    if (label.route) {
      const used = along(label.route, 4);
      // Every gap stays within about a text height of the axis, near enough for П6, so free space may win.
      for (const gap of [1, 4, 8, 14]) {
        for (const [x, y] of used) {
          for (const [dx, dy] of [[0, rise + gap], [0, -rise - gap], [half + gap, 0], [-half - gap, 0], [half + gap, rise + gap],
            [-half - gap, rise + gap], [half + gap, -rise - gap], [-half - gap, -rise - gap]]) yield spotAt(label, x + dx, y + dy);
        }
      }
      return;
    }
    // A label with an outer side starts there, just clear of its node along the normal, and never turns inward.
    const [ox, oy] = label.outward ?? [0, 0];
    if (label.lane) {
      const [x, y] = label.center, [nx, ny] = label.lane.normal;
      const distance = label.touch + 1 + Math.abs(nx) * half + Math.abs(ny) * rise;
      for (const side of [-1, 1]) for (const move of [0, 10, -10, 20, -20, 30, -30]) {
        yield spotAt(label, x + nx * distance * side - ny * move, y + ny * distance * side + nx * move);
      }
    }
    for (const gap of [0, 4, 8, 14]) {
      for (const [x, y] of label.center ? [label.center] : []) {
        if (label.outward) {
          const reach = label.touch + half * Math.abs(ox) + rise * Math.abs(oy) + gap;
          yield spotAt(label, x + ox * reach, y + oy * reach);
        }
        const shift = label.touch + rise + gap, side = label.touch + half + sideGap + gap;
        for (const [dx, dy] of [[0, shift], [0, -shift], [side, 0], [-side, 0], [side / 2, shift], [-side / 2, shift],
          [side / 2, -shift], [-side / 2, -shift], [side, shift], [-side, shift], [side, -shift], [-side, -shift]]) {
          if (dx * ox + dy * oy >= 0) yield spotAt(label, x + dx, y + dy);
        }
      }
    }
    // When the neighbours leave a narrow opening, slide the box along its edges.
    if (label.center && (label.required || label.end)) {
      const [x, y] = label.center;
      for (const side of [-1, 1]) for (const gap of [1, 6, 12]) {
        for (let dx = -half; dx <= half; dx += 3) yield spotAt(label, x + dx, y + side * (label.touch + rise + gap));
        for (let dy = -rise; dy <= rise; dy += 3) yield spotAt(label, x + side * (label.touch + half + gap), y + dy);
      }
    }
  }
  // The number of foreign lines across a place, or null where the label may not stand there: the place fits, no
  // highlighted line and at most `limit` others cross it, and `ink` is owned by `margin` (П4).
  function counted(spot, label, limit, ink = spot.ink, margin = ownMargin) {
    const { count, highlighted } = crossings(spot.ink, label, limit);
    return count > limit || highlighted || !fits(spot, label) || !owned(ink, label, margin) ? null : count;
  }
  function best(spots, label, limit, margin) {
    let best = null;
    for (const spot of spots) {
      const trial = label.required ? spot : { ...spot, ink: grow(spot.ink, drawnSlack) };
      const count = counted(trial, label, limit, spot.ink, margin);
      if (count === null) continue;
      const rank = 2 * count + (label.kind === "wire" && frameContact(spot.box) ? 1 : 0);
      if (!rank) return spot;
      if (!best || rank < best.rank) best = { ...spot, rank };
    }
    return best;
  }
  function commit(spot) {
    placed.add(spot.box, spot.box);
    return spot;
  }

  return {
    // A place of the label's own, or null.
    place(label) {
      // Prefer a clear association over a near tie, even if the near tie came first.
      let spot = best(candidates(label), label, label.required ? 1 : 0);
      if (!spot && label.kind === "node" && !label.required) spot = best(candidates(label), label, 0, drawnSlack);
      if (spot && label.kind === "node") named.add(label.owner);
      return spot && commit(spot);
    },
    frames: framed,
    addFrame(key, outline, heading) {
      framed.push({ key, outline, heading, box: bounds(outline) });
    },
    // Recheck the drawn bounds after SVG rounding.
    verify(label, ink) {
      const box = grow(ink, drawnSlack), spot = { ink: box, box };
      if (!label.required && counted(spot, { ...label, lane: null }, 0, ink, drawnSlack) === null) return false;
      commit(spot);
      return true;
    },
  };
}
