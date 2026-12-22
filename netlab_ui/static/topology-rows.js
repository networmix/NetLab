// Declared rows of a logical layer (VIS-SPEC П3, П5, В1–В5). One column per level, group blocks in model order,
// a step and corridor chosen before Fit from the measured text, one bend profile per corridor and complete blocks
// drawn as one band. Lengths are CSS px at the planned scale; the module has no DOM.

const halfRoot3 = Math.sqrt(3) / 2;
// Screen directions of the plan axes for each projection; the plan keeps its axes, isometric matches topology.js.
export const rowAxes = { plan: { x: [1, 0], y: [0, 1] }, isometric: { x: [halfRoot3, .5], y: [-halfRoot3, .5] } };

// A 12 px label has 14 px letters; a side label box starts 13 px from its node centre and keeps 3 px padding.
// Lines of one text block stand 18 px apart, the height of a label box.
const textHeight = 14, sideGap = 13, labelPad = 3, lineStep = 18;
// The widest wire stroke in styles.css is the selected one, so clearances hold in every state.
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
  const clear = (radius + wireStroke / 2 + 1) / sigma;
  return { sigma, radius, clear, stub: clear + 2 / sigma };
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
    facts.push(...down || partial ? [down ? `${down} down` : "", partial ? `${partial} partial` : ""].filter(Boolean)
      : ["all up"]);
  }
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
// every node has a text row and each required wire name a line of its own, past the visible height if need be; the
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
  // The lowest layout and a line for each required wire name are content: they may take the canvas past the
  // visible height, where it scrolls (В1).
  const target = Math.max(room.base, Math.min(...layouts.map(item => item.height))) + room.lines * lineStep;
  // Within the height, room for node text along the column and for wire text across the corridor both count:
  // the layout whose smaller of the two is largest wins, and the lower one on a tie. A layout whose corridors
  // hold the longest required wire name beside its arrows comes first.
  const fitting = layouts.filter(item => item.height <= target);
  const space = item => Math.min(item.step, item.corridor);
  const named = item => item.corridor * Math.hypot(...axes.x) >= room.wire;
  return fitting.sort((a, b) => named(b) - named(a) || space(b) - space(a) || a.height - b.height)[0];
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
    // The nodes of each block in one column, in model order, for the label order of В2.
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

function segmentsCross(a, b, c, d) {
  const side = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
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

function segmentGap(a, b, c, d) {
  if (segmentsCross(a, b, c, d)) return 0;
  return Math.min(pointSegment(a, c, d), pointSegment(b, c, d), pointSegment(c, a, b), pointSegment(d, a, b));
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

// The halo of a text reaches 1.5 px past its letters (П1); a leader is 1 px wide and keeps 1 px off node outlines.
// Every clearance of a leader keeps `spare` px more than the measurer asks, for SVG rounding.
const halo = 1.5, leaderHalf = .5, leaderGap = 1.5, spare = .05;
// A wire text without a leader is nearer its own axis than any other by this much: the drawn curve may differ from
// its chords and the text from its measured place by SVG rounding (П4).
const ownMargin = .5;
// Text as drawn is checked to this slack in px. The browser reports boxes in float32 and the check flattens curves to
// a quarter of it, so a curve that meets a text meets its box grown by the slack, and an own axis nearer than a foreign
// one by the slack stays nearer on the curves themselves.
export const drawnSlack = .02;
// How much one search for wire labels chosen together may look at: each height tried for a text with the obstacles in
// its band and the texts chosen with it, each label of a column packed, and each own place, whose comparison with one
// kept before it is far cheaper and counts a twentieth. A count, not a time: the same data always gives the same labels.
const searchLimit = 2.2e6;
// The places tried for the straight leaders of all wires of one drawing: ten wires that find none by name or key.
const leadLimit = 5e5;

// The part of a convex polygon where n · p ≥ c.
function clip(polygon, [nx, ny], c) {
  const out = [];
  polygon.forEach((p, i) => {
    const q = polygon[(i + 1) % polygon.length], u = p[0] * nx + p[1] * ny - c, v = q[0] * nx + q[1] * ny - c;
    if (u >= 0) out.push(p);
    if (u * v < 0) out.push([p[0] + (q[0] - p[0]) * u / (u - v), p[1] + (q[1] - p[1]) * u / (u - v)]);
  });
  return out;
}

// The x extent within the band top–bottom of a segment, a disc or a convex polygon, or null.
function segmentSpan([ax, ay], [bx, by], top, bottom) {
  let low = 0, high = 1;
  if (ay === by) {
    if (ay < top || ay > bottom) return null;
  } else {
    const u = (top - ay) / (by - ay), v = (bottom - ay) / (by - ay);
    low = Math.max(low, Math.min(u, v));
    high = Math.min(high, Math.max(u, v));
    if (low > high) return null;
  }
  return [Math.min(ax + (bx - ax) * low, ax + (bx - ax) * high), Math.max(ax + (bx - ax) * low, ax + (bx - ax) * high)];
}
function discSpan([x, y, r], top, bottom) {
  const dy = Math.max(0, top - y, y - bottom);
  return dy >= r ? null : [x - Math.sqrt(r * r - dy * dy), x + Math.sqrt(r * r - dy * dy)];
}
function polygonSpan(polygon, top, bottom) {
  const part = clip(clip(polygon, [0, 1], top), [0, -1], -bottom);
  return part.length ? [Math.min(...part.map(p => p[0])), Math.max(...part.map(p => p[0]))] : null;
}

// Places labels in the order given (VIS-SPEC П1, П3–П6, В2, В5, М1). A label is the measured ink rectangle of its
// text, `ink` relative to its anchor, with its halo around it. The halo stays inside the canvas, off placed text and
// leaders, node discs, arrow and failure-cross strokes and the fill of a closed band; for a row node it lies wholly
// in one corridor between its column and a neighbouring one with 4 px to spare there, or for an outer column wholly
// outside. A node label stays inside its own frame and out of every other; a heading meets its own frame and no
// other; a wire label may meet a frame but prefers free space. No highlighted line, its own included, crosses the
// ink; an optional label has no foreign line across it, a required one or a key at most one that is not highlighted.
// Without a leader the ink is strictly nearer its own object than any other. Required wire labels with no such place
// are placed together (`joint`): each leads from its route through a pass between two neighbouring discs to a text
// beyond them, and the texts beyond one column stand one under another in the order of their passes. A key keeps to
// the window, the canvas seen with its open list. An ordinary line crosses the ink with its stroke, or with its axis
// alone (`byAxis`, М1) where the text is checked again as drawn; a highlighted one always with its stroke.
export function rowPlacer({ width, height, obstacles, lines, frames, fills, window = null, byAxis = false }) {
  const shapes = grid(), segments = grid(), placed = grid();
  // Frames and fills with their bounds, so a box far from them skips the polygon test.
  const areas = list => list.map(outline => ({ outline, box: bounds(outline) }));
  const framed = frames.map(frame => ({ ...frame, box: bounds(frame.outline) })), filled = areas(fills);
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
    if (label.key && window && (box.left < window.left || box.right > window.right || box.top < window.top ||
      box.bottom > window.bottom)) return false;
    if (label.lane && !inLane(box, label.lane)) return false;
    if (placed.near(box).some(item => item.box ? overlapsBox(box, item.box) : segmentMeets(item.a, item.b, box))) return false;
    if (shapes.near(box).some(item => item.disc ? pointBox(item.disc, box) < item.disc[2]
      : item.segments.some(([a, b]) => segmentBox(a, b, box) < item.pad))) return false;
    if (filled.some(area => meets(box, area))) return false;
    if (label.accept && !label.accept(box)) return false;
    if (label.kind === "wire") return true;
    if (label.frame && !boxInside(box, label.frame)) return false;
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
      const d = pointBox(label.center, ink);
      return shapes.near(ink, d + .01).every(item => !item.node || item.owner === label.owner || pointBox(item.disc, ink) > d + .01);
    }
    if (label.kind !== "wire") return true;
    const line = own.get(label.id);
    const d = Math.min(...line.points.slice(1).map((point, i) => segmentBox(line.points[i], point, ink)));
    return segments.near(ink, d + margin).every(item => item.line === line || !item.line.id || segmentBox(item.a, item.b, ink) > d + margin);
  }
  // The leader meets its own axis only at its start: no crossing further on and no run along a segment.
  function ownContact(line, from, to) {
    const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    for (let i = 1; i < line.points.length; i++) {
      const [a, b] = [line.points[i - 1], line.points[i]];
      const [ex, ey] = [b[0] - a[0], b[1] - a[1]];
      const det = dx * ey - dy * ex;
      const [fx, fy] = [a[0] - from[0], a[1] - from[1]];
      if (Math.abs(det) < 1e-9 * Math.hypot(dx, dy) * Math.hypot(ex, ey)) {
        if (Math.abs(fx * dy - fy * dx) < 1e-6 * Math.hypot(dx, dy) && pointSegment(from, a, b) < 1e-6) return true;
        continue;
      }
      const t = (fx * ey - fy * ex) / det, u = (fx * dy - fy * dx) / det;
      if (t > 1e-6 && t <= 1 && u >= -1e-9 && u <= 1 + 1e-9) return true;
    }
    return false;
  }
  // Whether a straight piece of a leader passes every text, leader, foreign node and failure mark. Arrows may lie under
  // it; the own node is where it starts.
  function passable(from, to, label) {
    const box = bounds([from, to]);
    return !placed.near(box).some(item => item.box ? segmentMeets(from, to, item.box) : segmentsCross(from, to, item.a, item.b)) &&
      !shapes.near(box, leaderGap + spare).some(item => item.disc ? item.owner !== label.owner &&
        pointSegment(item.disc, from, to) < item.disc[2] + leaderGap + spare
        : item.mark && item.segments.some(([a, b]) => segmentGap(a, b, from, to) < item.pad + leaderHalf + spare));
  }
  // One straight piece of the leader of a wire; its count of ordinary lines crossed, or null where it may not run.
  function piece(from, to, label) {
    if (!passable(from, to, label)) return null;
    const box = bounds([from, to]);
    const crossed = new Set();
    for (const { line, a, b } of segments.near(box, wireStroke / 2 + leaderHalf + spare)) {
      if (line.id === label.id) {
        if (ownContact(line, from, to)) return null;
      } else if (line.highlighted) {
        if (segmentGap(a, b, from, to) <= (line.stroke ?? wireStroke) / 2 + leaderHalf + spare) return null;
      } else if (segmentsCross(a, b, from, to)) crossed.add(line);
    }
    return crossed.size;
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
      const many = label.required || label.key;
      const points = along(label.route, many ? 4 : 12);
      const used = many ? points : points.slice(0, 12);
      // Every gap stays within about a text height of the axis, near enough for П6, so free space may win.
      for (const gap of many ? [1, 4, 8, 14] : [1, 6]) {
        for (const [x, y] of used) {
          for (const [dx, dy] of [[0, rise + gap], [0, -rise - gap], [half + gap, 0], [-half - gap, 0], [half + gap, rise + gap],
            [-half - gap, rise + gap], [half + gap, -rise - gap], [-half - gap, -rise - gap]]) yield spotAt(label, x + dx, y + dy);
        }
      }
      return;
    }
    // A label with an outer side starts there, just clear of its node along the normal, and never turns inward.
    const [ox, oy] = label.outward ?? [0, 0];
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
    // An optional node name without a clean usual place slides around its node, up to three text heights
    // away (В5). A place between two lines is a few px high, so the steps along the sides are finer than over and under.
    if (!label.around) return;
    const [x, y] = label.center;
    for (let gap = 0; gap <= 3 * textHeight; gap += 4) {
      const side = label.touch + half + gap, shift = label.touch + rise + gap;
      for (const [cx] of along([[x - side, y], [x + side, y]], 8)) for (const cy of [y + shift, y - shift]) yield spotAt(label, cx, cy);
      for (const [, cy] of along([[x, y - shift], [x, y + shift]], 1)) for (const cx of [x + side, x - side]) yield spotAt(label, cx, cy);
    }
  }
  // The best of the spots by crossings, a clean one at once; frames break ties.
  function best(spots, label, limit) {
    return bests(spots, label, limit, 1)[0] ?? null;
  }
  // Up to n clean places apart from each other in the order given, or else the one of least rank.
  // The number of foreign lines across a place, or null where the label may not stand there: the place fits, no
  // highlighted line and at most `limit` others cross it, and `ink` is owned by `margin` (П4).
  function counted(spot, label, limit, ink = spot.ink, margin = ownMargin) {
    const { count, highlighted } = crossings(spot.ink, label, limit);
    return count > limit || highlighted || !fits(spot, label) || !owned(ink, label, margin) ? null : count;
  }
  function bests(spots, label, limit, n) {
    const clean = [];
    let fallback = null;
    for (const spot of spots) {
      const count = counted(spot, label, limit);
      if (count === null) continue;
      const rank = 2 * count + (label.kind === "wire" && frameContact(spot.box) ? 1 : 0);
      if (!rank) {
        if (clean.some(item => overlapsBox(item.box, spot.box))) continue;
        clean.push(spot);
        if (clean.length >= n) break;
      } else if (!fallback || rank < fallback.rank) fallback = { ...spot, rank };
    }
    return clean.length ? clean : fallback ? [fallback] : [];
  }
  const taken = [];
  let led = 0;
  function commit(spot) {
    taken.push([spot.box, spot.leader]);
    placed.add({ box: spot.box }, spot.box);
    const path = spot.leader ?? [];
    for (let i = 1; i < path.length; i++) placed.add({ a: path[i - 1], b: path[i] }, bounds([path[i - 1], path[i]]));
    return spot;
  }

  // Passes: pairs of discs nearer than 1.6 times the nearest neighbour of either, with no third centre in the circle
  // on the pair. A leader crosses a pass on its part clear of both discs.
  let gates = null;
  function passes() {
    if (gates) return gates;
    const discs = obstacles.filter(item => item.disc).map(item => item.disc);
    const nearest = discs.map(([x, y], i) => Math.min(...discs.map(([u, v], j) => i === j ? Infinity : Math.hypot(u - x, v - y))));
    gates = [];
    discs.forEach((a, i) => discs.forEach((b, j) => {
      const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (j <= i || d > 1.6 * Math.min(nearest[i], nearest[j])) return;
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      if (discs.some((c, k) => k !== i && k !== j && Math.hypot(c[0] - mid[0], c[1] - mid[1]) < d / 2)) return;
      const u = [(b[0] - a[0]) / d, (b[1] - a[1]) / d], from = a[2] + leaderGap + spare, to = d - b[2] - leaderGap - spare;
      if (to - from < 2) return;
      gates.push({ a: [a[0] + u[0] * from, a[1] + u[1] * from], b: [a[0] + u[0] * to, a[1] + u[1] * to], mid, normal: [-u[1], u[0]],
        centres: [a, b] });
    }));
    return gates;
  }

  // What a leader from the route may not come near, as segments with a radius (a disc is a segment of no length):
  // discs, failure crosses and foreign highlighted strokes, each with its gap; kept per route.
  const sights = new Map();
  function sightOf(label) {
    const { route } = label, line = own.get(label.id), key = route.flat().join(" ");
    if (sights.has(key)) return sights.get(key);
    const area = grow(bounds(route), 2 * reach);
    const blockers = [];
    for (const item of shapes.near(area)) {
      if (item.disc) blockers.push({ a: item.disc, b: item.disc, r: item.disc[2] + leaderGap + spare });
      else if (item.mark) for (const [a, b] of item.segments) blockers.push({ a, b, r: item.pad + leaderHalf + spare });
    }
    for (const { line: other, a, b } of segments.near(area)) {
      if (other !== line && other.highlighted) blockers.push({ a, b, r: (other.stroke ?? wireStroke) / 2 + leaderHalf + spare });
    }
    for (const item of blockers) item.box = grow(bounds([item.a, item.b]), item.r);
    const sight = { blockers, points: new Map() };
    sights.set(key, sight);
    return sight;
  }

  // The directions from p that come within r of the segment a–b, as intervals of angle about `base` within
  // (−π, π]; null when p is within r.
  const wrap = angle => angle - 2 * Math.PI * Math.round(angle / (2 * Math.PI));
  function shade(p, { a, b, r }, base) {
    const distance = pointSegment(p, a, b);
    if (distance <= r) return null;
    const ends = [a, b].map(q => [wrap(Math.atan2(q[1] - p[1], q[0] - p[0]) - base), Math.asin(r / Math.hypot(q[0] - p[0], q[1] - p[1]))]);
    const [ta, wa] = ends[0], tb = ta + wrap(ends[1][0] - ta), wb = ends[1][1];
    const low = Math.min(ta - wa, tb - wb), high = Math.max(ta + wa, tb + wb);
    const parts = low < -Math.PI ? [[low + 2 * Math.PI, Math.PI], [-Math.PI, high]]
      : high > Math.PI ? [[low, Math.PI], [-Math.PI, high - 2 * Math.PI]] : [[low, high]];
    return { parts, distance, item: { a, b, r } };
  }
  // How far the ray from p along the unit direction d goes before it comes within r of the segment a–b, for p
  // farther than r from it: the first meeting with the circles at its ends or the lines at r beside it.
  function rayHit(p, [dx, dy], { a, b, r }) {
    let first = Infinity;
    for (const c of [a, b]) {
      const fx = p[0] - c[0], fy = p[1] - c[1], half = fx * dx + fy * dy, rest = half * half - (fx * fx + fy * fy - r * r);
      if (rest >= 0 && -half - Math.sqrt(rest) >= 0) first = Math.min(first, -half - Math.sqrt(rest));
    }
    const ex = b[0] - a[0], ey = b[1] - a[1], length = Math.hypot(ex, ey), den = dx * ey - dy * ex;
    if (length && Math.abs(den) > 1e-12) {
      for (const sign of [1, -1]) {
        const ox = a[0] - sign * r * ey / length - p[0], oy = a[1] + sign * r * ex / length - p[1];
        const s = (ox * ey - oy * ex) / den, t = (ox * dy - oy * dx) / den;
        if (s >= 0 && t >= 0 && t <= 1) first = Math.min(first, s);
      }
    }
    return first;
  }

  // The 16 points of a route nearest a pass, 2 px apart, where a leader through it may start.
  function startsOf(route, { mid }) {
    const starts = [];
    for (let k = 1; k < route.length; k++) {
      const a = route[k - 1], b = route[k], length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      for (let s = 0; s <= length; s += 2) starts.push({ point: [a[0] + (b[0] - a[0]) * s / length, a[1] + (b[1] - a[1]) * s / length], k, s, length });
    }
    const distance = ({ point }) => Math.hypot(point[0] - mid[0], point[1] - mid[1]);
    return starts.filter(item => distance(item) <= reach).sort((p, q) => distance(p) - distance(q)).slice(0, 16);
  }

  // Whether no text of that size can stand beyond a pass on that side, whatever else is chosen: every start lies in a
  // pocket between two highlighted lines that close ahead. A leader runs no farther back than its start or the pass
  // area and crosses neither line, nor can it slip out where their ends are no farther apart than it keeps from each.
  // A text at its end keeps between the lines over its whole length, so they must leave its height at its far side.
  function pocketed(label, { gate, side }) {
    const starts = startsOf(label.route, gate).map(({ point }) => point);
    const area = grow(bounds(gate.centres), passSide), { half, rise } = halfOf(label);
    const nearest = side > 0 ? area.left : -area.right, back = Math.min(nearest, ...starts.map(p => side * p[0]));
    gate.lit ??= segments.near(area).filter(({ line }) => line.highlighted);
    const above = [], below = [];
    for (const { line, a, b } of gate.lit) {
      const [p, q] = side * a[0] < side * b[0] ? [a, b] : [b, a], from = side * p[0], to = side * q[0];
      if (line.id === label.id || from > back || to <= back) continue;
      const clear = (line.stroke ?? wireStroke) / 2 + leaderHalf;
      const wall = { end: q, to, clear, y: x => p[1] + (q[1] - p[1]) * (x - from) / (to - from) };
      // No leader starts nearer the line than it keeps from it.
      const free = starts.filter(point => pointSegment(point, a, b) > clear);
      if (free.every(([x, y]) => side * x < to && y > wall.y(side * x))) above.push(wall);
      else if (free.every(([x, y]) => side * x < to && y < wall.y(side * x))) below.push(wall);
    }
    const far = nearest + 2 + 2 * half;
    return above.some(top => below.some(low => {
      const tip = Math.min(top.to, low.to), room = x => low.y(x) - top.y(x);
      return Math.hypot(top.end[0] - low.end[0], top.end[1] - low.end[1]) <= Math.min(top.clear, low.clear) &&
        Math.max(room(Math.min(far, tip)), room(tip)) < 2 * rise;
    }));
  }

  // Pass points of a label at a pass (П6): points of the pass area that a straight piece from a point of the route
  // reaches clear of everything that blocks a leader, the route's own other parts included. The area lies between
  // the two centres, within 12 px of the line through them, clear of every disc with its gap. From each of the 16
  // route points nearest the pass, 2 px apart, the directions into the area are split at the edges of the blockers'
  // angular shadows; each part is followed along its middle ray, and every 0.1 rad across a wide part, as far as it
  // goes clear of the blockers that shadow it, every 1 px. So a pass seen only through a narrow gap between strokes
  // is still found.
  function passPoints(label, gate) {
    const sight = sightOf(label), index = passes().indexOf(gate);
    if (sight.points.has(index)) return sight.points.get(index);
    const [c0, c1] = gate.centres, [nx, ny] = gate.normal, side = passSide;
    const corners = [[c0, 1], [c1, 1], [c1, -1], [c0, -1]].map(([c, s]) => [c[0] + nx * side * s, c[1] + ny * side * s]);
    gate.discs ??= obstacles.filter(item => item.disc && overlapsBox(grow(bounds([item.disc]), item.disc[2] + leaderGap + spare),
      bounds(corners)));
    const span = Math.hypot(c1[0] - c0[0], c1[1] - c0[1]), along = [(c1[0] - c0[0]) / span, (c1[1] - c0[1]) / span];
    const across = g => Math.abs((g[0] - c0[0]) * nx + (g[1] - c0[1]) * ny), at = g => (g[0] - c0[0]) * along[0] + (g[1] - c0[1]) * along[1];
    const inArea = g => across(g) <= side && at(g) >= 0 && at(g) <= span &&
      gate.discs.every(({ disc }) => Math.hypot(g[0] - disc[0], g[1] - disc[1]) >= disc[2] + leaderGap + spare);
    const result = [];
    const { route } = label;
    for (const start of startsOf(route, gate)) {
      const { point: p, k, s, length } = start, a = route[k - 1], b = route[k], u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
      const mine = route.slice(1).map((q, j) => ({ a: route[j], b: q, r: spare })).filter((_, j) => j !== k - 1);
      if (s > 1) mine.push({ a, b: [p[0] - u[0], p[1] - u[1]], r: spare });
      if (length - s > 1) mine.push({ a: [p[0] + u[0], p[1] + u[1]], b, r: spare });
      const view = bounds([p, ...corners]), base = Math.atan2(gate.mid[1] - p[1], gate.mid[0] - p[0]);
      const shades = [];
      let inside = false;
      for (const item of [...sight.blockers.filter(item => overlapsBox(item.box, view)), ...mine]) {
        const found = shade(p, item, base);
        if (!found) {
          inside = true;
          break;
        }
        shades.push(found);
      }
      if (inside) continue;
      // The nearest first, as they end most rays.
      shades.sort((q, w) => q.distance - w.distance);
      const turns = corners.map(c => wrap(Math.atan2(c[1] - p[1], c[0] - p[0]) - base));
      const aside = (p[0] - c0[0]) * nx + (p[1] - c0[1]) * ny;
      const [from, to] = Math.abs(aside) <= side && at(p) >= 0 && at(p) <= span ? [-Math.PI, Math.PI] : [Math.min(...turns), Math.max(...turns)];
      const edges = [from, to, ...shades.flatMap(({ parts }) => parts.flat()).filter(t => t > from && t < to)].sort((x, y) => x - y);
      for (let i = 1; i < edges.length; i++) {
        const width = edges[i] - edges[i - 1];
        if (width <= 0) continue;
        const rays = Math.max(1, Math.floor(width / .1));
        for (let j = 0; j < rays; j++) {
          const t = edges[i - 1] + width * (j + .5) / rays;
          const direction = [Math.cos(base + t), Math.sin(base + t)];
          // Only the steps between the edges of the area can lie in it.
          let begin = 1, end = Infinity;
          const within = (value, turn, low, high) => {
            if (Math.abs(turn) < 1e-9) return;
            const s = (low - value) / turn, u = (high - value) / turn;
            begin = Math.max(begin, Math.floor(Math.min(s, u)));
            end = Math.min(end, Math.ceil(Math.max(s, u)) + 1);
          };
          within(aside, direction[0] * nx + direction[1] * ny, -side, side);
          within(at(p), direction[0] * along[0] + direction[1] * along[1], 0, span);
          if (begin >= end) continue;
          let free = Math.min(reach + 2 * side, end);
          for (const { parts, item } of shades) {
            if (free <= begin) break;
            if (parts.some(([lo, hi]) => lo < t && t < hi)) free = Math.min(free, rayHit(p, direction, item));
          }
          for (let step = begin; step < free; step++) {
            const g = [p[0] + direction[0] * step, p[1] + direction[1] * step];
            if (inArea(g)) result.push({ g, anchor: p });
          }
        }
      }
    }
    sight.points.set(index, result);
    return result;
  }

  // The pass point nearest p, with at(g) ≥ after, and its anchor; or null.
  function seen(label, gate, p, at = () => 0, after = -Infinity) {
    let found = null, least = Infinity;
    for (const item of passPoints(label, gate)) {
      const d = Math.hypot(item.g[0] - p[0], item.g[1] - p[1]);
      if (d < least && at(item.g) >= after) {
        least = d;
        found = item;
      }
    }
    return found;
  }

  // Beyond a pass point g on side `side` (+1 right, −1 left) the text with its halo centred on y: at the first place
  // past g, within reach, that fits clean and that a straight piece from g reaches. Within the band of the text the
  // x extents of everything there are blocked; the place starts just past g or just past what blocks it, and after a
  // place that fails for another reason it moves on by 4 px. `mates` are texts and pieces chosen with it, not yet
  // placed; `pool` is what stands near g, taken once for the stack.
  const reach = 72, passSide = 12;
  let looked = 0;
  const clashes = (box, pieces, mates) => mates.some(mate => box && (overlapsBox(box, mate.box) ||
    mate.pieces.some(([a, b]) => segmentMeets(a, b, box))) || pieces.some(([a, b]) => segmentMeets(a, b, mate.box) ||
    mate.pieces.some(([c, d]) => segmentsCross(a, b, c, d))));
  function poolOf(label, g, side) {
    const { half, rise } = halfOf(label);
    const near = { left: side > 0 ? g[0] : g[0] - reach - 2 * half, right: side > 0 ? g[0] + reach + 2 * half : g[0],
      top: g[1] - 2 * reach - rise, bottom: g[1] + 2 * reach + rise };
    return { shapes: shapes.near(near), placed: placed.near(near), fills: filled.filter(area => overlapsBox(near, area.box)),
      segments: segments.near(near) };
  }
  function beyond(label, g, side, y, mates, pool) {
    const { half, rise } = halfOf(label), top = y - rise, bottom = y + rise;
    const spans = [];
    const add = span => { if (span) spans.push(span); };
    const boxSpan = box => box.top < bottom && box.bottom > top ? [box.left, box.right] : null;
    for (const item of pool.shapes) {
      if (item.disc) add(discSpan(item.disc, top, bottom));
      else for (const [a, b] of item.segments) add(segmentSpan(a, b, top - item.pad, bottom + item.pad));
    }
    for (const item of pool.placed) add(item.box ? boxSpan(item.box) : segmentSpan(item.a, item.b, top, bottom));
    for (const area of pool.fills) add(polygonSpan(area.outline, top, bottom));
    for (const { a, b } of pool.segments) add(segmentSpan(a, b, top, bottom));
    for (const mate of mates) {
      add(boxSpan(mate.box));
      for (const [a, b] of mate.pieces) add(segmentSpan(a, b, top, bottom));
    }
    looked += 1 + spans.length + mates.length;
    for (let x = g[0] + side * 2; side * (g[0] + side * reach - x) >= 0;) {
      const [low, high] = side > 0 ? [x, x + 2 * half] : [x - 2 * half, x];
      const hits = spans.filter(([p, q]) => p < high && q > low);
      if (hits.length) {
        x = side > 0 ? Math.max(...hits.map(span => span[1])) + .01 : Math.min(...hits.map(span => span[0])) - .01;
        continue;
      }
      const spot = spotAt(label, x + side * half, y), end = [x, y];
      if (fits(spot, label) && !clashes(spot.box, [[g, end]], mates)) {
        const { count, highlighted } = crossings(spot.ink, label, 0);
        if (!count && !highlighted && piece(g, end, label) !== null) return { ...spot, end };
      }
      x += side * 4;
    }
    return null;
  }

  // The texts beyond one column, in the order of their passes along it, stand one under another (boundary labelling
  // with the order of leaders kept): first each as high as it fits under the one before, then from the last up each
  // as near its pass as the one below allows, the place moved down towards the pass. An entry has its label, pass point g, anchor and side.
  const mateOf = entry => ({ box: entry.place.box, pieces: [[entry.anchor, entry.g], [entry.g, entry.place.end]] });
  function attempt(entry, y, mates) {
    entry.pool ??= poolOf(entry.label, entry.g, entry.side);
    const place = beyond(entry.label, entry.g, entry.side, y, mates, entry.pool);
    return place && !clashes(place.box, [[entry.anchor, entry.g]], mates) ? { ...place, y } : null;
  }
  // The first y from `from` towards `to` (dir ±1) where test gives a place: every 2 px, then back by .5 px steps
  // within the last 2 px.
  function scan(from, to, dir, test) {
    for (let y = from; dir * (to - y) >= 0; y += 2 * dir) {
      const found = test(y);
      if (!found) continue;
      for (let back = 1.5; back > 0 && y !== from; back -= .5) {
        const nearer = dir * (y - back * dir - from) >= 0 && test(y - back * dir);
        if (nearer) return nearer;
      }
      return found;
    }
    return null;
  }
  function pack(entries, fixed = []) {
    const mates = [...fixed];
    let floor = -Infinity;
    for (const entry of entries) {
      looked += 1 + mates.length;
      entry.place = null;
      if (entry.shut || !entry.anchor || piece(entry.anchor, entry.g, entry.label) === null ||
        clashes(null, [[entry.anchor, entry.g]], mates)) continue;
      const { rise } = halfOf(entry.label);
      entry.place = scan(Math.max(floor + rise, entry.g[1] - reach), entry.g[1] + reach, 1, y => attempt(entry, y, mates));
      if (!entry.place) continue;
      mates.push(mateOf(entry));
      floor = entry.place.box.bottom;
    }
    const stood = entries.filter(entry => entry.place);
    for (let i = stood.length - 1; i >= 0; i--) {
      const entry = stood[i], { rise } = halfOf(entry.label), low = entry.place.y;
      const high = i + 1 < stood.length ? stood[i + 1].place.box.top - rise : Infinity;
      const others = [...fixed, ...stood.filter(other => other !== entry).map(mateOf)];
      const from = Math.min(high, entry.g[1]);
      if (from > low + .25) entry.place = scan(from, low + .5, -1, y => attempt(entry, y, others)) ?? entry.place;
    }
    return stood.length;
  }

  // Required wire labels chosen together (В5). A label's variants are its full name and, given keyOf, its key
  // (keyOf(label) is the key as a label, measured in its own face). Each variant may take one of up to three own
  // places apart from each other, the places place() would try now, or lead through one of the six passes near the
  // route with the shortest first pieces (passPoints); a key uses the passes found for its name. The passes of one
  // column on one side form one stack: its pass points spread over each pass in the order of their anchors along the
  // column, each moved to the nearest pass point of its label, still after the one before it along the column, and
  // the texts stand beyond them (pack). Own places that meet count once, for the first label; the stacks are packed in
  // a fixed order, each clear of the own places and of the stacks before it. A choice is better when it places more
  // labels, then more full names. The full names are chosen first; the labels then left without a place gain their
  // keys, with the names still open to change, so a key may also take a place a name held. The choice is
  // improved one label at a time (see below), up to `searchLimit`; past it each label left tries its options once, the
  // others staying where they are (fill). Returns what the best choice places as a Map label → { spot, key, variant }.
  function choose(labels, keyOf) {
    looked = 0;
    const options = new Map();
    const passOptions = new Map();
    function variants(label, variant, key) {
      const spots = bests(candidates(variant), variant, 1, 3);
      return [...spots.map(spot => ({ variant, key, column: null, spot })), ...passOptions.get(label)
        .map(option => ({ ...option, variant, key, shut: pocketed(variant, option) }))];
    }
    for (const label of labels) {
      const list = [];
      // Passes nearest the route first: a pass farther from it than the sixth nearest leader found cannot be among
      // the six kept, as no leader is shorter than its pass is far from the route. A leader starts on the drawn
      // axis, so a wire whose route only follows a curve by chords (label.drawn false) leads through no pass.
      const near = label.drawn === false ? [] : passes().filter(gate => Math.abs(gate.normal[0]) >= .2)
        .map(gate => [Math.min(...label.route.slice(1).map((point, i) => pointSegment(gate.mid, label.route[i], point))), gate])
        .filter(([d]) => d <= reach).sort((p, q) => p[0] - q[0]);
      for (const [d, gate] of near) {
        if (list.length >= 6 && d > list.map(option => option.length).sort((p, q) => p - q)[5]) break;
        const view = seen(label, gate, gate.mid);
        if (!view) continue;
        const { anchor } = view;
        let [nx, ny] = gate.normal;
        if ((gate.mid[0] - anchor[0]) * nx + (gate.mid[1] - anchor[1]) * ny < 0) [nx, ny] = [-nx, -ny];
        // Along the column downwards on the screen.
        const along = ny < 0 || !ny && nx < 0 ? [ny, -nx] : [-ny, nx];
        list.push({ gate, side: Math.sign(nx), along, order: anchor[0] * along[0] + anchor[1] * along[1],
          column: `${nx.toFixed(3)} ${ny.toFixed(3)} ${Math.round(gate.mid[0] * nx + gate.mid[1] * ny)}`,
          length: Math.hypot(gate.mid[0] - anchor[0], gate.mid[1] - anchor[1]) });
      }
      passOptions.set(label, list.sort((p, q) => p.length - q.length).slice(0, 6));
      options.set(label, variants(label, label, false));
    }
    const choice = new Map(labels.filter(label => options.get(label).length).map(label => [label, 0]));
    const ref = (label, index) => `${labels.indexOf(label)}:${index}`;
    // The own places chosen, each kept unless it meets one kept before it.
    function kept() {
      const result = [];
      for (const [label, index] of choice) {
        const { spot } = options.get(label)[index];
        looked += 1 + result.length / 20;
        if (spot && !result.some(other => overlapsBox(other.spot.box, spot.box))) result.push({ label, index, spot });
      }
      return result;
    }
    // One column for the current choice packed against `mates`, what is chosen before it. Cached by the exact option
    // of each member and by what came before: the exact option of each own place kept and the stacks packed before.
    const cache = new Map();
    let serial = 0;
    function column(key, mates, before) {
      const members = [...choice].filter(([label, index]) => options.get(label)[index].column === key)
        .map(([label, index]) => ({ owner: label, index, ...options.get(label)[index], label: options.get(label)[index].variant }));
      const id = `members ${members.map(member => ref(member.owner, member.index)).sort().join(",")} | ${before}`;
      if (cache.has(id)) return cache.get(id);
      const at = point => point[0] * members[0].along[0] + point[1] * members[0].along[1];
      members.sort((p, q) => at(p.gate.mid) - at(q.gate.mid) || p.order - q.order);
      let after = -Infinity;
      for (const member of members) {
        const share = members.filter(other => other.gate === member.gate);
        const [a, b] = at(member.gate.a) <= at(member.gate.b) ? [member.gate.a, member.gate.b] : [member.gate.b, member.gate.a];
        const f = (share.indexOf(member) + 1) / (share.length + 1);
        const view = seen(member.label, member.gate, [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], at, after);
        if (view) after = at(view.g) + 2;
        member.g = view?.g ?? a;
        member.anchor = view?.anchor ?? null;
      }
      const result = { members, count: pack(members, mates), serial: serial++ };
      cache.set(id, result);
      return result;
    }
    // The own places kept, then the columns in a fixed order, each packed clear of all chosen before it.
    function evaluate() {
      const fixed = kept(), mates = fixed.map(item => ({ box: item.spot.box, pieces: [] }));
      const keys = [...new Set([...choice].map(([label, index]) => options.get(label)[index].column))].filter(key => key !== null).sort();
      const own = `own ${fixed.map(item => ref(item.label, item.index)).join(",")}`, done = [];
      const stacks = [];
      for (const key of keys) {
        const result = column(key, mates, `${own} | stacks ${done.join(",")}`);
        stacks.push(result);
        for (const member of result.members) if (member.place) mates.push(mateOf(member));
        done.push(result.serial);
      }
      const shown = [...fixed.map(item => [item.label, options.get(item.label)[item.index].key]),
        ...stacks.flatMap(({ members }) => members.filter(member => member.place).map(member => [member.owner, member.key]))];
      return { count: shown.length, names: shown.filter(([, key]) => !key).length, fixed, stacks, placed: new Set(shown.map(([label]) => label)) };
    }
    const better = (p, q) => p.count - q.count || p.names - q.names;
    const open = list => list.some(option => !option.shut);
    // The keys of the labels the best choice leaves without a place, asked for once, in the order of the labels.
    let keyed = null, joined = !keyOf;
    const keysOf = state => keyed ??= labels.filter(label => !state.placed.has(label)).map(label => [label, variants(label, keyOf(label), true)]);
    // Whether no choice can be better than this one: each label with an open option stands, by its name where that has
    // one, and no key still to join has an open option. Every further step would only return here.
    const settled = state => state.count === labels.filter(label => open(options.get(label))).length &&
      state.names === labels.filter(label => open(options.get(label).filter(option => !option.key))).length &&
      (joined || !keysOf(state).some(([, keys]) => open(keys)));
    // One label at a time takes the first other option that makes the choice better. When none does, a move that is
    // as good and leads to a choice not met before is taken: first a label left without a place takes another option,
    // else a placed label moves to another place it keeps, so the others may then make room. At most two moves per
    // label and four such moves in a row.
    const sign = () => [...choice].map(([label, index]) => ref(label, index)).join(",");
    const met = new Set();
    let state = null, best = null;
    // The search stops once every label with an option is placed with `names` full names or more.
    function improve(names) {
      met.add(sign());
      state = evaluate();
      if (!best || better(state, best.state) > 0) best = { state, choice: new Map(choice) };
      const order = [...choice.keys()].sort((p, q) => options.get(q).length - options.get(p).length);
      for (let round = 0, flat = 0; round < 2 * labels.length && flat < 4 && (state.count < choice.size || state.names < names) && looked < searchLimit && !settled(best.state); round++) {
        let move = null;
        for (const label of order) {
          const current = choice.get(label);
          for (let index = 0; index < options.get(label).length && looked < searchLimit; index++) {
            if (index === current) continue;
            choice.set(label, index);
            if (!met.has(sign())) {
              const next = evaluate(), gain = better(next, state);
              if (gain > 0) move = { label, index, next, up: true };
              else if (!gain) {
                // A label without a place moves first; else a placed one that stays placed elsewhere, making room.
                const rank = state.placed.has(label) ? next.placed.has(label) ? 1 : 2 : 0;
                if (rank < 2 && (!move || rank < move.rank)) move = { label, index, next, rank };
              }
            }
            choice.set(label, current);
            if (move?.up) break;
          }
          if (move?.up) break;
        }
        if (!move) break;
        choice.set(move.label, move.index);
        met.add(sign());
        flat = move.up ? 0 : flat + 1;
        state = move.next;
        if (better(state, best.state) > 0) best = { state, choice: new Map(choice) };
      }
      for (const [label, index] of best.choice) choice.set(label, index);
      state = best.state;
    }
    // Each label the best choice leaves without a place takes the first of its options that stands clear of all placed,
    // names before keys, the labels with the fewest options first. A leader tries its pass at ten points, as others may
    // have taken the middle.
    function fill() {
      const mates = [...state.fixed.map(({ spot }) => ({ box: spot.box, pieces: [] })),
        ...state.stacks.flatMap(({ members }) => members.filter(member => member.place).map(mateOf))];
      const stands = (label, index) => {
        const option = options.get(label)[index], { spot, gate, variant } = option;
        if (spot) {
          if (clashes(spot.box, [], mates)) return false;
          state.fixed.push({ label, index, spot });
          mates.push({ box: spot.box, pieces: [] });
          return true;
        }
        for (let tenth = 0; tenth < 10 && !option.shut; tenth++) {
          const { g, anchor } = seen(variant, gate, lerp(gate.a, gate.b, (tenth + .5) / 10));
          const entry = { ...option, owner: label, index, label: variant, g, anchor };
          if (!pack([entry], mates)) continue;
          state.stacks.push({ members: [entry] });
          mates.push(mateOf(entry));
          return true;
        }
        return false;
      };
      let left = labels.filter(label => !state.placed.has(label)).sort((p, q) => options.get(p).length - options.get(q).length);
      for (const key of [false, true]) {
        left = left.filter(label => !options.get(label).some((option, index) => option.key === key && stands(label, index)));
      }
    }
    improve(choice.size);
    if (keyOf && state.count < labels.length) {
      // The keys of the labels left without a place join, with every name still open to change: each such label
      // gains its key variants after its names, and one without a name option starts on its key. The best choice so
      // far stays the one to beat.
      for (const [label, keys] of keysOf(state)) {
        options.set(label, [...options.get(label), ...keys]);
        if (!choice.has(label) && keys.length) choice.set(label, options.get(label).length - keys.length);
      }
      joined = true;
      // No choice of the names alone placed more of them than the best one so far.
      improve(state.names);
    }
    if (looked >= searchLimit) fill();
    // What the evaluation placed, own places first, then the stacks in their order.
    const chosen = new Map();
    for (const { label, index, spot } of state.fixed) {
      const { variant, key } = options.get(label)[index];
      chosen.set(label, { spot, key, variant });
    }
    for (const { members } of state.stacks) {
      for (const member of members) {
        if (member.place) chosen.set(member.owner, { spot: { ...member.place, leader: [member.anchor, member.g, member.place.end] },
          key: member.key, variant: member.label });
      }
    }
    return chosen;
  }

  // Places wire labels chosen together, or as `repeat.record` has them when it answers the same question: the canvas,
  // all the labels may meet, what is placed so far, the labels, and each key asked for with its number and its ink.
  // The record is text, so it holds no label or element of the paint that made it; the caller lets it go.
  // `keyOf(label, order)` is the key a label gets when `order` others have asked for one before it.
  function joint(labels, keyOf = null, repeat = null) {
    if (!labels.length) return new Map();
    const asked = new Map();
    const ask = label => {
      asked.set(label, keyOf(label, asked.size));
      return asked.get(label);
    };
    const said = () => JSON.stringify([...asked].map(([label, { text, ink }]) => [labels.indexOf(label), text, ink]));
    const inputs = repeat && JSON.stringify([width, height, obstacles, lines, frames, fills, window, byAxis, taken, Boolean(keyOf),
      labels.map(({ id, owner, kind, text, ink, route, drawn, required, lane, slots }) => [id, owner, kind, text, ink, route, drawn, required, lane, slots])]);
    let chosen = null;
    if (repeat?.record?.inputs === inputs) {
      for (const [index] of JSON.parse(repeat.record.asked)) ask(labels[index]);
      if (said() === repeat.record.asked) {
        chosen = new Map(JSON.parse(repeat.record.placed).map(([index, key, spot]) =>
          [labels[index], { spot, key, variant: key ? asked.get(labels[index]) : labels[index] }]));
      }
    }
    if (!chosen) {
      if (repeat) repeat.record = null;
      asked.clear();
      chosen = choose(labels, keyOf && ask);
      if (repeat) repeat.record = { inputs, asked: said(), placed: JSON.stringify([...chosen].map(([label, { spot, key }]) => [labels.indexOf(label), key, spot])) };
    }
    for (const { spot } of chosen.values()) commit(spot);
    return chosen;
  }

  return {
    // A place of the label's own, or null.
    place(label) {
      const spot = best(candidates(label), label, label.required || label.key ? 1 : 0);
      return spot && commit(spot);
    },
    // The text of a node or a wire farther from it, joined by a straight leader, the nearest such place; or null (П4, В5).
    // The leader of a wire starts at one of up to 12 points spread along its route.
    led(label) {
      const { half, rise } = halfOf(label), route = label.route && along(label.route, 1);
      const starts = route ? route.filter((_, index) => index % Math.ceil(route.length / 12) === 0) : [label.center], touch = label.touch ?? 0;
      for (let reach = touch + 14; reach <= touch + 220; reach += 5) {
        for (const [cx, cy] of starts) {
          for (let turn = 0; turn < 48; turn++) {
            const dx = Math.cos(turn * Math.PI / 24), dy = Math.sin(turn * Math.PI / 24);
            if (route && ++led > leadLimit) return null;
            const spot = spotAt(label, cx + dx * reach, cy + dy * reach);
            const inside = Math.min(half / Math.max(1e-6, Math.abs(dx)), rise / Math.max(1e-6, Math.abs(dy)));
            if (inside > reach - touch - 4 || !fits(spot, label)) continue;
            const { count, highlighted } = crossings(spot.ink, label, 1);
            const leader = [touch, reach - inside].map(at => [cx + dx * at, cy + dy * at]);
            if (count < 2 && !highlighted && (route ? piece(...leader, label) !== null : passable(...leader, label))) return commit({ ...spot, leader });
          }
        }
      }
      return null;
    },
    // Keeps a text where it stands unless it is a bad label there (М1); a kept one takes its room. An optional name
    // stays only on a clean place (П6, В5).
    keep(label, ink) {
      const box = grow(ink, drawnSlack), spot = { ink: box, box };
      return counted(spot, label, label.required ? 1 : 0, ink, drawnSlack) !== null && Boolean(commit(spot));
    },
    // The final check on a text as drawn, in the order the labels were placed (PROJECTED, П4, В5). `ink` is the
    // rectangle the browser reports, grown by the slack wherever it may meet something; the halo, the 4 px of a
    // corridor and the margin of an own axis are reserves of planning and do not apply. A required label, a heading,
    // a band line and a key keep their place and take that room; an optional one stays only without a leader, on a
    // clean place it owns.
    verify(label, ink, leader = null) {
      const box = grow(ink, drawnSlack), spot = { ink: box, box, leader };
      if (!label.required && !label.key && (leader || counted(spot, { ...label, lane: null }, 0, ink, drawnSlack) === null)) return false;
      commit(spot);
      return true;
    },
    joint,
  };
}

// В2: within each group or row, first and last in model order, then every k-th by the rows it has room for,
// then the rest. Returns ids in that order.
export function spreadOrder(rows, slots) {
  const first = [], spaced = [], rest = [];
  rows.forEach((ids, index) => {
    const room = Math.max(2, slots[index]);
    const step = Math.max(1, Math.ceil((ids.length - 1) / (room - 1)));
    ids.forEach((id, at) => {
      if (at === 0 || at === ids.length - 1) first.push(id);
      else if (at % step === 0) spaced.push(id);
      else rest.push(id);
    });
  });
  return [...first, ...spaced, ...rest];
}
