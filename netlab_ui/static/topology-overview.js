// The logical layer while at least one group is folded (VIS-SPEC С2, С3, С3а, С6): signs, summary lines, open blocks
// and group bands. Lengths are CSS px along the plan axes at the planned scale; the module has no DOM.
//
// Every column owns a band of the plan: its items and node names, then a strip for the captions of the lines that
// end there, then lanes for the lines inside the column. A line runs level through a band and turns only between two
// bands, and it passes a column between two blocks. So no line meets a foreign item or caption, whatever is open.
import { groupBand, lineText, signText, widestMarks } from "./topology-groups.js";
import { cubicPath, mapRows, pairKey, partBands, partBlocks, planLength, pointSegment, project, rowSizes, textRoom, unproject } from "./topology-rows.js";

const lineStep = 18, labelPad = 3;
// A caption over its line: the drawn box of its text reaches 9 px over the anchor and 7 px under it, and stands nearer
// its own line than any other, by the difference of the two rooms.
const captionBox = [9, 7], ownRoom = 3, otherRoom = 7;
const radius = 6, lane = 6, gap = 8, partGap = 24;
// Text on a sign and on a band caption: row height, the room of a role dot, padding and the pointer target of the
// control in the corner.
export const signRow = 16, dotStep = 9, signPad = [10, 4], controlSize = 24;
const nameWidth = 168;

// The plan extents of the smallest plan rectangle around a horizontal screen box about the same centre.
function planBox(axes, width, height) {
  const corners = [[width / 2, height / 2], [width / 2, -height / 2]].map(point => unproject(axes, point));
  return [0, 1].map(axis => 2 * Math.max(...corners.map(point => Math.abs(point[axis]))));
}

// A long name breaks only after a slash and keeps every level.
function wrapName(name, measure) {
  const lines = [""];
  for (const piece of name.split(/(?<=\/)/u)) {
    if (lines.at(-1) && measure(lines.at(-1) + piece) > nameWidth) lines.push(piece);
    else lines[lines.length - 1] += piece;
  }
  return lines;
}

function signContent(sign, axes, measure) {
  const { name, rows } = signText(sign);
  const names = wrapName(name, measure);
  // The last row holds the role dots and the marks: a dot for each member, or for each role where the marks need more.
  const roles = new Set(sign.members.map(({ role }) => role)).size;
  const width = Math.max(measure(names[0]) + controlSize, ...names.map(measure), ...rows.map(({ text }) => measure(text)),
    (roles + 1) * dotStep + Math.max(...widestMarks(sign).map(measure))) + 2 * signPad[0];
  const height = (names.length + rows.length + 1) * signRow + 2 * signPad[1];
  return { names, rows, width, height, plan: planBox(axes, width, height) };
}

// The drawing order of a layer without rows: breadth-first ranks of the graph with every group folded that may be,
// each rank ordered for the fewest crossings. Opening a group later puts its members in the place of its sign (С6).
export function foldedOrder(folded, start, orderRanks) {
  const items = [...new Set(folded.itemOf.values())];
  const neighbours = new Map(items.map(id => [id, new Set()]));
  const join = (a, b) => { neighbours.get(a).add(b); neighbours.get(b).add(a); };
  for (const { ends: [a, b] } of folded.lines.values()) join(a, b);
  for (const { from, to } of folded.edges) if (from !== to) join(from, to);
  const visited = new Set(), parts = [];
  const first = folded.itemOf.get(start);
  for (const root of first === undefined ? items : [first, ...items]) {
    if (visited.has(root)) continue;
    const columns = [], queue = [[root, 0]];
    visited.add(root);
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const [id, rank] = queue[cursor];
      (columns[rank] ??= []).push(id);
      for (const next of neighbours.get(id)) {
        if (visited.has(next)) continue;
        visited.add(next);
        queue.push([next, rank + 1]);
      }
    }
    parts.push({ columns: orderRanks(columns, neighbours), declared: false });
  }
  return { parts, fixed: true };
}

// The columns of the parts with their shown items: a sign stands in the first column its members occupy, and a
// column left empty is dropped. `order` is the model order of the first member, or the fixed order without rows.
function shownParts({ parts, fixed = false }, composition, graph) {
  const seen = new Set();
  const shown = parts.map(part => ({ ...part, columns: part.columns.map(column => column.flatMap(id =>
    composition.members.has(id) && !composition.folded.has(id) ? composition.members.get(id).map(node => node.id)
      : [composition.itemOf.get(id) ?? id])
    .filter(id => !seen.has(id) && seen.add(id))).filter(column => column.length) })).filter(part => part.columns.length);
  const order = new Map();
  for (const id of fixed ? shown.flatMap(part => part.columns.flat()) : graph.nodes.map(node => composition.itemOf.get(node.id))) {
    if (!order.has(id)) order.set(id, order.size);
  }
  return { shown, order };
}

const sum = list => list.reduce((total, value) => total + value, 0);
const most = list => Math.max(0, ...list);

// One part about its own origin: [0, 0] is the top left of its plan rectangle.
function layPart(part, graph, composition, order, wiresByPair, metrics) {
  const { axes, measure, caption } = metrics;
  const { sigma } = rowSizes(axes, 1);
  const px = value => value / sigma;
  const along = (width, lines = 1) => planLength(axes, "y", "x", textRoom(axes, "y", width + 2 * labelPad, lines * lineStep - 4));
  const down = (width, lines = 1) => planLength(axes, "x", "y", textRoom(axes, "x", width + 2 * labelPad, lines * lineStep - 4));
  // The strip over a line that holds its caption, and the middle of the text box in it.
  const captionStrip = (width, extra) => {
    const size = textRoom(axes, "x", width - 3, captionBox[0] + captionBox[1] + extra - 3) - 4;
    return { rise: planLength(axes, "x", "y", size + ownRoom + otherRoom), lift: planLength(axes, "x", "y", size / 2 + ownRoom) };
  };
  const anchor = unproject(axes, [0, (captionBox[0] - captionBox[1]) / 2]);
  const { columns } = part, last = columns.length - 1;
  const columnOf = new Map(columns.flatMap((column, index) => column.map(id => [id, index])));
  const drawn = new Map();
  for (const node of composition.nodes) if (node.group) drawn.set(node.group, (drawn.get(node.group) ?? 0) + 1);
  const nodes = new Map(composition.nodes.map(node => [node.id, node]));
  const groupOf = id => drawn.get(nodes.get(id)?.group) > 1 ? nodes.get(id).group : null;
  const blocks = partBlocks(part, groupOf, order);
  const bands = partBands(part, blocks, { ...graph, nodes: composition.nodes, edges: composition.edges }, wiresByPair);
  // A closed band of groups stands for its summary lines, which then take no room; only its exceptions are drawn (С3а).
  const groupBands = !part.declared ? [] : columns.slice(1).flatMap((_, column) => {
    const band = groupBand(composition, blockOrder(blocks, column), blockOrder(blocks, column + 1), metrics.selection, graph.load);
    return band ? [{ ...band, column, open: metrics.lined.has(band.key) }] : [];
  });
  const covered = new Set(groupBands.flatMap(({ open, pairs, over }) => open ? [] : pairs.map(({ id }) => id).filter(id => !over.has(id))));

  // Names stand outside an outer column and otherwise to the right of their node, under its lines, or to the left
  // where only the right side is a link band, whose fill takes no text. Lines inside a column run on the other side in
  // the last column and to the right elsewhere.
  const banded = new Set(bands.map(band => band.column));
  const nameSide = column => column < last && (column === 0 || banded.has(column) && !banded.has(column - 1)) ? -1 : 1;
  const outer = column => column === last || column === 0;
  const levelSide = column => column < last ? 1 : -1;

  // Links from the left column to the right one; `flip` marks those whose model ends run the other way.
  const ports = new Map([...columnOf.keys()].map(id => [id, { [-1]: [], [1]: [] }]));
  const links = [];
  for (const item of [...composition.edges, ...composition.lines.values()]) {
    let [from, to] = item.ends ?? [item.from, item.to];
    if (!columnOf.has(from) || from === to || covered.has(item.id)) continue;
    const flip = columnOf.get(from) > columnOf.get(to) || columnOf.get(from) === columnOf.get(to) && order.get(from) > order.get(to);
    if (flip) [from, to] = [to, from];
    const [a, b] = [columnOf.get(from), columnOf.get(to)], level = a === b;
    const link = { id: item.id, flip, level, from, to, a, b, text: item.ends ? lineText(item) : null, via: new Map() };
    if (item.peak) {
      const forward = item.peak.sender === from;
      link.peak = `${item.peak.percent} ${level ? forward ? "↓" : "↑" : forward ? "→" : "←"}`;
    }
    link.ends = [{ link, item: from, column: a, side: level ? levelSide(a) : 1 }, { link, item: to, column: b, side: level ? levelSide(b) : -1 }];
    for (const end of link.ends) ports.get(end.item)[end.side].push(end);
    links.push(link);
  }
  // Captions stand over their lines on the side of a corridor whose items have the fewer lines, so one strip holds
  // them; a node holds one only beside a single line.
  const load = end => ports.get(end.item)[end.side].length;
  const crowd = ({ column, side }) => most(columns[column].map(id => ports.get(id)[side].length));
  for (const link of links) {
    if (link.text === null) continue;
    const [end] = link.ends.filter(end => composition.signs.has(end.item) || load(end) === 1)
      .sort((p, q) => crowd(p) - crowd(q) || composition.signs.has(q.item) - composition.signs.has(p.item));
    // The mark of the selection keeps its room in every caption.
    // Use an existing wide strip before adding a second line to a whole column.
    if (link.peak) {
      const both = `${link.text} · ${link.peak}`;
      if (links.some(other => other.a === link.a && other.b === link.b && other.text && measure(other.text) >= measure(both))) {
        link.text = both;
        link.peak = null;
      }
    }
    link.extra = link.peak ? lineStep : 0;
    link.width = Math.max(measure(`◆ ${link.text}`), link.peak ? measure(link.peak) : 0);
    Object.assign(end, { caption: true, across: along(link.width, link.peak ? 2 : 1), ...captionStrip(link.width, link.extra) });
    link.captionEnd = end;
  }

  // Item sizes: a plate grows for its lines; a node row holds the lines above its centre and the name under them.
  const contents = new Map(), rowsOf = new Map(), extents = new Map();
  const portHeight = end => end.caption ? end.rise : px(lane);
  const fan = end => Math.min(px(10), (ports.get(end.item)[end.side].length - 1) * px(3));
  for (const id of columnOf.keys()) {
    const sides = [ports.get(id)[-1], ports.get(id)[1]], column = columnOf.get(id);
    if (composition.signs.has(id)) {
      const content = signContent(composition.signs.get(id), axes, measure);
      content.plan[1] = Math.max(content.plan[1], ...sides.map(list => sum(list.map(portHeight)) + px(12)));
      contents.set(id, content);
      extents.set(id, { left: content.plan[0] / 2, right: content.plan[0] / 2 });
      continue;
    }
    const width = caption(id), side = nameSide(column), beside = outer(column) && !ports.get(id)[side].length;
    const room = [px(radius + 3), ...sides.map(list => list.length ? list[0].caption ? list[0].rise : fan(list[0]) + px(3) : 0)];
    rowsOf.set(id, { up: Math.max(...room, beside ? down(width) / 2 : 0), down: beside ? Math.max(px(radius + 3), down(width) / 2) : down(width) + px(3),
      name: [side * (px(radius + 4) + along(width) / 2), beside ? 0 : down(width) / 2 + px(2)] });
    const wide = px(radius + 4) + along(width) + px(4), narrow = px(radius + 12);
    extents.set(id, side < 0 ? { left: wide, right: narrow } : { left: narrow, right: wide });
  }

  // Blocks: a sign, a node, or an open group with its heading and the captions of its bands over its rows.
  for (const block of blocks) {
    const members = [...block.members.values()].flat();
    block.framed = block.group !== null;
    if (composition.signs.has(members[0])) {
      block.height = contents.get(members[0]).plan[1];
      continue;
    }
    block.up = most(members.map(id => rowsOf.get(id).up));
    block.step = block.up + most(members.map(id => rowsOf.get(id).down));
    block.bands = bands.filter(band => band.block === block);
    const texts = block.framed ? [metrics.heading(block.group), ...block.bands.flatMap(band => band.lines.map(measure))] : [];
    block.lines = texts.length;
    block.text = texts.length ? down(Math.max(...texts), texts.length) + px(4) : 0;
    block.need = texts.length ? along(Math.max(...texts), texts.length) : 0;
    block.height = block.text + block.rows * block.step + (block.framed ? px(6) : 0);
  }

  // Columns that one open group spans stack their blocks together, so its frame holds no foreign block.
  const cluster = columns.map((_, index) => index);
  const root = index => cluster[index] === index ? index : (cluster[index] = root(cluster[index]));
  for (const block of blocks) for (let column = block.first; column < block.last; column++) cluster[root(column + 1)] = root(column);
  const stacks = new Map();
  for (const block of blocks) {
    const key = root(block.first);
    if (!stacks.has(key)) stacks.set(key, { blocks: [], lanes: [] });
    stacks.get(key).blocks.push(block);
  }
  const centre = new Map();
  let content = 0;
  function stack() {
    for (const item of stacks.values()) {
      item.gaps = Array.from({ length: item.blocks.length + 1 }, (_, index) =>
        (index && index < item.blocks.length ? px(gap) : 0) + (item.lanes[index]?.length ?? 0) * px(lane));
      item.height = sum(item.gaps) + sum(item.blocks.map(block => block.height));
    }
    content = most([...stacks.values()].map(item => item.height));
    for (const item of stacks.values()) {
      let y = (content - item.height) / 2;
      item.tops = [];
      item.blocks.forEach((block, index) => {
        item.tops.push(y);
        y += item.gaps[index];
        block.top = y;
        for (const ids of block.members.values()) {
          ids.forEach((id, row) => centre.set(id, composition.signs.has(id) ? y + block.height / 2
            : y + block.text + block.up + ((block.rows - ids.length) / 2 + row) * block.step));
        }
        y += block.height;
      });
      item.tops.push(y);
    }
  }
  stack();
  // A line that skips columns passes each stack through the gap nearest its straight line.
  for (const link of links) {
    for (let column = link.a + 1; column < link.b; column++) {
      const key = root(column), item = stacks.get(key);
      if (link.via.has(key)) continue;
      const target = centre.get(link.from) + (centre.get(link.to) - centre.get(link.from)) * (column - link.a) / (link.b - link.a);
      const distance = index => Math.abs(item.tops[index] + item.gaps[index] / 2 - target);
      let index = 0;
      for (let next = 1; next < item.tops.length; next++) if (distance(next) < distance(index)) index = next;
      (item.lanes[index] ??= []).push(link);
      link.via.set(key, { index, target });
    }
  }
  if (links.some(link => link.via.size)) stack();
  for (const [key, item] of stacks) {
    item.lanes.forEach((list, index) => {
      list.sort((p, q) => p.via.get(key).target - q.via.get(key).target);
      const free = item.gaps[index] - list.length * px(lane);
      list.forEach((link, at) => { link.via.get(key).y = item.tops[index] + free / 2 + (at + .5) * px(lane); });
    });
  }
  // Each end has its own height at the edge of its column, in the order of the far ends, so lines of one item cross
  // only where their far ends do.
  const viaAt = (link, column) => link.via.get(root(column)).y;
  for (const [id, sides] of ports) {
    for (const side of [-1, 1]) {
      const list = sides[side];
      const far = end => {
        const other = end.link.ends[end === end.link.ends[0] ? 1 : 0];
        if (Math.abs(other.column - end.column) > 1) return viaAt(end.link, end.column + end.side);
        return centre.get(other.item);
      };
      list.sort((p, q) => far(p) - far(q) || p.link.ends.find(end => end !== p).column - q.link.ends.find(end => end !== q).column);
      if (composition.signs.has(id)) {
        let y = centre.get(id) - sum(list.map(portHeight)) / 2;
        for (const end of list) {
          y += portHeight(end);
          end.y = end.caption ? y : y - px(lane) / 2;
        }
      } else {
        const spread = list.length ? fan(list[0]) : 0;
        list.forEach((end, index) => { end.y = centre.get(id) - (list.length > 1 ? spread * (1 - index / (list.length - 1)) : 0); });
      }
    }
  }

  // The width of each column's band on both sides of its centre, and the room between bands for the turns.
  const zone = columns.map(ids => ({ left: most(ids.map(id => extents.get(id).left)) + px(6), right: most(ids.map(id => extents.get(id).right)) + px(6) }));
  const strip = columns.map(() => ({ [-1]: 0, [1]: 0 })), lanes = columns.map(() => []);
  for (const link of links) {
    if (link.captionEnd) {
      const { column, side, across } = link.captionEnd;
      strip[column][side] = Math.max(strip[column][side], across);
    }
    if (link.level) lanes[link.a].push(link);
  }
  // A frame is as wide as its texts; the free side of its last column, or of its only one, takes the rest.
  const banding = new Set(groupBands.map(({ column }) => column));
  const turn = columns.slice(1).map((_, column) => Math.min(px(150), Math.max(px(banding.has(column) ? 96 : 48), .35 * most(links
    .filter(link => link.a <= column && link.b > column)
    .map(link => {
      const from = link.a === column ? link.ends[0].y : viaAt(link, column), to = link.b === column + 1 ? link.ends[1].y : viaAt(link, column + 1);
      return Math.abs(from - to);
    })))));
  const reach = (column, side) => zone[column][side < 0 ? "left" : "right"] + strip[column][side] +
    (levelSide(column) === side && lanes[column].length ? (lanes[column].length + 1) * px(lane) : 0);
  for (const block of blocks) {
    if (!block.framed) continue;
    const side = (column, name) => most(block.members.get(column).map(id => extents.get(id)[name])) + px(4);
    block.left = side(block.first, "left");
    block.right = side(block.last, "right");
    let width = block.left + block.right;
    for (let column = block.first; column < block.last; column++) width += reach(column, 1) + turn[column] + reach(column + 1, -1);
    const extra = Math.max(0, block.need - width);
    if (block.first === 0 && last > 0 && block.first === block.last) block.left += extra;
    else block.right += extra;
    zone[block.first].left = Math.max(zone[block.first].left, block.left + px(4));
    zone[block.last].right = Math.max(zone[block.last].right, block.right + px(4));
  }
  const xs = [reach(0, -1)];
  for (let column = 1; column <= last; column++) xs.push(xs[column - 1] + reach(column - 1, 1) + turn[column - 1] + reach(column, -1));
  const edge = (column, side) => xs[column] + side * reach(column, side);

  // Captions of bands stand over the columns, each centred on its corridor, in as few rows as keep them apart.
  const heads = [];
  const head = (column, width, height) => {
    const x = (xs[column] + xs[column + 1]) / 2;
    let row = heads.findIndex(items => items.every(item => Math.abs(item.x - x) >= (item.width + width) / 2 + px(8)));
    if (row < 0) row = heads.push([]) - 1;
    const item = { x, width, height, row };
    heads[row].push(item);
    return item;
  };
  for (const band of groupBands) {
    band.width = Math.max(...band.lines.map(({ text }) => measure(text))) + controlSize + 2 * signPad[0];
    band.height = Math.max(controlSize, band.lines.length * signRow) + signPad[1];
    band.head = head(band.column, ...planBox(axes, band.width, band.height));
  }
  const whole = bands.filter(band => !band.block).map(band => {
    const width = Math.max(...band.lines.map(measure));
    return { band, head: head(band.column, along(width, band.lines.length), down(width, band.lines.length)) };
  });
  const headTops = [];
  let top = 0;
  for (const items of heads) {
    headTops.push(top);
    top += most(items.map(item => item.height)) + px(6);
  }
  const every = heads.flat();
  const left = Math.min(0, ...every.map(item => item.x - item.width / 2));
  const right = Math.max(edge(last, 1), ...every.map(item => item.x + item.width / 2));
  const at = (x, y) => [x - left, y + top];
  const rect = (x0, y0, x1, y1) => [at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)];
  const headRect = item => {
    const y = headTops[item.row] - top;
    return rect(item.x - item.width / 2, y, item.x + item.width / 2, y + item.height);
  };

  const result = { width: right - left, height: top + content, positions: new Map(), signs: [], lines: [], routes: new Map(),
    frames: [], bands: [], groupBands: [], outward: new Map(), names: new Map(), runs: [] };
  for (const [id, column] of columnOf) {
    const [x, y] = [xs[column], centre.get(id)];
    result.positions.set(id, at(x, y));
    if (composition.signs.has(id)) {
      const { plan: [width, height], ...content } = contents.get(id);
      result.signs.push({ id, sign: composition.signs.get(id), ...content, centre: at(x, y),
        outline: rect(x - width / 2, y - height / 2, x + width / 2, y + height / 2) });
    } else {
      const [dx, dy] = rowsOf.get(id).name;
      result.names.set(id, at(x + dx, y + dy));
      if (outer(column) && !ports.get(id)[nameSide(column)].length) result.outward.set(id, at(x + nameSide(column), y));
    }
  }
  for (const block of blocks) {
    if (!composition.signs.has([...block.members.values()][0][0])) result.runs.push(...block.members.values());
    if (!block.framed) continue;
    const [x0, x1] = [xs[block.first] - block.left, xs[block.last] + block.right];
    const rows = [rect(x0, block.top, x1, block.top + block.text)];
    result.frames.push({ key: block.group, members: [...block.members.values()].flat(), rows, lines: block.lines,
      outline: rect(x0, block.top, x1, block.top + block.height) });
    let first = 1;
    for (const band of block.bands) {
      result.bands.push(realBand(band, { caption: rows, first, total: block.lines }));
      first += band.lines.length;
    }
  }
  function realBand(band, place) {
    const [a, b] = [band.left, band.right].map(ids => ids.map(id => result.positions.get(id)));
    return { ...place, block: band.block?.group ?? null, column: band.column, outline: [a[0], b[0], b.at(-1), a.at(-1)],
      lines: band.lines, wires: band.wires, left: band.left, right: band.right,
      key: JSON.stringify([band.column, band.block?.group ?? null, band.left[0]]) };
  }
  for (const { band, head } of whole) result.bands.push(realBand(band, { caption: [headRect(head)], first: 0, total: band.lines.length }));
  for (const { head, ...band } of groupBands) {
    const span = ids => {
      const list = ids.map(id => [centre.get(id) - contents.get(id).plan[1] / 2, centre.get(id) + contents.get(id).plan[1] / 2]);
      return [Math.min(...list.map(([y]) => y)), Math.max(...list.map(([, y]) => y))];
    };
    const { column } = band, [a0, a1] = span(band.left), [b0, b1] = span(band.right);
    const [x0, x1] = [xs[column] + zone[column].right, xs[column + 1] - zone[column + 1].left];
    const caption = headRect(head);
    result.groupBands.push({ ...band, outline: [at(x0, a0), at(x1, b0), at(x1, b1), at(x0, a1)],
      caption, centre: [(caption[0][0] + caption[2][0]) / 2, (caption[0][1] + caption[2][1]) / 2] });
  }

  // Routes, level inside the bands. A node's lines leave its centre to their own heights just past its rim.
  const nested = lanes.map(list => new Map([...list].sort((p, q) => Math.abs(p.ends[0].y - p.ends[1].y) - Math.abs(q.ends[0].y - q.ends[1].y))
    .map((link, index) => [link, (index + 1) * px(lane)])));
  for (const link of links) {
    const leave = end => {
      const x = xs[end.column];
      if (composition.signs.has(end.item)) return [at(x + end.side * contents.get(end.item).plan[0] / 2, end.y)];
      const centred = at(x, centre.get(end.item));
      return end.y === centre.get(end.item) ? [centred] : [centred, at(x + end.side * px(radius + 8), end.y)];
    };
    const [a, b] = link.ends;
    const points = leave(a);
    let turnAt;
    if (link.level) {
      const x = xs[a.column] + a.side * (zone[a.column][a.side < 0 ? "left" : "right"] + strip[a.column][a.side] + nested[a.column].get(link));
      turnAt = points.length;
      points.push(at(x, a.y), at(x, b.y));
    } else {
      turnAt = points.length;
      points.push(at(edge(a.column, 1), a.y));
      for (let column = a.column + 1; column < b.column; column++) {
        points.push(at(edge(column, -1), viaAt(link, column)), at(edge(column, 1), viaAt(link, column)));
      }
      points.push(at(edge(b.column, -1), b.y));
    }
    points.push(...leave(b).reverse());
    const lengths = points.slice(1).map((point, index) => Math.hypot(...project(axes, [point[0] - points[index][0], point[1] - points[index][1]])));
    const total = sum(lengths), from = sum(lengths.slice(0, turnAt)) / total, to = from + lengths[turnAt] / total;
    if (link.flip) points.reverse();
    result.routes.set(link.id, points);
    if (link.text === null) continue;
    const { column, side, y, across, lift } = link.captionEnd;
    result.lines.push({ id: link.id, line: composition.lines.get(link.id), text: link.text, width: link.width, peak: link.peak, extra: link.extra,
      // The share of the route between two bands, where arrows and failure marks stand clear of every caption.
      turn: link.flip ? [1 - to, 1 - from] : [from, to],
      centre: at(xs[column] + side * (zone[column][side < 0 ? "left" : "right"] + across / 2) + anchor[0], y - lift + anchor[1]) });
  }
  return result;
}

const blockOrder = (blocks, column) => blocks.flatMap(block => block.members.get(column) ?? []);

// Every part, side by side in rows no wider than the room or the widest part. The result has the shape of
// rowLayout's, so the drawing of nodes, wires, frames and bands takes both.
export function overviewLayout(graph, composition, arrangement, metrics, room) {
  const { axes } = metrics;
  const { shown, order } = shownParts(arrangement, composition, graph);
  const wiresByPair = new Map();
  for (const edge of composition.edges) {
    const key = pairKey(edge.from, edge.to);
    if (!wiresByPair.has(key)) wiresByPair.set(key, []);
    wiresByPair.get(key).push(edge);
  }
  const parts = shown.map(part => {
    const laid = layPart(part, graph, composition, order, wiresByPair, metrics);
    const corners = [[0, 0], [laid.width, 0], [laid.width, laid.height], [0, laid.height]].map(point => project(axes, point));
    const xs = corners.map(([x]) => x), ys = corners.map(([, y]) => y);
    return { laid, left: Math.min(...xs), top: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) };
  });
  const limit = Math.max(room.width, ...parts.map(part => part.width));
  const rows = [];
  for (const part of parts) {
    const row = rows.at(-1);
    if (row && row.width + partGap + part.width <= limit) {
      row.parts.push(part);
      row.width += partGap + part.width;
    } else rows.push({ parts: [part], width: part.width });
  }
  const merged = { positions: new Map(), routes: new Map(), outward: new Map(), names: new Map(),
    signs: [], lines: [], frames: [], bands: [], groupBands: [], runs: [] };
  // The bounds of what is drawn, so a slanted part leaves no empty canvas over or beside it.
  let y = 0;
  for (const row of rows) {
    let x = (limit - row.width) / 2;
    for (const part of row.parts) {
      const [ox, oy] = unproject(axes, [x - part.left, y - part.top]);
      const moved = mapOverview(part.laid, ([px, py]) => [px + ox, py + oy]);
      for (const name of ["positions", "routes", "outward", "names"]) for (const [id, value] of moved[name]) merged[name].set(id, value);
      for (const name of ["signs", "lines", "frames", "bands", "groupBands", "runs"]) merged[name].push(...moved[name]);
      x += part.width + partGap;
    }
    y += Math.max(...row.parts.map(part => part.height)) + partGap;
  }
  for (const { id, from, to } of composition.edges) {
    if (from !== to) continue;
    const [cx, cy] = merged.positions.get(from);
    merged.routes.set(id, [[cx, cy], [cx - 24, cy - 24], [cx + 24, cy - 24], [cx, cy]]);
  }
  const size = [limit, y - partGap];
  return { ...merged, curves: new Map([...merged.routes].map(([id, points]) => [id, cubicPath(points)])),
    extent: [[0, 0], [size[0], 0], size, [0, size[1]]].map(point => unproject(axes, point)),
    lanes: new Map(), rows: true, overview: true, crowdedBundles: false, step: 2 * radius + 9, corridor: 0, radius, size };
}

// The geometry with every point mapped, as mapRows does for the shapes both layouts share.
export function mapOverview(geometry, map) {
  const points = list => list.map(map);
  return {
    ...mapRows({ curves: new Map(), extent: [], ...geometry }, map),
    names: new Map([...geometry.names].map(([id, point]) => [id, map(point)])),
    signs: geometry.signs.map(item => ({ ...item, centre: map(item.centre), outline: points(item.outline) })),
    lines: geometry.lines.map(item => ({ ...item, centre: map(item.centre) })),
    groupBands: geometry.groupBands.map(item => ({ ...item, centre: map(item.centre), outline: points(item.outline), caption: points(item.caption) })),
  };
}

// Site connectors past every sign, node, site and caption (С2, П7): breadth-first paths over a grid of 6 px cells from
// each site, one search per site and layout. `items` are { id, points } outlines and { id, disc } circles in screen px,
// each kept 3 px away; a path may leave only its own item. Every piece keeps the distance to the circles along its whole
// length. Null where nothing free joins the two.
export function connectorPaths(items, extent) {
  const cell = 6, clear = 3, discs = items.filter(({ disc }) => disc);
  const left = extent.left - 4 * cell, top = extent.top - 4 * cell;
  const columns = Math.ceil((extent.right - left) / cell) + 4, rows = Math.ceil((extent.bottom - top) / cell) + 4;
  const taken = new Int32Array(columns * rows).fill(-1);
  const owners = new Map(items.map(({ id }, index) => [id, index]));
  const at = (column, row) => [left + (column + .5) * cell, top + (row + .5) * cell];
  const cellOf = ([x, y]) => Math.floor((x - left) / cell) + columns * Math.floor((y - top) / cell);
  const near = ({ points, disc }, [x, y]) => {
    if (disc) return Math.hypot(x - disc[0], y - disc[1]) < disc[2] + clear;
    // Inside a convex outline grown by the clearance: behind every edge, whichever way the outline turns.
    const signs = points.map(([ax, ay], index) => {
      const [bx, by] = points[(index + 1) % points.length];
      return ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / Math.hypot(bx - ax, by - ay);
    });
    return signs.every(value => value > -clear) || signs.every(value => value < clear);
  };
  for (const item of items) {
    const xs = item.disc ? [item.disc[0] - item.disc[2], item.disc[0] + item.disc[2]] : item.points.map(([x]) => x);
    const ys = item.disc ? [item.disc[1] - item.disc[2], item.disc[1] + item.disc[2]] : item.points.map(([, y]) => y);
    const from = [Math.floor((Math.min(...xs) - clear - left) / cell), Math.floor((Math.min(...ys) - clear - top) / cell)];
    const to = [Math.floor((Math.max(...xs) + clear - left) / cell), Math.floor((Math.max(...ys) + clear - top) / cell)];
    for (let row = Math.max(0, from[1]); row <= Math.min(rows - 1, to[1]); row++) {
      for (let column = Math.max(0, from[0]); column <= Math.min(columns - 1, to[0]); column++) {
        if (near(item, at(column, row))) taken[column + columns * row] = owners.get(item.id);
      }
    }
  }
  const steps = [[0, 1], [-1, 0], [1, 0], [0, -1], [-1, 1], [1, 1], [-1, -1], [1, -1]];
  const searches = new Map();
  function search(site, centre) {
    if (searches.has(site)) return searches.get(site);
    const own = owners.get(site), previous = new Int32Array(columns * rows).fill(-1), queue = new Int32Array(columns * rows);
    let head = 0, tail = 0;
    const start = cellOf(centre);
    previous[start] = start;
    queue[tail++] = start;
    while (head < tail) {
      const index = queue[head++], column = index % columns, row = Math.floor(index / columns);
      for (const [dx, dy] of steps) {
        const x = column + dx, y = row + dy, next = x + columns * y;
        if (x < 0 || y < 0 || x >= columns || y >= rows || previous[next] >= 0) continue;
        if (taken[next] >= 0 && taken[next] !== own) continue;
        previous[next] = index;
        queue[tail++] = next;
      }
    }
    searches.set(site, previous);
    return previous;
  }
  return (id, start, site, centre) => {
    const previous = search(site, centre), own = owners.get(id), target = owners.get(site);
    const free = ([ax, ay], [bx, by]) => {
      if (discs.some(item => item.id !== id && item.id !== site &&
          pointSegment(item.disc, [ax, ay], [bx, by]) < item.disc[2] + clear)) return false;
      const count = Math.ceil(Math.hypot(bx - ax, by - ay) / (cell / 2));
      for (let i = 0; i <= count; i++) {
        const owner = taken[cellOf([ax + (bx - ax) * i / count, ay + (by - ay) * i / count])];
        if (owner >= 0 && owner !== own && owner !== target) return false;
      }
      return true;
    };
    // The nearest reached cell that the start sees without leaving through another item.
    const home = cellOf(start), column = home % columns, row = Math.floor(home / columns);
    let index = -1, best = Infinity;
    for (let y = Math.max(0, row - 4); y <= Math.min(rows - 1, row + 4); y++) {
      for (let x = Math.max(0, column - 4); x <= Math.min(columns - 1, column + 4); x++) {
        const next = x + columns * y, point = at(x, y), distance = Math.hypot(point[0] - start[0], point[1] - start[1]);
        if (previous[next] >= 0 && distance < best && free(start, point)) [index, best] = [next, distance];
      }
    }
    if (index < 0) return null;
    const path = [start];
    while (previous[index] !== index) {
      path.push(at(index % columns, Math.floor(index / columns)));
      index = previous[index];
    }
    path.push(centre);
    // Straight pieces between the farthest points that see each other.
    const result = [start];
    for (let from = 0; from < path.length - 1;) {
      let to = path.length - 1;
      while (to > from + 1 && !free(path[from], path[to])) to--;
      result.push(path[to]);
      from = to;
    }
    return result;
  };
}
