// Places the nodes of a diagram. The same network always gets the same picture.
import { shortName } from "../network-layout.js";

export const box = { width: 118, height: 36 };
const most = 60, pitch = box.height + 24;
const edgePad = 14, linePitch = 40;
export const diagramUsesGrid = ({ items, out }) => items.length > most || out.length > 40;
export const edgeLabelLimit = width => Math.max(1, width - 2 * edgePad);

export const edgeNames = ({ name, far }) => [name === far.id ? "" : shortName(name, 18), shortName(far.id, 18)];

function edgeSpace(out, width, widestBox) {
  const estimate = stub => Math.max(...edgeNames(stub).map(name => Array.from(name).length)) * 8;
  const label = Math.min(edgeLabelLimit(width), Math.max(...out.map(stub => stub.labelWidth ?? estimate(stub))));
  const step = label + edgePad, columns = Math.max(1, Math.floor((width - edgePad) / step));
  const gutter = edgePad + label + 10;
  // When the two gutters would squeeze the boxes, stack names above and below them instead.
  const beside = width >= 2 * gutter + widestBox + 48;
  const rows = beside ? 1 : Math.ceil(out.length / (2 * columns));
  const top = 70 + (rows - 1) * linePitch;
  const sideSlots = beside ? Math.max(0, Math.ceil(out.length / 2) - columns) : 0;
  return { beside, columns, rows, step, label, top, gutter: beside ? gutter : 12,
    minHeight: 2 * top + Math.max(0, sideSlots - 1) * linePitch };
}

/** The boxes never lie on each other, because they would hide the lines between them. The diagram becomes higher until they fit,
 * but not higher than a list of them. Where that is not enough, they stand in rows. */
export function arrange(items, bundles, out, width, height) {
  const size = name => Math.max(74, Math.min(190, name.length * 7.6 + 30));
  if (diagramUsesGrid({ items, out })) {
    const columns = Math.max(1, Math.floor((width - 40) / 122));
    return { grid: true, height: Math.max(height, Math.ceil(items.length / columns) * 46 + 50),
      spots: new Map(items.map((item, i) => [item.key, { x: 78 + (i % columns) * 122, y: 44 + Math.floor(i / columns) * 46, width: 112, height: 34 }])) };
  }
  const n = items.length, at = new Map(items.map((item, i) => [item.key, i]));
  const edges = bundles.map(bundle => [at.get(bundle.a.key), at.get(bundle.b.key)]);
  const points = items.map((_, i) => [Math.cos(2 * Math.PI * i / n - Math.PI / 2), Math.sin(2 * Math.PI * i / n - Math.PI / 2)].map(v => v * Math.sqrt(n)));
  const ideal = 1.6;
  for (let round = 0; round < 400 && n > 1; round += 1) {
    const heat = 0.35 * (1 - round / 400) + 0.01;
    const push = points.map(() => [0, 0]);
    for (let i = 0; i < n; i += 1) for (let k = 0; k < i; k += 1) {
      const dx = points[i][0] - points[k][0], dy = points[i][1] - points[k][1], d = Math.max(0.05, Math.hypot(dx, dy));
      const f = ideal * ideal / (d * d);
      push[i][0] += dx * f; push[i][1] += dy * f; push[k][0] -= dx * f; push[k][1] -= dy * f;
    }
    for (const [i, k] of edges) {
      const dx = points[i][0] - points[k][0], dy = points[i][1] - points[k][1], f = Math.hypot(dx, dy) / ideal;
      push[i][0] -= dx * f; push[i][1] -= dy * f; push[k][0] += dx * f; push[k][1] += dy * f;
    }
    points.forEach((point, i) => {
      push[i][0] -= point[0] * 0.3; push[i][1] -= point[1] * 0.3;
      const d = Math.hypot(...push[i]) || 1, step = Math.min(d, heat);
      point[0] += push[i][0] / d * step; point[1] += push[i][1] / d * step;
    });
  }
  const widestBox = Math.max(...items.map(item => size(item.label ?? item.name)));
  const frame = out.length ? edgeSpace(out, width, widestBox) : null;
  const inset = frame?.gutter ?? 12, top = frame?.top ?? 40;
  const startX = frame ? Math.min(width / 2, inset + widestBox / 2) : 90;
  const verticalMargin = out.length ? top : 34;
  const bound = axis => [Math.min(...points.map(p => p[axis])), Math.max(...points.map(p => p[axis]))];
  const [x0, x1] = bound(0), [y0, y1] = bound(1);
  const fit = (value, low, high, from, to, most_) => {
    if (high - low < 1e-6) return (from + to) / 2;
    const span = Math.min(to - from, (high - low) * most_);
    return (from + to) / 2 + ((value - low) / (high - low) - 0.5) * span;
  };
  const drawn = (high, spots) => ({ grid: false, height: high, spots: new Map(items.map((item, i) => [item.key, spots[i]])) });
  // The pane can briefly have zero height while the surrounding controls are being laid out.
  const firstHeight = Math.max(height, frame?.minHeight ?? 0);
  for (let high = firstHeight, list = 2 * top + (n - 1) * pitch; high <= Math.max(firstHeight, list); high = Math.max(high + 1, Math.round(high * 1.25))) {
    const spots = spread(high);
    if (!crowded(spots)) return drawn(high, spots);
  }
  const { high, spots } = rows();
  return drawn(high, spots);

  /** Rows of boxes with sure distances. The order from top to bottom, and in a row from left to right, is that of the free drawing. */
  function rows() {
    const spots = items.map(item => ({ width: size(item.label ?? item.name), height: box.height })), all = [];
    let left = 0;
    for (const i of points.map((_, i) => i).sort((a, b) => points[a][1] - points[b][1] || a - b)) {
      if (!all.length || left < spots[i].width) { all.push([]); left = width - 2 * inset; }
      all.at(-1).push(i);
      left -= spots[i].width + 24;
    }
    const high = Math.max(firstHeight, 2 * top + (all.length - 1) * pitch), start = (high - (all.length - 1) * pitch) / 2;
    all.forEach((row, at) => {
      row.sort((a, b) => points[a][0] - points[b][0] || a - b);
      // The row stands as near to the free places of its boxes as the window lets it, so that the lines do not all lie on one another.
      const whole = row.reduce((sum, i) => sum + spots[i].width + 24, -24), middle = row.reduce((sum, i) => sum + fit(points[i][0], x0, x1, 0, width, Infinity), 0) / row.length;
      let x = Math.max(inset, Math.min(width - inset - whole, middle - whole / 2));
      for (const i of row) { Object.assign(spots[i], { x: x + spots[i].width / 2, y: start + at * pitch }); x += spots[i].width + 24; }
    });
    return { high, spots };
  }

  function spread(height) {
    const spots = items.map((item, i) => ({ width: size(item.label ?? item.name), height: box.height,
      x: fit(points[i][0], x0, x1, startX, width - startX, 95), y: fit(points[i][1], y0, y1, top, height - top, 75) }));
    for (let round = 0; round < 200; round += 1) {
      let moved = false;
      for (let i = 0; i < n; i += 1) for (let k = 0; k < i; k += 1) {
        const a = spots[i], b = spots[k];
        const ox = (a.width + b.width) / 2 + 14 - Math.abs(a.x - b.x), oy = box.height + 16 - Math.abs(a.y - b.y);
        if (ox <= 0 || oy <= 0) continue;
        moved = true;
        if (oy < ox) { const s = (a.y >= b.y ? 1 : -1) * oy / 2; a.y += s; b.y -= s; }
        else { const s = (a.x >= b.x ? 1 : -1) * ox / 2; a.x += s; b.x -= s; }
      }
      for (const spot of spots) {
        spot.x = Math.min(width - spot.width / 2 - inset, Math.max(spot.width / 2 + inset, spot.x));
        spot.y = Math.min(height - verticalMargin, Math.max(verticalMargin, spot.y));
      }
      if (!moved) break;
    }
    return spots;
  }
}

/** Tells whether two boxes leave no room for a line between them. */
const crowded = spots => spots.some((a, i) => spots.slice(0, i).some(b => (a.width + b.width) / 2 + 7 > Math.abs(a.x - b.x) && box.height + 8 > Math.abs(a.y - b.y)));

/** Links that leave stand at the edge of the diagram, next to the node that they start from. */
export function edgeStubs(out, spots, width, height) {
  if (!out.length) return [];
  const frame = edgeSpace(out, width, Math.max(...Array.from(spots.values(), spot => spot.width)));
  const bySide = { left: [], right: [], top: [], bottom: [] };
  const across = side => side === "top" || side === "bottom";
  const sideSlots = frame.beside ? 1 + Math.floor((height - 2 * frame.top) / linePitch) : 0;
  const capacity = side => across(side) ? frame.rows * frame.columns : sideSlots;
  for (const stub of out) {
    const from = spots.get(stub.item.key);
    const away = { left: from.x, right: width - from.x, top: from.y * 1.6, bottom: (height - from.y) * 1.6 };
    const score = side => away[side] + bySide[side].length * 90;
    const side = Object.keys(bySide).filter(side => bySide[side].length < capacity(side)).sort((a, b) => score(a) - score(b))[0];
    bySide[side].push({ ...stub, from });
  }
  const placed = [];
  for (const [side, stubs] of Object.entries(bySide)) {
    if (across(side)) {
      stubs.sort((a, b) => a.from.x - b.from.x);
      const pad = edgePad + frame.label / 2;
      for (let start = 0; start < stubs.length; start += frame.columns) {
        const row = stubs.slice(start, start + frame.columns), end = 26 + start / frame.columns * linePitch;
        const y = side === "top" ? end : height - end;
        place(row, "x", pad, width - pad, frame.step, x => ({ x, y, side }));
      }
    } else {
      stubs.sort((a, b) => a.from.y - b.from.y);
      const x = side === "left" ? edgePad : width - edgePad;
      place(stubs, "y", frame.top, height - frame.top, linePitch, y => ({ x, y, side }));
    }
  }
  return placed;

  function place(stubs, axis, low, high, gap, at) {
    let next = low;
    stubs.forEach((stub, i) => {
      // Stay near the node while leaving one slot for each name still to come.
      const one = Math.max(next, Math.min(stub.from[axis], high - (stubs.length - 1 - i) * gap));
      placed.push({ ...stub, ...at(one) });
      next = one + gap;
    });
  }
}
