// Places the nodes of a diagram. The same network always gets the same picture.
export const box = { width: 118, height: 36 };
const most = 60, pitch = box.height + 24;
export const diagramUsesGrid = ({ items, out }) => items.length > most || out.length > 40;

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
  const side = out.length ? 130 : 30, top = out.length ? 70 : 40;
  // Keep the two lines of an edge label clear of the boxes, even when the boxes spread apart.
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
  const firstHeight = out.length ? Math.max(height, 2 * top) : height;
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
      if (!all.length || left < spots[i].width) { all.push([]); left = width - 24; }
      all.at(-1).push(i);
      left -= spots[i].width + 24;
    }
    const high = Math.max(height, 2 * top + (all.length - 1) * pitch), start = (high - (all.length - 1) * pitch) / 2;
    all.forEach((row, at) => {
      row.sort((a, b) => points[a][0] - points[b][0] || a - b);
      // The row stands as near to the free places of its boxes as the window lets it, so that the lines do not all lie on one another.
      const whole = row.reduce((sum, i) => sum + spots[i].width + 24, -24), middle = row.reduce((sum, i) => sum + fit(points[i][0], x0, x1, 0, width, Infinity), 0) / row.length;
      let x = Math.max(12, Math.min(width - 12 - whole, middle - whole / 2));
      for (const i of row) { Object.assign(spots[i], { x: x + spots[i].width / 2, y: start + at * pitch }); x += spots[i].width + 24; }
    });
    return { high, spots };
  }

  function spread(height) {
    const spots = items.map((item, i) => ({ width: size(item.label ?? item.name), height: box.height,
      x: fit(points[i][0], x0, x1, side + 60, width - side - 60, 95), y: fit(points[i][1], y0, y1, top, height - top, 75) }));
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
        spot.x = Math.min(width - spot.width / 2 - 12, Math.max(spot.width / 2 + 12, spot.x));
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
  const sides = { left: [], right: [], top: [], bottom: [] };
  for (const stub of out) {
    const from = spots.get(stub.item.key);
    const away = { left: from.x, right: width - from.x, top: (from.y) * 1.6, bottom: (height - from.y) * 1.6 };
    const order = Object.keys(away).sort((a, b) => (away[a] + sides[a].length * 90) - (away[b] + sides[b].length * 90));
    sides[order[0]].push({ ...stub, from });
  }
  const placed = [];
  for (const [side, stubs] of Object.entries(sides)) {
    const flat = side === "top" || side === "bottom";
    stubs.sort((a, b) => flat ? a.from.x - b.from.x : a.from.y - b.from.y);
    const gap = flat ? 132 : 40, long = flat ? width : height;
    let last = -Infinity;
    const at = stubs.map(stub => last = Math.max(last + gap, flat ? stub.from.x : stub.from.y));
    const over = Math.max(0, (at.at(-1) ?? 0) - (long - (flat ? 70 : 30)));
    stubs.forEach((stub, i) => placed.push({ ...stub, side,
      x: flat ? at[i] - over : side === "left" ? 14 : width - 14, y: flat ? side === "top" ? 26 : height - 26 : at[i] - over }));
  }
  return placed;
}
