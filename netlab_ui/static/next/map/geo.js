// The world in Web Mercator: places, lines over its side, and the outline of land and states that NetLab gives.
const world = 1000;
export const project = ([lat, lon]) => {
  const y = Math.min(85, Math.max(-85, lat)) * Math.PI / 180;
  return [(lon + 180) / 360 * world, (0.5 - Math.log(Math.tan(Math.PI / 4 + y / 2)) / (2 * Math.PI)) * world];
};
export const unproject = ([x, y]) => [
  Math.atan(Math.sinh((0.5 - y / world) * 2 * Math.PI)) * 180 / Math.PI, (x % world + world) % world / world * 360 - 180];

/** Where the map begins, so that its side lies in the widest gap between the places. Zero is the usual map, from the date line. */
export function sideOf(spots) {
  const xs = [...new Set(spots.map(spot => project(spot)[0]))].sort((a, b) => a - b);
  let [widest, side] = [xs.length ? xs[0] + world - xs.at(-1) : world, 0];
  for (let i = 1; i < xs.length; i += 1) if (xs[i] - xs[i - 1] > widest + 1e-9) [widest, side] = [xs[i] - xs[i - 1], (xs[i] + xs[i - 1]) / 2];
  return side;
}
/** The place of x on a map that begins at a side. */
export const onMap = (x, side) => side + ((x - side) % world + world) % world;

/** A line between two points in pixels: one part, or two if the shorter way leads over the side of the map. */
export function partsOf([ax, ay], [bx, by], left, across) {
  if (Math.abs(bx - ax) <= across / 2) return [[ax, ay, bx, by]];
  const shift = bx > ax ? across : -across, edge = bx > ax ? left : left + across;
  const y = ay + (by - ay) * (edge - ax) / (bx - shift - ax || 1);
  return [[ax, ay, edge, y], [edge + shift, y, bx, by]];
}

let loading;
/** The outline of land and states. It is read once. */
export const loadLand = () => loading ??= fetch("/netlab/world.json").then(answer => answer.json()).then(readLand)
  .catch(error => { loading = undefined; throw error; });

/** Turns the coordinates of an outline into places on the map. */
export function readLand({ land, states, rings, detail }) {
  const placed = lines => lines.map(line => line.map(([lon, lat, level]) => [...project([lat, lon]), level]));
  return { land: placed(land), states: placed(states), rings, detail, drawn: new Map() };
}

const boxed = points => {
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of points) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return { points, x0, y0, x1, y1 };
};

const equator = 40075;  // In km.

// Less detail when far away: a point stays when its detail is at least 0.7 of a pixel at the equator.
function detailed({ detail, drawn, ...data }, scale) {
  const step = Math.max(0, Math.min(9, Math.floor(Math.log2(scale))));
  if (!drawn.has(step)) {
    const finest = Math.max(0, Math.log2(equator / (world * 2 ** step) * 0.7 / detail.smallest) / detail.step);
    const thin = line => line.filter(point => point[2] >= finest);
    const arcs = data.land.map(thin);
    drawn.set(step, {
      land: data.rings.map(ring => ring.flatMap(n => n >= 0 ? arcs[n] : [...arcs[~n]].reverse())).filter(ring => ring.length > 3).map(boxed),
      states: data.states.map(thin).filter(line => line.length > 1).map(boxed) });
  }
  return drawn.get(step);
}

// Cuts a ring at one side of the window. `side` is 0 for x and 1 for y.
function cut(ring, side, edge, keep) {
  const out = [];
  for (let i = 0; i < ring.length; i += 1) {
    const a = ring[(i || ring.length) - 1], b = ring[i], inA = keep(a[side], edge), inB = keep(b[side], edge);
    if (inA !== inB) { const t = (edge - a[side]) / (b[side] - a[side]); out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); }
    if (inB) out.push(b);
  }
  return out;
}

/** Paths in pixels for the part of the world in the window. A browser is slow with shapes far larger than the screen. */
export function outline(data, camera, width, height) {
  // A map that does not begin at the date line shows the end of the world and its beginning.
  const over = camera.x + width / 2 / camera.scale > world, main = part(data, camera, width, height);
  if (!over) return main;
  const next = part(data, { ...camera, x: camera.x - world }, width, height);
  return { land: main.land + next.land, states: main.states + next.states };
}

function part(data, camera, width, height) {
  const { land, states } = detailed(data, camera.scale), over = 12 / camera.scale;
  const x0 = camera.x - width / 2 / camera.scale - over, x1 = camera.x + width / 2 / camera.scale + over;
  const y0 = camera.y - height / 2 / camera.scale - over, y1 = camera.y + height / 2 / camera.scale + over;
  const more = (v, edge) => v >= edge, less = (v, edge) => v <= edge;
  const seen = shape => shape.x1 >= x0 && shape.x0 <= x1 && shape.y1 >= y0 && shape.y0 <= y1;
  const text = points => points.map(([x, y]) => `${((x - camera.x) * camera.scale + width / 2).toFixed(1)} ${((y - camera.y) * camera.scale + height / 2).toFixed(1)}`).join("L");
  const whole = shape => shape.x0 >= x0 && shape.x1 <= x1 && shape.y0 >= y0 && shape.y1 <= y1;
  const rings = land.filter(seen).map(shape => whole(shape) ? shape.points : cut(cut(cut(cut(shape.points, 0, x0, more), 0, x1, less), 1, y0, more), 1, y1, less));
  const lines = states.filter(seen).flatMap(({ points }) => {
    const runs = [];
    let run = null;
    for (let i = 1; i < points.length; i += 1) {
      const a = points[i - 1], b = points[i];
      if (Math.max(a[0], b[0]) < x0 || Math.min(a[0], b[0]) > x1 || Math.max(a[1], b[1]) < y0 || Math.min(a[1], b[1]) > y1) { run = null; continue; }
      if (!run) runs.push(run = [a]);
      run.push(b);
    }
    return runs;
  });
  return { land: rings.filter(ring => ring.length > 2).map(ring => `M${text(ring)}Z`).join(""), states: lines.map(line => `M${text(line)}`).join("") };
}
