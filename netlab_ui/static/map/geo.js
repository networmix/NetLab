// The world in Web Mercator: places, the shortest lines between them, and the outline of land and states that NetLab gives.
const world = 1000;
export const project = ([lat, lon]) => {
  const y = Math.min(85, Math.max(-85, lat)) * Math.PI / 180;
  return [(lon + 180) / 360 * world, (0.5 - Math.log(Math.tan(Math.PI / 4 + y / 2)) / (2 * Math.PI)) * world];
};
export const unproject = ([x, y]) => [
  Math.atan(Math.sinh((0.5 - y / world) * 2 * Math.PI)) * 180 / Math.PI, (x % world + world) % world / world * 360 - 180];

/**
 * The camera that shows a mark, or a line with room between its ends, inside the window. It is the same camera if that
 * is so already. `points` are on the map of the camera: one for a mark, and the whole line from end to end.
 */
export function cameraFor(camera, points, width, height) {
  const [[x0, x1], [y0, y1]] = [0, 1].map(axis => { const all = points.map(point => point[axis]); return [Math.min(...all), Math.max(...all)]; });
  const [a, b] = [points[0], points.at(-1)], apart = Math.hypot(b[0] - a[0], b[1] - a[1]), [aside, above] = [width, height].map(size => Math.min(60, size / 4));
  const most = Math.min((width - 2 * aside) / (x1 - x0), (height - 2 * above) / (y1 - y0)), scale = Math.min(Math.max(camera.scale, apart ? 64 / apart : 0), most);
  if (scale !== camera.scale) return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, scale };
  // The shortest way brings it in.
  const into = (at, low, high, room) => Math.min(Math.max(at, high - room / scale), low + room / scale);
  const [x, y] = [into(camera.x, x0, x1, width / 2 - aside), into(camera.y, y0, y1, height / 2 - above)];
  return x === camera.x && y === camera.y ? camera : { x, y, scale };
}

/**
 * How far to move the marks { x, y, reach } of a window, so that those in it do not lie under the boxes [left, top, right, bottom]
 * at its bottom right. Up or to the left: the way that leaves fewer covered, then fewer outside, then the shorter one.
 */
export function clearOf(marks, boxes, width, height) {
  const inside = marks.filter(({ x, y }) => x >= 0 && x <= width && y >= 0 && y <= height);
  const covers = ({ x, y, reach }, [dx, dy]) => boxes.some(([left, top, right, bottom]) => x + dx + reach > left && x + dx - reach < right && y + dy + reach > top && y + dy - reach < bottom);
  const hidden = inside.filter(one => covers(one, [0, 0]));
  if (!hidden.length) return [0, 0];
  const past = (axis, side) => Math.min(...boxes.map(box => box[side])) - Math.max(...hidden.map(one => one[axis] + one.reach)) - 4;
  const ways = [[0, 0], [0, past("y", 1)], [past("x", 0), 0]].map(by => ({
    by, covered: marks.filter(one => covers(one, by)).length, lost: inside.filter(({ x, y }) => x + by[0] < 0 || y + by[1] < 0).length, far: Math.abs(by[0] + by[1]) }));
  return ways.sort((a, b) => a.covered - b.covered || a.lost - b.lost || a.far - b.far)[0].by;
}

/** Where the map begins, so that its side lies in the widest gap between the places. Zero is the usual map, from the date line. */
export function sideOf(spots) {
  const xs = [...new Set(spots.map(spot => project(spot)[0]))].sort((a, b) => a - b);
  let [widest, side] = [xs.length ? xs[0] + world - xs.at(-1) : world, 0];
  for (let i = 1; i < xs.length; i += 1) if (xs[i] - xs[i - 1] > widest + 1e-9) [widest, side] = [xs[i] - xs[i - 1], (xs[i] + xs[i - 1]) / 2];
  return side;
}
/** The place of x on a map that begins at a side. */
export const onMap = (x, side) => side + ((x - side) % world + world) % world;

const vector = ([lat, lon]) => {
  const [a, b] = [lat * Math.PI / 180, lon * Math.PI / 180];
  return [Math.cos(a) * Math.cos(b), Math.cos(a) * Math.sin(b), Math.sin(a)];
};
const point = ([x, y, z]) => [Math.atan2(z, Math.hypot(x, y)) * 180 / Math.PI, Math.atan2(y, x) * 180 / Math.PI];
const chord = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Whether any known points in different parts of a family are close. */
export function neighbouringParts(parts, limit) {
  const directions = parts.map(places => places.map(vector));
  for (let i = 1; i < directions.length; i += 1) {
    for (let j = 0; j < i; j += 1) {
      if (directions[i].some(a => directions[j].some(b => chord(a, b) < limit))) return true;
    }
  }
  return false;
}

/** The spherical center when the known points are all close to each other. */
export function groupPoint(members, limit) {
  const places = members.filter(Boolean).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (!places.length) return null;
  const unique = places.filter((spot, i) => i === 0 || spot[0] !== places[i - 1][0] || spot[1] !== places[i - 1][1]);
  if (unique.length === 1) return unique[0];
  const directions = unique.map(vector);
  const sum = [0, 0, 0];
  for (const spot of places) {
    const [x, y, z] = vector(spot);
    sum[0] += x; sum[1] += y; sum[2] += z;
  }
  const length = Math.hypot(...sum);
  if (!length) return null;
  const center = sum.map(axis => axis / length), radius = Math.max(...directions.map(at => chord(center, at)));
  // The center stays inside the cap around each member if every pair is close.
  if (radius > limit + 1e-12) return null;
  if (radius >= limit / 2 - 1e-12) {
    for (let i = 1; i < directions.length; i += 1) {
      for (let j = 0; j < i; j += 1) if (chord(directions[i], directions[j]) >= limit) return null;
    }
  }
  const [lat, lon] = point(sum);
  return [lat, Math.abs(lat) === 90 ? 0 : lon === -180 ? 180 : lon];
}

/** The shortest way over the ground between two points, as places on the map. It goes on over the date line. */
export function arcOf(from, to) {
  const [p, q] = [vector(from), vector(to)], angle = Math.acos(Math.min(1, Math.max(-1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2])));
  const parts = Math.min(48, Math.max(1, Math.ceil(angle * 180 / Math.PI))), whole = Math.sin(angle), points = [project(from)];
  for (let i = 1; i <= parts; i += 1) {
    // Between two opposite ends of the world every way is the shortest, so the line is straight there.
    const [m, n] = whole < 1e-9 ? [1 - i / parts, i / parts] : [Math.sin((1 - i / parts) * angle) / whole, Math.sin(i / parts * angle) / whole];
    const unit = [0, 1, 2].map(k => m * p[k] + n * q[k]), last = points.at(-1)[0];
    const next = i === parts ? project(to) : project(point(unit));
    points.push([next[0] + Math.round((last - next[0]) / world) * world, next[1]]);
  }
  return points;
}

/** The parts of an arc on a map that begins at a side. A line that leaves over one side comes in at the other. */
export function partsOf(points, side) {
  const turn = x => Math.floor((x - side) / world), parts = [[]];
  let last = null;
  for (const [x, y] of points) {
    const now = turn(x);
    if (last && now !== last.turn) {
      const right = now > last.turn, edge = side + world * Math.max(now, last.turn), cut = last.y + (y - last.y) * (edge - last.x) / (x - last.x);
      parts.at(-1).push([right ? side + world : side, cut]);
      parts.push([[right ? side : side + world, cut]]);
    }
    parts.at(-1).push([x - now * world, y]);
    last = { x, y, turn: now };
  }
  return parts;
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
