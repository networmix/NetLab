// Where the things of a network stand in a drawing: pure functions of an answer and of the size of the window.

const letter = 6.2;
const margin = 44;

export function shortName(text, limit = 26) {
  const characters = Array.from(text);
  if (characters.length <= limit) return text;
  const left = Math.ceil((limit - 1) / 2);
  return `${characters.slice(0, left).join("")}…${characters.slice(left + 1 - limit).join("")}`;
}

// The largest round distance that a scale bar of at most the given width can show.
export function scaleBar(perKm, width) {
  const most = width / perKm;
  const power = 10 ** Math.floor(Math.log10(most));
  const km = [5, 2, 1].find(step => step * power <= most) * power;
  const [factor, unit] = km >= 1 ? [1, "km"] : km >= 0.001 ? [1000, "m"]
    : km >= 0.00001 ? [100_000, "cm"] : [1_000_000, "mm"];
  const amount = Number((km * factor).toPrecision(2));
  const text = `${amount >= 1 ? amount.toLocaleString("en-US") : amount} ${unit}`;
  return { km, width: km * perKm, text };
}

// Mercator's local length scale at a vertical map coordinate.
export function stretch({ equator_y, radius_km }, y) {
  return Math.cosh((equator_y - y) / radius_km);
}

// Chooses which names fit: the first ones win, and each takes the first side of its mark that is free.
// One that states its side stands there or nowhere.
export function placeLabels(labels, width, height, taken = []) {
  const boxes = [...taken, ...labels.map(({ x, y, reach }) => [x - reach - 3, y - reach - 3, x + reach + 3, y + reach + 3])];
  const free = (box, own) => box[0] >= 0 && box[1] >= 0 && box[2] <= width && box[3] <= height &&
    !boxes.some((other, i) => i !== own && box[0] < other[2] && other[0] < box[2] && box[1] < other[3] && other[1] < box[3]);
  return labels.flatMap((label, index) => {
    const { x, y, reach, side, label: text } = label;
    const size = text.length * letter;
    const away = reach + 6;
    const sides = { under: [x - size / 2, y + away + 9], over: [x - size / 2, y - away], right: [x + away, y + 4], left: [x - away - size, y + 4] };
    for (const [left, base] of side ? [sides[side]] : Object.values(sides)) {
      const box = [left, base - 10, left + size, base + 3];
      if (!free(box, taken.length + index)) continue;
      boxes.push(box);
      return [{ ...label, left, base, box }];
    }
    return [];
  });
}

// Stands things in rows, the first row at the bottom, or around an ellipse if they have no rows.
// Each network gets a part of the box as wide as its longest row. The answer is a point for each thing.
export function standInRows(things, [left, top, right, bottom]) {
  const networks = new Map();
  things.forEach((thing, i) => {
    const rows = networks.get(thing.network) ?? new Map();
    networks.set(thing.network, rows.set(thing.row, [...rows.get(thing.row) ?? [], i]));
  });
  const long = rows => Math.max(2, ...[...rows].map(([row, members]) => row === null ? Math.ceil(members.length / 2) : members.length));
  const total = [...networks.values()].reduce((sum, rows) => sum + long(rows), 0);
  const points = [];
  let from = left;
  for (const rows of networks.values()) {
    const width = (right - left) * long(rows) / total, middle = from + width / 2;
    if (rows.has(null)) {
      const members = [...rows.values()].flat();
      const rx = members.length > 1 ? width / 2 : 0, ry = members.length > 1 ? (bottom - top) / 2 : 0;
      members.forEach((i, k) => {
        const angle = 2 * Math.PI * k / members.length - Math.PI / 2;
        points[i] = { x: middle + rx * Math.cos(angle) * (total > long(rows) ? .8 : 1), y: (top + bottom) / 2 + ry * Math.sin(angle) };
      });
    } else {
      const highest = Math.max(...rows.keys());
      for (const [row, members] of rows) {
        members.forEach((i, k) => {
          points[i] = { x: from + width * (k + .5) / members.length, y: highest ? bottom - (bottom - top) * row / highest : (top + bottom) / 2 };
        });
      }
    }
    from += width;
  }
  return points;
}

// The view from above, or from the side with two planes: links on the upper one and routes on the lower one.
// Both planes slide a point sideways alike, so it stands above itself.
export function planes(width, height, layered) {
  const flat = { matrix: [1, 0, 0, 1, 0, 0], at: point => point };
  if (!layered) return { routes: flat, links: flat };
  const plane = down => {
    const lean = .3 * width / height, squash = .43, shrink = .8;
    const matrix = [shrink, 0, -lean * shrink, squash, (width - shrink * width + lean * shrink * height) / 2, down];
    const [a, , c, d, e, f] = matrix;
    return { matrix, at: ({ x, y }) => ({ x: a * x + c * y + e, y: d * y + f }) };
  };
  return { links: plane(.05 * height), routes: plane(.53 * height) };
}

// Puts the sites of an answer in a window: cities on the map, or sites in rows when there is no map.
// A row below a map holds the sites that it has no place for.
export function layoutNetwork({ map, cities, sites }, width, height, camera) {
  const move = ({ x, y }) => ({ x: (x - width / 2) * camera.scale + width / 2 + camera.x,
    y: (y - height / 2) * camera.scale + height / 2 + camera.y });
  const alone = i => ({ ...sites[i], label: shortName(sites[i].name), key: `site:${JSON.stringify(sites[i].ref)}`, sites: [i] });
  if (map.layout !== "map") {
    const at = standInRows(sites, [margin, 1.6 * margin, width - margin, height - margin]);
    const marks = sites.map((_, i) => ({ ...alone(i), ...move(at[i]) }));
    return { marks, points: marks, place: null };
  }
  const [west, north, east, south] = map.extent;
  const loose = sites.flatMap(({ city }, i) => city == null ? [i] : []);
  const room = height - (loose.length ? margin : 0);
  const perKm = Math.min(width / (east - west), room / (south - north)) * camera.scale;
  const middle = move({ x: width / 2, y: room / 2 });
  const place = { x: middle.x - (west + east) / 2 * perKm, y: middle.y - (north + south) / 2 * perKm, perKm, room };
  const members = cities.map(() => []);
  sites.forEach(({ city }, i) => { if (city != null) members[city].push(i); });
  const marks = cities.flatMap((city, k) => members[k].length ? [{
    ...city, key: `city:${k}`, city: k, sites: members[k], source: sites[members[k][0]].source,
    state: joint(members[k].map(i => sites[i].state)), x: place.x + city.x * perKm, y: place.y + city.y * perKm }] : []);
  loose.forEach((i, k) => marks.push({ ...alone(i), loose: true, x: width * (k + 1) / (loose.length + 1), y: height - margin / 2 - 8 }));
  const points = [];
  for (const mark of marks) for (const i of mark.sites) points[i] = mark;
  return { marks, points, place };
}

const same = (found, a, b) => found.size === 2 && found.has(a) && found.has(b);

// Where a boundary stands among the marks: those on its side, and its corridors between marks in the direction of the
// traffic, with the routes of their links and the end outside the side. A place is known by its site, as two places can
// have one name. The side is marked only as a whole.
export function corridorsOf({ cities, sites, lines }, { refs, place_count: count, direction, corridors }, marks) {
  const stand = new Map(marks.flatMap(mark => mark.sites.map(site => [site, mark])));
  const key = ({ kind, id }) => JSON.stringify([kind, id]);
  const at = new Map(marks.map(mark => {
    const { city, ref } = sites[mark.sites[0]];
    return [key(city == null ? ref : cities[city].site), mark];
  }));
  const inside = refs.flatMap(ref => at.get(key(ref)) ?? []);
  return {
    inside: inside.length < count ? [] : inside,
    corridors: corridors.flatMap(({ refs: ends, capacity, load }) => {
      const [from, to] = (direction === "in" ? [...ends].reverse() : ends).map(ref => at.get(key(ref)));
      if (!from || !to) return [];
      const own = lines.filter(line => same(new Set(line.ends.map(end => stand.get(end))), from, to));
      return [{ from, to, end: direction === "in" ? from : to, capacity, load, routes: [...new Set(own.flatMap(line => line.routes))] }];
    }),
  };
}

// The state of several things together.
export function joint(states) {
  if (states.every(state => state === "down")) return "down";
  return states.some(state => state !== "up") ? "reduced" : "up";
}

// The size of the drawing of an inside, with room for its names.
export function insetSize({ parts }) {
  const rows = new Map();
  for (const { network, row } of parts) {
    const key = `${network}:${row}`;
    rows.set(key, (rows.get(key) ?? 0) + 1);
  }
  const ring = parts.some(part => part.row === null);
  if (parts.length <= 4) return { width: 118, height: 118, round: true };
  const longest = Math.max(...rows.values()), high = new Set(parts.map(part => part.row)).size;
  if (ring) return { width: Math.min(420, 90 + 16 * parts.length), height: Math.min(260, 80 + 10 * parts.length), round: false };
  return { width: Math.min(560, Math.max(150, 26 * longest + 30)), height: Math.min(260, 40 + 46 * high), round: false };
}

// Finds a free spot for the drawing of each inside near the place it belongs to. It stays inside the window,
// away from the others, and covers as few marks as it can.
export function placeInsets(insets, marks, width, height, taken) {
  const title = 20, step = 20, placed = [...taken];
  return insets.map(({ x, y, title: name, width: w, height: h }) => {
    let best;
    const side = Math.max(6, (name.length * letter - w) / 2 + 6);
    const most = { x: width - w - side, y: height - h - 4 };
    for (let left = side; left <= most.x; left += step) {
      for (let top = title; top <= most.y; top += step) {
        const box = [left - side, top - title, left + w + side, top + h + 4];
        if (placed.some(other => box[0] < other[2] && other[0] < box[2] && box[1] < other[3] && other[1] < box[3])) continue;
        const near = Math.hypot(Math.max(box[0] - x, 0, x - box[2]), Math.max(box[1] - y, 0, y - box[3]));
        const covered = marks.filter(mark => mark.x > box[0] - 6 && mark.x < box[2] + 6 && mark.y > box[1] - 6 && mark.y < box[3] + 12).length;
        const cost = covered * 90 + Math.abs(near - 34) + Math.hypot(left + w / 2 - x, top + h / 2 - y) / 4;
        if (!best || cost < best.cost) best = { cost, left, top, box };
      }
    }
    if (!best) return null;
    placed.push(best.box);
    return { left: best.left, top: best.top };
  });
}
