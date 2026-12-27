// Lines of a drawing in pixels. A line is a list of parts, because it can go over the side of the map, and a part is
// a list of points.
const long = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
const lengthOf = part => part.reduce((sum, at, i) => i ? sum + long(part[i - 1], at) : 0, 0);

export const pathOf = parts => parts.map(part => `M${part.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}`).join("");

/** The same line `gap` pixels to the right of its direction. */
export function aside(parts, gap) {
  return parts.map(part => part.map(([x, y], i) => {
    const [a, b] = [part[Math.max(0, i - 1)], part[Math.min(part.length - 1, i + 1)]], size = long(a, b) || 1;
    return [x - (b[1] - a[1]) / size * gap, y + (b[0] - a[0]) / size * gap];
  }));
}

/** The point at a distance from the beginning, with the direction of the line there. */
export function pointAt(parts, distance) {
  let left = distance;
  for (const part of parts) for (let i = 1; i < part.length; i += 1) {
    const [a, b] = [part[i - 1], part[i]], size = long(a, b);
    if (left <= size || part === parts.at(-1) && i === part.length - 1) {
      const share = size ? left / size : 0;
      return { x: a[0] + (b[0] - a[0]) * share, y: a[1] + (b[1] - a[1]) * share, turn: Math.atan2(b[1] - a[1], b[0] - a[0]) };
    }
    left -= size;
  }
  return null;
}

export const length = parts => parts.reduce((sum, part) => sum + lengthOf(part), 0);

/** A line without its first and last pixels, or null when nothing would be left. */
export function trimmed(parts, start, end) {
  const whole = length(parts), to = whole - end;
  if (to - start < 1) return null;
  const out = [];
  let past = 0;
  for (const part of parts) {
    const kept = [];
    for (let i = 1; i < part.length; i += 1) {
      const [a, b] = [part[i - 1], part[i]], size = long(a, b), low = Math.max(start, past), high = Math.min(to, past + size);
      const at = distance => { const share = size ? (distance - past) / size : 0; return [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share]; };
      if (low < high) { if (!kept.length) kept.push(at(low)); kept.push(at(high)); }
      past += size;
    }
    if (kept.length) out.push(kept);
  }
  return out;
}
