// Where the things of a network stand in a drawing: pure functions of an answer and of the size of the window.

const letter = 6.2;

export function shortName(text, limit = 26) {
  const characters = Array.from(text);
  if (characters.length <= limit) return text;
  const left = Math.ceil((limit - 1) / 2);
  return `${characters.slice(0, left).join("")}…${characters.slice(left + 1 - limit).join("")}`;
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
