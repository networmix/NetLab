// Place an explanation around its trigger, leaving as much of the surrounding controls usable as possible.
const margin = 8, gap = 6;
const clamp = (value, least, most) => Math.max(least, Math.min(most, value));
const rect = (left, top, width, height, fromBottom = false, side) => ({ left, top, right: left + width, bottom: top + height, width, height, fromBottom, side });
const meets = (a, b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
const fits = (room, at, right, bottom) => room.left >= margin && room.right <= right && room.top >= margin && room.bottom <= bottom
  && room.width > 0 && room.height > 0 && !meets(room, at);
const overlap = (a, b) => {
  const left = Math.max(a.left, b.left), top = Math.max(a.top, b.top);
  return rect(left, top, Math.min(a.right, b.right) - left, Math.min(a.bottom, b.bottom) - top);
};

/** Visit the part of a table body that the tooltip might cover. Its rows are in vertical order. */
function* rowsNear(body, room) {
  const { rows } = body;
  let first = 0, end = rows.length;
  while (first < end) {
    const middle = Math.floor((first + end) / 2), bounds = rows[middle].getBoundingClientRect();
    // A row without a box has no place in that order. The ordinary table traversal also handles it.
    if (!bounds.height) { yield* rows; return; }
    if (bounds.bottom <= room.top) first = middle + 1;
    else end = middle;
  }
  for (let i = first; i < rows.length; i += 1) {
    if (rows[i].getBoundingClientRect().top >= room.bottom) break;
    yield rows[i];
  }
}

/** Descend only into branches that could meet one of the proposed rectangles. */
function* controlsNear(host, trigger, box, selector, room) {
  const children = host.tagName === "TBODY" ? rowsNear(host, room) : host.children;
  for (const node of children) {
    if (node === box || node === trigger) continue;
    const bounds = node.getBoundingClientRect(), contents = !bounds.width && !bounds.height && getComputedStyle(node).display === "contents";
    if (!contents && !meets(bounds, room)) continue;
    if (node.matches(selector) && !node.contains(trigger) && !node.matches(":disabled, [aria-disabled=true], a:not([href])")) {
      yield { node, bounds };
    }
    yield* controlsNear(node, trigger, box, selector, room);
  }
}

function covered(room, controls) {
  let area = 0, clear = room.height;
  for (const { node, bounds } of controls) {
    const part = overlap(room, bounds);
    if (part.width <= 0 || part.height <= 0) continue;
    // The box can cross a scrolling edge or an overlay. Count the control only where it receives the pointer.
    const hasPointer = (x, y) => node.contains(document.elementFromPoint(part.left + x * part.width, part.top + y * part.height));
    if (hasPointer(0.5, 0.5) || hasPointer(0.1, 0.1) || hasPointer(0.9, 0.1) || hasPointer(0.1, 0.9) || hasPointer(0.9, 0.9)) {
      area += part.width * part.height;
      clear = Math.min(clear, room.fromBottom ? room.bottom - part.bottom : part.top - room.top);
    }
  }
  return { area, clear };
}

/** Move an open tip with its trigger. Score other positions only when it can no longer fit on this side. */
function followSide(at, { side, width, height, offset }, right, bottom) {
  if (side === "above" || side === "below") {
    const top = side === "above" ? at.top - gap - height : Math.max(margin, at.bottom + gap);
    return rect(clamp(at.left + offset, margin, right - width), top, width, height);
  }
  const left = side === "left" ? at.left - gap - width : at.right + gap;
  return rect(left, clamp(at.top + offset, margin, bottom - height), width, height);
}

export function placeTip(trigger, box, selector, previous) {
  const at = trigger.getBoundingClientRect(), { style } = box, right = innerWidth - margin, bottom = innerHeight - margin;
  function move({ left, top }) {
    style.left = `${left}px`;
    style.top = `${top}px`;
    style.visibility = "";
  }
  if (previous) {
    const room = followSide(at, previous, right, bottom);
    if (fits(room, at, right, bottom)) { move(room); return previous; }
  }
  const scroll = box.scrollTop;
  style.visibility = "hidden";
  style.width = style.maxHeight = "";
  const { width, height } = box.getBoundingClientRect();
  const below = bottom - at.bottom - gap, above = at.top - gap - margin;
  const x = clamp(at.left, margin, right - width);
  const vertical = [];
  if (below > 0) vertical.push(rect(x, Math.max(margin, at.bottom + gap), width, Math.min(height, below), false, "below"));
  if (above > 0) {
    const h = Math.min(height, above), room = rect(x, at.top - gap - h, width, h, true, "above");
    if (below < height && above > below) vertical.unshift(room);
    else vertical.push(room);
  }
  const end = clamp(at.right - width, margin, right - width);
  const rooms = [...vertical, ...end === x ? [] : vertical.map(room => ({ ...room, left: end, right: end + width }))];
  for (const [side, available] of [["right", right - at.right - gap], ["left", at.left - gap - margin]]) {
    if (available < Math.min(width, 120)) continue;
    const w = Math.min(width, available);
    style.width = `${w}px`;
    const h = Math.min(box.getBoundingClientRect().height, bottom - margin);
    const left = side === "left" ? at.left - gap - w : at.right + gap;
    const top = clamp(at.top, margin, bottom - h), alignBottom = clamp(at.bottom - h, margin, bottom - h);
    rooms.push(rect(left, top, w, h, false, side));
    if (top !== alignBottom) rooms.push(rect(left, alignBottom, w, h, true, side));
  }
  const valid = rooms.filter(room => fits(room, at, right, bottom));
  if (!valid.length) return null;
  // Keep a useful reading area when there is space for it. In a short window, use what fits.
  const minimum = Math.min(48, height, Math.max(...valid.map(room => room.height)));
  const places = valid.filter(room => room.height >= minimum);
  const host = trigger.closest("dialog") ?? document.body;
  let best = places[0], least = Infinity, shorter = null;
  for (const room of places) {
    const { area, clear } = covered(room, controlsNear(host, trigger, box, selector, room));
    if (area < least) { best = room; least = area; }
    if (!area) break;
    if (clear >= minimum && (!shorter || clear > shorter.height)) {
      const top = room.fromBottom ? room.bottom - clear : room.top;
      shorter = rect(room.left, top, room.width, clear, room.fromBottom, room.side);
    }
  }
  // When every full-sized position covers a control, stop before a control if enough text will still fit. The button of
  // an explanation is its last line, so such a box keeps its height.
  if (least && shorter && !box.querySelector("button")) best = shorter;
  style.width = `${best.width}px`;
  style.maxHeight = `${best.height}px`;
  move(best);
  if (scroll) box.scrollTop = scroll;
  const { side, width: placedWidth, height: placedHeight } = best;
  const offset = side === "left" || side === "right" ? best.top - at.top : best.left - at.left;
  return { side, width: placedWidth, height: placedHeight, offset };
}
