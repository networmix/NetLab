import { element, svgElement } from "./dom.js";

const columnGap = 168;
const stripGap = 108;
const rowGap = 74;
const margin = 52;

function wireKey({ from, to }) {
  return JSON.stringify(from < to ? [from, to] : [to, from]);
}

function edgeCurves(edges, positions, bypasses) {
  const bundles = new Map();
  for (const edge of edges) {
    const key = wireKey(edge);
    if (!bundles.has(key)) bundles.set(key, []);
    bundles.get(key).push(edge);
  }
  const curves = new Map();
  for (const bundle of bundles.values()) {
    bundle.forEach(({ id, from, to }, index) => {
      const a = positions.get(from);
      const b = positions.get(to);
      const lane = index - (bundle.length - 1) / 2;
      if (from === to) {
        const rise = 42 + index * 16;
        curves.set(id, [a, [a[0] - rise, a[1] - rise], [a[0] + rise, a[1] - rise], a]);
        return;
      }
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
      const length = Math.hypot(dx, dy);
      const bend = lane * (from < to ? 1 : -1) * 28;
      const offsetX = -dy / length * bend;
      const lower = bypasses.has(id) ? Math.max(a[1], b[1]) + 35 + 12 * index : null;
      const offsetY = dx / length * bend;
      curves.set(id, [
        a,
        [a[0] + dx / 3 + offsetX, lower ?? a[1] + dy / 3 + offsetY],
        [b[0] - dx / 3 + offsetX, lower ?? b[1] - dy / 3 + offsetY],
        b,
      ]);
    });
  }
  return curves;
}

// Keep the declared route segments aligned even when a separate carrier shortens the drawing graph.
function drawingBackbone(edges) {
  const segments = edges.filter(edge => edge.segment);
  if (!segments.length) return { rankEdges: edges, bypasses: new Set() };
  const parents = new Map();
  function root(id) {
    if (!parents.has(id)) parents.set(id, id);
    let at = id;
    while (parents.get(at) !== at) at = parents.get(at);
    while (id !== at) {
      const next = parents.get(id);
      parents.set(id, at);
      id = next;
    }
    return at;
  }
  for (const { from, to } of segments) parents.set(root(from), root(to));
  const bypasses = new Set();
  for (const { id, from, to, segment } of edges) {
    if (segment) continue;
    const left = root(from);
    const right = root(to);
    if (left === right && from !== to) bypasses.add(id);
    else parents.set(left, right);
  }
  return { rankEdges: edges.filter(edge => !bypasses.has(edge.id)), bypasses };
}

export function layoutTopology(nodes, edges, start = null, aspect = 2) {
  const { rankEdges, bypasses } = drawingBackbone(edges);
  const neighbours = new Map(nodes.map(({ id }) => [id, new Set()]));
  for (const { from, to } of rankEdges) {
    neighbours.get(from).add(to);
    neighbours.get(to).add(from);
  }
  const roots = neighbours.has(start) ? [start, ...neighbours.keys()] : neighbours.keys();
  const positions = new Map();
  const visited = new Set();
  let top = margin;
  for (const root of roots) {
    if (visited.has(root)) continue;
    const columns = [];
    const queue = [[root, 0]];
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
    const largest = columns.reduce((count, column) => Math.max(count, column.length), 1);
    // Wide ranks use several strips so fitting a fabric does not shrink every wire to a sliver.
    const rows = largest <= 12 ? largest
      : Math.max(4, Math.ceil(Math.sqrt(largest * columnGap / (rowGap * aspect))));
    let left = margin;
    for (const column of columns) {
      const strips = Math.ceil(column.length / rows);
      const stripRows = Math.ceil(column.length / strips);
      for (let strip = 0; strip < strips; strip++) {
        const members = column.slice(strip * stripRows, (strip + 1) * stripRows);
        const offset = (rows - members.length) * rowGap / 2;
        members.forEach((id, row) =>
          positions.set(id, [left + strip * stripGap, top + offset + row * rowGap]));
      }
      left += columnGap + (strips - 1) * stripGap;
    }
    top += rows * rowGap + 2 * margin / 3;
  }
  return { positions, curves: edgeCurves(edges, positions, bypasses) };
}

function interpolate(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function splitCurve([a, b, c, d], t) {
  const e = interpolate(a, b, t);
  const f = interpolate(b, c, t);
  const g = interpolate(c, d, t);
  const h = interpolate(e, f, t);
  const i = interpolate(f, g, t);
  const j = interpolate(h, i, t);
  return [[a, e, h, j], [j, i, g, d]];
}

function pathData([start, ...rest]) {
  return `M ${start.join(" ")} C ${rest.map(point => point.join(" ")).join(" ")}`;
}

export function clipWire(curve, cuts) {
  let remaining = curve;
  let previous = 0;
  const paths = [];
  const crosses = [];
  for (const cut of cuts) {
    const point = splitCurve(curve, cut)[1][0];
    const left = splitCurve(curve, cut - .026)[1][0];
    const right = splitCurve(curve, cut + .026)[1][0];
    const relativeStart = (cut - .026 - previous) / (1 - previous);
    const relativeEnd = (cut + .026 - previous) / (1 - previous);
    paths.push(splitCurve(remaining, relativeStart)[0]);
    remaining = splitCurve(remaining, relativeEnd)[1];
    previous = cut + .026;
    crosses.push({ point, left, right });
  }
  return { paths: [...paths, remaining], crosses };
}

function drawCut({ point: [x, y], left, right }) {
  const direction = Math.atan2(right[1] - left[1], right[0] - left[0]);
  return svgElement("path", {
    class: "topology-cut",
    d: "M -3.2 -3.2 L 3.2 3.2 M -3.2 3.2 L 3.2 -3.2",
    transform: `translate(${x} ${y}) rotate(${direction * 180 / Math.PI})`,
  });
}

function labelAt([x, y], text, isWire = false) {
  return svgElement("text", {
    x, y,
    class: isWire ? "topology-label topology-wire-label" : "topology-label topology-node-label",
  }, text);
}

function drawWire(edge, curve) {
  const { paths, crosses } = clipWire(curve, edge.cuts ?? []);
  const [x, y] = splitCurve(curve, .5)[1][0];
  const wire = svgElement("g", {
    class: "topology-object", "data-tone": edge.tone, "data-expanded": edge.expanded ? "" : null,
  });
  if (edge.expanded) wire.append(svgElement("title", {}, edge.label));
  wire.append(svgElement("path", { class: "topology-hit", d: pathData(curve) }));
  for (const segment of paths) {
    wire.append(svgElement("path", { class: "topology-wire", d: pathData(segment) }));
  }
  for (const cross of crosses) wire.append(drawCut(cross));
  for (const { position, reversed } of edge.arrows ?? []) {
    const [before, after] = splitCurve(curve, position);
    const [ax, ay] = after[0];
    const [bx, by] = before[2];
    const heading = Math.atan2(ay - by, ax - bx) * 180 / Math.PI + (reversed ? 180 : 0);
    wire.append(svgElement("path", {
      class: "topology-wire topology-arrow",
      d: "M -3.5 -3 L 3 0 L -3.5 3",
      transform: `translate(${ax} ${ay}) rotate(${heading})`,
    }));
  }
  wire.append(labelAt([x, y - 11], edge.label, true));
  return wire;
}

function drawNode(node, [x, y]) {
  return svgElement("g", { class: "topology-object", "data-tone": node.tone },
    svgElement("circle", { class: "topology-node-hit", cx: x, cy: y, r: 12 }),
    svgElement("circle", { class: "topology-node", cx: x, cy: y, r: 6 }),
    labelAt([x, y + 21], node.label),
  );
}

export function mountTopology(root, { layer, title, signal, onSelect }) {
  const caption = element("figcaption", { class: "topology-header" },
    element("span", { class: "topology-title" }, title),
  );
  const canvas = svgElement("svg", {
    class: "topology-canvas",
    role: "img",
    tabindex: "0",
    "aria-label": `${title}. Use arrow keys to pan, plus and minus to zoom.`,
  });
  const scene = svgElement("g");
  canvas.append(scene);
  const figure = element("figure", {
    class: "topology", "data-layer": layer, "data-selectable": onSelect ? "" : null,
  }, caption, canvas);
  root.append(figure);
  const objects = new Map();
  let graph;
  let start;
  let placement;
  let placementAspect;
  let dense;
  let selected;
  let related = new Set();
  let endpoints = new Set();
  let camera;
  let drag;
  let minimumScale = .06;

  function viewportAspect(width, height) {
    return width && height ? Math.max(.75, Math.round(width / height * 4) / 4) : 2;
  }

  function paintCamera() {
    const { x, y, scale } = camera;
    scene.setAttribute("transform", `matrix(${scale} 0 0 ${scale} ${x} ${y})`);
    canvas.toggleAttribute("data-compact-labels", scale < .56);
    canvas.toggleAttribute("data-dense-overview", dense && scale < 1.1);
  }

  function mark(id, glyph) {
    glyph.toggleAttribute("data-selected", id === selected);
    glyph.toggleAttribute("data-related", related.has(id));
    glyph.toggleAttribute("data-endpoint", endpoints.has(id));
  }

  function draw(width, height) {
    const aspect = viewportAspect(width, height);
    if (!placement || dense && aspect !== placementAspect) {
      placement = layoutTopology(graph.nodes, graph.edges, start, aspect);
      placementAspect = aspect;
    }
    objects.clear();
    const glyphs = document.createDocumentFragment();
    function store(id, glyph) {
      glyph.setAttribute("data-object-id", id);
      objects.set(id, glyph);
      mark(id, glyph);
      glyphs.append(glyph);
    }
    for (const edge of graph.edges) store(edge.id, drawWire(edge, placement.curves.get(edge.id)));
    for (const node of graph.nodes) store(node.id, drawNode(node, placement.positions.get(node.id)));
    scene.replaceChildren(glyphs);
  }

  function fit() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!objects.size || !width || !height) return;
    const aspect = viewportAspect(width, height);
    if (dense && aspect !== placementAspect) draw(width, height);
    // Measure the world coordinates at the same camera and label metrics on every fit.
    scene.removeAttribute("transform");
    canvas.setAttribute("data-measuring-fit", "");
    const bounds = scene.getBBox();
    canvas.removeAttribute("data-measuring-fit");
    const padding = width < 480 ? 18 : 32;
    const scale = Math.min(1.85, Math.max(1, width - padding) / Math.max(1, bounds.width),
      Math.max(1, height - padding) / Math.max(1, bounds.height));
    minimumScale = Math.min(.06, scale);
    camera = {
      x: (width - bounds.width * scale) / 2 - bounds.x * scale,
      y: (height - bounds.height * scale) / 2 - bounds.y * scale,
      scale,
    };
    paintCamera();
  }

  function pan(dx, dy) {
    if (!camera) return;
    camera.x += dx;
    camera.y += dy;
    paintCamera();
  }

  function zoom(factor) {
    if (!camera) return;
    const { width, height } = canvas.getBoundingClientRect();
    const scale = Math.min(5, Math.max(minimumScale, camera.scale * factor));
    const delta = scale / camera.scale;
    camera.x = width / 2 + (camera.x - width / 2) * delta;
    camera.y = height / 2 + (camera.y - height / 2) * delta;
    camera.scale = scale;
    paintCamera();
  }

  const tools = element("div", { class: "topology-tools" });
  for (const [label, name, action] of [
    ["−", "Zoom out", () => zoom(1 / 1.25)],
    ["+", "Zoom in", () => zoom(1.25)],
    ["Fit", "Fit topology", fit],
  ]) {
    const button = element("button", { class: "action", type: "button", "aria-label": name }, label);
    button.addEventListener("click", action, { signal });
    tools.append(button);
  }
  caption.append(tools);

  canvas.addEventListener("keydown", event => {
    const motions = { ArrowLeft: [28, 0], ArrowRight: [-28, 0], ArrowUp: [0, 28], ArrowDown: [0, -28] };
    if (Object.hasOwn(motions, event.key)) pan(...motions[event.key]);
    else if (event.key === "+" || event.key === "=") zoom(1.25);
    else if (event.key === "-") zoom(1 / 1.25);
    else if (event.key === "0") fit();
    else return;
    event.preventDefault();
  }, { signal });
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
  }, { signal });
  canvas.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    if (!drag.moved) canvas.setPointerCapture(event.pointerId);
    drag = { id: drag.id, x: event.clientX, y: event.clientY, moved: true };
    canvas.classList.add("is-panning");
    pan(dx, dy);
  }, { signal });
  const endDrag = () => canvas.classList.remove("is-panning");
  canvas.addEventListener("pointerup", endDrag, { signal });
  canvas.addEventListener("pointercancel", () => { drag = null; endDrag(); }, { signal });
  canvas.addEventListener("click", event => {
    if (drag?.moved) { drag = null; return; }
    drag = null;
    const id = event.target.closest("[data-object-id]")?.getAttribute("data-object-id");
    if (id !== undefined) onSelect?.(id, canvas);
  }, { signal });

  const resize = new ResizeObserver(fit);
  resize.observe(canvas);
  signal.addEventListener("abort", () => resize.disconnect(), { once: true });

  return {
    render(next, origin = null, { reset = true } = {}) {
      graph = next;
      dense = graph.nodes.length > 32 || graph.edges.length > 80;
      figure.toggleAttribute("data-dense", dense);
      if (reset) {
        placement = null;
        start = origin;
      }
      const { width, height } = canvas.getBoundingClientRect();
      draw(width, height);
      tools.hidden = !objects.size;
      if (reset) fit();
    },
    highlight(current, neighbours = new Set(), demandEnds = new Set()) {
      selected = current;
      related = neighbours;
      endpoints = demandEnds;
      for (const [id, glyph] of objects) mark(id, glyph);
    },
  };
}

export function objectKey(kind, ...parts) {
  return JSON.stringify([kind, ...parts]);
}

export function wireDisplayLabels(wires) {
  const counts = new Map();
  for (const { identity: [address] } of wires) counts.set(address, (counts.get(address) ?? 0) + 1);
  const labels = new Map();
  for (const { identity: [address, a, b] } of wires) {
    if (counts.get(address) > 1) labels.set(objectKey("wire", address, a, b), `${address} · ${a} ↔ ${b}`);
  }
  return labels;
}

export function projectDrawing(view, causes = [], start = null, loads = null,
  wireLabels = wireDisplayLabels(view.wires)) {
  const effects = view.effects;
  const wiresDown = new Set(effects?.down.wires.map(wire => objectKey("wire", ...wire)));
  const nodesDown = new Set(effects?.down.nodes);
  const directionsDown = new Set(effects?.down.directions.map(direction => objectKey("direction", ...direction)));
  const cuts = new Set(causes.filter(cause => cause.effect === "down" && cause.element.kind === "physical")
    .map(cause => cause.element.address));
  const logical = { nodes: [], edges: [] };
  const physical = { nodes: [], edges: [] };
  const wireEnds = new Set(view.wires.flatMap(({ identity }) => identity.slice(1)));
  const siteEnds = new Set(view.physical.flatMap(({ ends }) => ends ?? []));
  const scope = loads?.status === "observed" && loads.value.length === 1 ? loads.value[0] : null;
  const observedTraffic = new Set(scope?.directions
    .filter(({ amount }) => amount.exact !== "0/1").map(({ load_key }) => JSON.stringify(load_key)));
  const loadedCarriers = new Set();

  for (const node of view.nodes) {
    if (!node.is_leaf && !wireEnds.has(node.address)) continue;
    logical.nodes.push({
      id: objectKey("node", node.address),
      label: node.address,
      tone: nodesDown.has(node.address) ? "failed" : null,
    });
  }
  for (const wire of view.wires) {
    const [address, from, to] = wire.identity;
    const id = objectKey("wire", ...wire.identity);
    const forward = directionsDown.has(objectKey("direction", ...wire.directions[0].identity));
    const reverse = wire.directions.slice(1).some(direction =>
      directionsDown.has(objectKey("direction", ...direction.identity)));
    const full = wiresDown.has(id) || forward && reverse;
    const loaded = wire.directions.some(direction => observedTraffic.has(JSON.stringify(direction.load_key)));
    if (loaded && !full && wire.carriers.length === 1) loadedCarriers.add(wire.carriers[0].address);
    logical.edges.push({
      id,
      from: objectKey("node", from),
      to: objectKey("node", to),
      label: wireLabels.get(id) ?? address,
      expanded: wireLabels.has(id),
      cuts: full ? [.5] : forward ? [.63] : reverse ? [.37] : [],
      tone: full ? "failed" : loaded ? "active" : null,
      arrows: full ? [] : [
        ...(forward ? [] : [{ position: .71, reversed: false }]),
        ...(reverse || wire.directions.length < 2 ? [] : [{ position: .29, reversed: true }]),
      ],
    });
  }
  const carrierParts = new Set();
  const physicalById = new Map(view.physical.map(item => [item.address, item]));
  const stack = [...loadedCarriers];
  while (stack.length) {
    const address = stack.pop();
    if (carrierParts.has(address)) continue;
    carrierParts.add(address);
    for (const segment of physicalById.get(address)?.segments ?? []) stack.push(segment);
  }
  for (const item of view.physical) {
    const id = objectKey("physical", item.address);
    const tone = cuts.has(item.address) ? "failed" : null;
    if (item.ends) {
      if (item.segments.length) continue;
      const [from, to] = item.ends;
      physical.edges.push({
        id,
        from: objectKey("physical", from),
        to: objectKey("physical", to),
        label: item.address,
        segment: item.segment_of.length > 0,
        cuts: tone ? [.5] : [],
        tone: tone ?? (carrierParts.has(item.address) ? "active" : item.wires.length ? null : "unused"),
      });
    } else if (item.nodes.length || !item.children.length || siteEnds.has(item.address)) {
      physical.nodes.push({ id, label: item.address, tone });
    }
  }
  return {
    logical, physical, scope: observedTraffic.size ? scope.scope : null,
    logicalStart: start ? objectKey("node", start) : null,
    physicalStart: start ? objectKey("physical", view.nodes.find(node => node.address === start)?.site) : null,
  };
}
