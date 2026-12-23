import { element, issueDetails, svgElement } from "./dom.js";
import { shortLabel } from "./topology.js";

const margin = 44;
const labelLimit = 26;

// The bottom row holds the sites of a map that have no coordinates.
function spread(count, width) {
  return Array.from({ length: count }, (_, i) => width * (i + 1) / (count + 1));
}

function ring(count, x, y, rx, ry = rx) {
  if (count === 1) return [{ x, y }];
  return Array.from({ length: count }, (_, i) => {
    const angle = 2 * Math.PI * i / count - Math.PI / 2;
    return { x: x + rx * Math.cos(angle), y: y + ry * Math.sin(angle) };
  });
}

// The step between grid lines that gives from four to ten of them.
function gridStep(span) {
  return [1, 2, 5, 10, 15, 30].find(step => span / step <= 10) ?? 45;
}

// Places sites by their coordinates, or around an ellipse when no site has any. Sites at one point stand
// around it and share the name of the place that declares the point.
export function layoutSites({ layout, sites }, width, height) {
  const points = new Array(sites.length);
  const labels = [];
  const grid = [];
  if (layout !== "map") {
    ring(sites.length, width / 2, height / 2, width / 2 - 3 * margin, height / 2 - margin).forEach((point, i) => {
      points[i] = point;
      labels.push({ ...point, name: sites[i].name, sites: [i] });
    });
    return { points, labels, grid };
  }
  const placed = [], loose = [];
  sites.forEach(({ location }, i) => (location ? placed : loose).push(i));
  const raw = placed.map(i => sites[i].location.longitude);
  // A network on both sides of the date line is drawn in one piece.
  const turn = Math.max(...raw) - Math.min(...raw) > 180;
  const longitude = i => {
    const value = sites[i].location.longitude;
    return turn && value < 0 ? value + 360 : value;
  };
  const latitude = i => sites[i].location.latitude;
  const [west, east] = [Math.min, Math.max].map(pick => pick(...placed.map(longitude)));
  const [south, north] = [Math.min, Math.max].map(pick => pick(...placed.map(latitude)));
  const narrow = Math.max(0.1, Math.cos((south + north) / 2 * Math.PI / 180));
  const room = height - (loose.length ? 2 * margin : 0);
  const scale = Math.min((width - 2 * margin) / Math.max((east - west) * narrow, 0.5),
    (room - 2 * margin) / Math.max(north - south, 0.5));
  const x = value => width / 2 + (value - (west + east) / 2) * narrow * scale;
  const y = value => room / 2 - (value - (south + north) / 2) * scale;
  const step = gridStep(Math.max(east - west, north - south));
  for (let value = Math.floor(west / step - 1) * step; value <= east + step; value += step) grid.push({ x: x(value) });
  for (let value = Math.floor(south / step - 1) * step; value <= north + step; value += step) grid.push({ y: y(value) });

  const groups = new Map();
  for (const i of placed) {
    const key = `${latitude(i)} ${longitude(i)}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  for (const members of groups.values()) {
    const [first] = members;
    const center = { x: x(longitude(first)), y: y(latitude(first)) };
    ring(members.length, center.x, center.y, Math.max(15, 4.5 * members.length))
      .forEach((point, k) => { points[members[k]] = point; });
    labels.push({ ...center, name: sites[first].location.inherited_from ?? sites[first].name, sites: members });
  }
  spread(loose.length, width).forEach((at, k) => {
    points[loose[k]] = { x: at, y: height - margin };
    labels.push({ x: at, y: height - margin, name: sites[loose[k]].name, sites: [loose[k]] });
  });
  return { points, labels, grid };
}

export function createSiteMap({ signal, read, onSelect }) {
  const canvas = svgElement("svg", { class: "site-canvas", role: "img", "aria-label": "Network by site" });
  const picker = element("select", { class: "object-picker", "aria-label": "Site or connection" });
  const facts = element("div", { class: "site-facts" });
  const message = element("p", { class: "case-muted", role: "status", hidden: "" });
  const zoom = [["Zoom in", "+", 1.5], ["Zoom out", "−", 1 / 1.5], ["Fit", "Fit", 0]].map(([label, text, factor]) => {
    const control = element("button", { class: "action", type: "button", "aria-label": `${label} the site map` }, text);
    control.addEventListener("click", () => {
      camera = factor ? { ...camera, scale: Math.min(40, Math.max(1, camera.scale * factor)) } : { x: 0, y: 0, scale: 1 };
      draw();
    });
    return control;
  });
  const summary = element("summary", {}, "Network by site");
  const legend = element("p", { class: "case-muted" });
  const root = element("details", { class: "site-map" }, summary, message,
    element("div", { class: "site-tools" }, picker, ...zoom), canvas, legend, facts);
  let view, wanted, loaded, request, selected, touched = false;
  let camera = { x: 0, y: 0, scale: 1 };

  const lineName = line => line.ends.map(i => view.sites[i].name).join(" ↔ ");

  function select(key) {
    selected = key;
    picker.value = key ?? "";
    draw();
    describe();
  }

  function parts() {
    const [kind, index] = selected?.split(":") ?? [];
    return { site: kind === "site" ? view.sites[index] : null, line: kind === "line" ? view.lines[index] : null,
      loss: kind === "loss" ? view.losses.items[index] : null };
  }

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!view || !width) return;
    const { points, labels, grid } = layoutSites(view, width, height);
    const cx = value => (value - width / 2) * camera.scale + width / 2 + camera.x;
    const cy = value => (value - height / 2) * camera.scale + height / 2 + camera.y;
    // Sites around one point keep their distance to it, so only the point moves with the camera.
    const at = new Array(points.length);
    for (const label of labels) {
      for (const i of label.sites) at[i] = { x: cx(label.x) + points[i].x - label.x, y: cy(label.y) + points[i].y - label.y };
    }
    canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
    canvas.replaceChildren(...grid.map(mark => svgElement("line", { class: "site-grid",
      x1: mark.x == null ? 0 : cx(mark.x), x2: mark.x == null ? width : cx(mark.x),
      y1: mark.y == null ? 0 : cy(mark.y), y2: mark.y == null ? height : cy(mark.y) })));

    // Losses lie under the lines, and the lines that the case reached lie on top of the others.
    const worst = Math.max(...view.sites.map(site => site.loses_traffic ? site.delivery.lost.approx : 0));
    view.sites.forEach((site, i) => {
      if (site.loses_traffic) canvas.append(svgElement("circle", { class: "site-lost", cx: at[i].x, cy: at[i].y,
        r: worst ? 7 + 17 * Math.sqrt(site.delivery.lost.approx / worst) : 7 }));
    });
    const depth = { up: 0, reduced: 1, down: 2 };
    const lines = view.lines.map((line, i) => [line, i]).sort(([a], [b]) => depth[a.state] - depth[b.state]);
    for (const [line, i] of lines) {
      const [a, b] = line.ends.map(end => at[end]);
      const ends = { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
      canvas.append(svgElement("g", { class: "site-line", "data-key": `line:${i}`, "data-state": line.state,
        "data-selected": selected === `line:${i}` ? "" : null },
      svgElement("title", {}, [lineName(line), ...line.text].join("\n")),
      svgElement("line", { class: "site-hit", ...ends }), svgElement("line", { class: "site-wire", ...ends })));
    }
    const { loss } = parts();
    if (loss) {
      const place = name => at[view.sites.findIndex(site => site.name === name)];
      for (const a of loss.from.map(place).filter(Boolean)) {
        for (const b of loss.to.map(place).filter(Boolean)) {
          const bend = { x: (a.x + b.x) / 2 - (b.y - a.y) / 5, y: (a.y + b.y) / 2 + (b.x - a.x) / 5 };
          canvas.append(svgElement("path", { class: "site-loss", d: `M${a.x} ${a.y}Q${bend.x} ${bend.y} ${b.x} ${b.y}` }));
        }
      }
    }
    view.sites.forEach((site, i) => {
      const { x, y } = at[i];
      canvas.append(svgElement("g", { class: "site-place", "data-key": `site:${i}`, "data-state": site.state,
        "data-selected": selected === `site:${i}` ? "" : null },
      svgElement("title", {}, [site.name, ...site.text].join("\n")),
      svgElement("circle", { class: "site-dot", cx: x, cy: y, r: 5 })));
    });

    // Names that would cover each other are left to the tooltip; those of sites with a loss come first.
    const boxes = [];
    const weight = label => label.sites.some(i => view.sites[i].loses_traffic || view.sites[i].state !== "up") ? 0 : 1;
    for (const label of [...labels].sort((a, b) => weight(a) - weight(b))) {
      const text = shortLabel(label.name, labelLimit);
      const reach = Math.max(...label.sites.map(i => Math.abs(points[i].y - label.y))) + 16;
      const half = text.length * 3.1;
      const x = Math.min(Math.max(cx(label.x), half + 2), width - half - 2), y = cy(label.y) + reach;
      const box = [x - half, y - 9, x + half, y + 4];
      if (y > height || y < 0 || boxes.some(other => box[0] < other[2] && other[0] < box[2] && box[1] < other[3] && other[1] < box[3])) continue;
      boxes.push(box);
      canvas.append(svgElement("text", { class: "site-label", x, y }, svgElement("title", {}, label.name), text));
    }
  }

  function objectRow({ objects, objects_omitted: omitted }) {
    const rows = objects.map(({ ref, name, state, text }) => {
      const open = element("button", { class: "object-link", type: "button" }, name);
      open.addEventListener("click", () => onSelect(ref, open));
      return element("li", { "data-state": state }, open, text ? element("span", {}, ` · ${text}`) : "");
    });
    if (omitted) rows.push(element("li", { class: "case-muted" }, `${omitted} more`));
    return element("ul", { class: "site-objects" }, ...rows);
  }

  function describe() {
    const { site, line, loss } = parts();
    const lines = text => text.map(part => element("p", { class: "value" }, part));
    if (site) facts.replaceChildren(element("h3", {}, site.name), ...lines(site.text), objectRow(site));
    else if (line) facts.replaceChildren(element("h3", {}, lineName(line)), ...lines(line.text), objectRow(line));
    else facts.replaceChildren(...lines(view.text));
    const { omitted, losses } = view;
    if (omitted.sites || omitted.lines) {
      facts.append(element("p", { class: "case-muted" },
        `Not drawn: ${omitted.sites} sites, ${omitted.lines} connections`));
    }
    if (site || line || !losses) return;
    facts.append(element("h3", {}, losses.text), element("ol", { class: "site-losses", tabindex: losses.items.length ? "0" : null },
      ...losses.items.map((item, i) => {
        const show = element("button", { class: "object-link", type: "button", title: item.demand,
          "aria-pressed": String(item === loss) }, `${item.from.join(", ")} → ${item.to.join(", ")}`);
        show.addEventListener("click", () => {
          select(item === loss ? null : `loss:${i}`);
          facts.querySelectorAll("ol button")[i]?.focus({ preventScroll: true });
        });
        return element("li", {}, show, element("span", { class: "value" }, ` ${item.text}`));
      })));
    if (losses.total > losses.items.length) {
      facts.append(element("p", { class: "case-muted" }, `${losses.total - losses.items.length} more demands not listed`));
    }
  }

  function fill(next) {
    const same = JSON.stringify(view?.sites.map(site => site.name)) === JSON.stringify(next.sites.map(site => site.name));
    view = next;
    if (!same) camera = { x: 0, y: 0, scale: 1 };
    if (!same || selected?.startsWith("loss:")) selected = undefined;
    const reached = item => item.state !== "up" ? ` · ${item.text[0]}` : "";
    picker.replaceChildren(element("option", { value: "" }, "Choose a site or a connection"),
      element("optgroup", { label: "Sites" }, ...view.sites.map((site, i) =>
        element("option", { value: `site:${i}` }, site.name + reached(site)))),
      element("optgroup", { label: "Connections" }, ...view.lines.map((line, i) =>
        element("option", { value: `line:${i}` }, lineName(line) + reached(line)))));
    legend.textContent = "Red line: every link is down. Amber line: some links are down, drained or without circuits. " +
      "Red circle: traffic lost by the demands that end at the site." +
      (view.layout === "map" && view.sites.some(site => !site.location) ? " Sites in the bottom row have no coordinates." : "");
    canvas.setAttribute("aria-label", ["Network by site", ...view.text].join(". "));
    select(selected);
  }

  async function load() {
    const target = wanted, key = JSON.stringify(target);
    if (!root.open || !target || loaded === key) return;
    request?.abort();
    const operation = request = new AbortController();
    message.textContent = "Reading sites…";
    message.hidden = false;
    root.setAttribute("aria-busy", "true");
    try {
      const next = await read(target, operation.signal);
      if (operation.signal.aborted || !next) return;
      loaded = key;
      message.hidden = true;
      fill(next);
    } catch (error) {
      if (operation.signal.aborted) return;
      // The drawing of another case would pass for this one.
      view = loaded = undefined;
      for (const part of [canvas, picker, facts, legend]) part.replaceChildren();
      message.replaceChildren(error.message, issueDetails(error.issues));
    } finally {
      if (request === operation) root.removeAttribute("aria-busy");
    }
  }

  summary.addEventListener("click", () => { touched = true; });
  root.addEventListener("toggle", load);
  picker.addEventListener("change", () => select(picker.value || undefined));
  canvas.addEventListener("click", event => {
    if (dragged) return;
    select(event.target.closest("[data-key]")?.dataset.key);
  });
  let grip, dragged = false;
  canvas.addEventListener("pointerdown", event => {
    dragged = false;
    if (event.button === 0) grip = { x: event.clientX - camera.x, y: event.clientY - camera.y, id: event.pointerId };
  });
  canvas.addEventListener("pointermove", event => {
    if (grip?.id !== event.pointerId) return;
    const x = event.clientX - grip.x, y = event.clientY - grip.y;
    if (!dragged && Math.hypot(x - camera.x, y - camera.y) < 4) return;
    if (!dragged) canvas.setPointerCapture(event.pointerId);
    dragged = true;
    camera = { ...camera, x, y };
    draw();
  });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => { grip = undefined; });
  const size = new ResizeObserver(draw);
  size.observe(canvas);
  signal.addEventListener("abort", () => { size.disconnect(); request?.abort(); }, { once: true });

  return {
    root,
    // Shows a case. The section opens by itself when asked, until the person opens or closes it.
    show(target, open) {
      wanted = target;
      if (!touched) root.open = open;
      load();
    },
    clear() {
      request?.abort();
      root.removeAttribute("aria-busy");
      wanted = undefined;
    },
  };
}
