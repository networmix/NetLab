import { element, issueDetails, svgElement } from "./dom.js";
import { shortLabel } from "./topology.js";

const margin = 44;
const labelLimit = 26;
const letter = 6.2;
// A window narrower than this many km shows no outline: its detail is some kilometers.
const outlineKm = 150;

function ring(count, x, y, rx, ry = rx) {
  if (count === 1) return [{ x, y }];
  return Array.from({ length: count }, (_, i) => {
    const angle = 2 * Math.PI * i / count - Math.PI / 2;
    return { x: x + rx * Math.cos(angle), y: y + ry * Math.sin(angle) };
  });
}

// The largest round distance that a scale bar of at most the given width can show.
export function scaleBar(perKm, width) {
  const most = width / perKm;
  const power = 10 ** Math.floor(Math.log10(most));
  const km = [5, 2, 1].find(step => step * power <= most) * power;
  return { km, width: km * perKm, text: km < 1 ? `${Math.round(km * 1000)} m` : `${km.toLocaleString("en-US")} km` };
}

// Puts sites in a window of the given size. A city is one mark until its sites fit around it.
// Without a map all sites stand around an ellipse. A row below a map holds the sites that it has no place for.
export function layoutSites({ map, cities, sites }, width, height, camera = { x: 0, y: 0, scale: 1 }) {
  const cx = value => (value - width / 2) * camera.scale + width / 2 + camera.x;
  const cy = value => (value - height / 2) * camera.scale + height / 2 + camera.y;
  const points = new Array(sites.length);
  if (map?.layout !== "map") {
    const marks = ring(sites.length, width / 2, height / 2, width / 2 - 3 * margin, height / 2 - margin)
      .map(({ x, y }, i) => ({ x: cx(x), y: cy(y), name: sites[i].name, label: shortLabel(sites[i].name, labelLimit),
        sites: [i], reach: 0, open: true }));
    marks.forEach((mark, i) => { points[i] = mark; });
    return { points, marks, place: null };
  }
  const [west, north, east, south] = map.extent;
  const loose = sites.flatMap(({ city }, i) => city == null ? [i] : []);
  const room = height - (loose.length ? margin : 0);
  const fit = Math.min(width / (east - west), room / (south - north));
  const perKm = fit * camera.scale;
  const place = { x: cx(width / 2) - (west + east) / 2 * perKm, y: cy(room / 2) - (north + south) / 2 * perKm, perKm, room };
  const members = cities.map(() => []);
  sites.forEach(({ city }, i) => { if (city != null) members[city].push(i); });
  const at = cities.map(({ x, y }) => ({ x: place.x + x * perKm, y: place.y + y * perKm }));
  const marks = cities.flatMap(({ name, label }, k) => {
    const around = members[k];
    if (!around.length) return [];
    const { x, y } = at[k];
    const radius = around.length > 1 ? Math.max(15, 4.5 * around.length) : 0;
    const nearest = Math.min(...at.map((other, i) => i === k ? Infinity : Math.hypot(other.x - x, other.y - y)));
    const open = around.length === 1 || nearest > 2 * radius + 90;
    ring(around.length, x, y, open ? radius : 0).forEach((point, i) => { points[around[i]] = point; });
    return [{ x, y, name, label, city: k, sites: around, reach: open ? radius : 4, open }];
  });
  loose.forEach((i, k) => {
    const mark = { x: width * (k + 1) / (loose.length + 1), y: height - margin / 2 - 8, name: sites[i].name,
      label: shortLabel(sites[i].name, labelLimit), sites: [i], reach: 0, open: true };
    points[i] = mark;
    marks.push(mark);
  });
  return { points, marks, place };
}

// Chooses which names fit: the first ones win, and each takes the first side of its mark that is free.
export function placeLabels(labels, width, height) {
  const boxes = labels.map(({ x, y, reach }) => [x - reach - 5, y - reach - 5, x + reach + 5, y + reach + 5]);
  const free = (box, own) => box[0] >= 0 && box[1] >= 0 && box[2] <= width && box[3] <= height &&
    !boxes.some((other, i) => i !== own && box[0] < other[2] && other[0] < box[2] && box[1] < other[3] && other[1] < box[3]);
  return labels.flatMap((label, own) => {
    const { x, y, reach, label: text } = label;
    const size = text.length * letter;
    const away = reach + 8;
    for (const [left, base] of [[x - size / 2, y + away + 9], [x - size / 2, y - away], [x + away, y + 4], [x - away - size, y + 4]]) {
      const box = [left, base - 10, left + size, base + 3];
      if (!free(box, own)) continue;
      boxes.push(box);
      return [{ ...label, left, base }];
    }
    return [];
  });
}

const path = ({ paths }) => paths.map(line => `M${line.join(" ")}`).join("");
const closed = lines => lines.map(line => `M${line.join(" ")}Z`).join("");
const worse = { up: 0, reduced: 1, down: 2 };

// The section leads, open and above the drawing, when the drawing cannot show the whole network.
// Otherwise it is closed below, so that the drawing keeps its place on a small screen. stand(leads) puts it there.
export function createSiteMap({ signal, read, onSelect, stand }) {
  const canvas = svgElement("svg", { class: "site-canvas", role: "img", "aria-label": "Network by site" });
  const picker = element("select", { class: "object-picker", "aria-label": "Site or connection" });
  const facts = element("div", { class: "site-facts" });
  const message = element("p", { class: "case-muted", role: "status", hidden: "" });
  const zoom = [["Zoom in", "+", 1.5], ["Zoom out", "−", 1 / 1.5], ["Fit", "Fit", 0]].map(([label, text, factor]) => {
    const control = element("button", { class: "action", type: "button", "aria-label": `${label} the site map` }, text);
    control.addEventListener("click", () => {
      if (factor) {
        const scale = Math.min(40, Math.max(1, camera.scale * factor)), by = scale / camera.scale;
        camera = { x: camera.x * by, y: camera.y * by, scale };
      } else {
        camera = { x: 0, y: 0, scale: 1 };
      }
      draw();
    });
    return control;
  });
  const summary = element("summary", {}, "Network by site");
  const legend = element("div", { class: "case-muted" });
  const root = element("details", { class: "site-map" }, summary, message,
    element("div", { class: "site-tools" }, picker, ...zoom), canvas, legend, facts);
  // The case that a person asked for, and the one that the section shows; while they differ, it shows nothing.
  let view, wanted, loaded, request, selected, touched = false;
  // What stays from case to case of one opened record: its map, the camera and the selection.
  let known, drawn, numbered;
  let camera = { x: 0, y: 0, scale: 1 };
  // The part of the drawing that only moves with the camera, and what it was drawn for.
  let ground;

  // A selected part is named by what it is. Cities and routes have only their number on one map.
  const siteKey = site => `site:${JSON.stringify(site.ref)}`;
  const lineKey = line => `line:${JSON.stringify(line.ends.map(i => view.sites[i].ref))}`;
  const lossKey = item => `loss:${item.demand}`;
  const names = ends => ends.map(end => end.name).join(", ");
  const lineName = line => line.ends.map(i => view.sites[i].name).join(" ↔ ");
  const mapped = () => view.map.layout === "map";

  function select(key) {
    selected = key;
    picker.value = key ?? "";
    if (!view) return;
    if (picker.selectedIndex < 0) picker.value = "";
    ground = undefined;
    draw();
    describe();
  }

  function parts() {
    const kind = selected?.slice(0, selected.indexOf(":")), index = Number(selected?.slice(kind.length + 1));
    const named = (of, items, key) => kind === of ? items?.find(item => key(item) === selected) : undefined;
    return { site: named("site", view.sites, siteKey), line: named("line", view.lines, lineKey),
      loss: named("loss", view.losses?.items, lossKey), city: kind === "city" ? index : null,
      route: kind === "route" ? index : null };
  }

  function drawGround() {
    const { outline, routes } = view.map;
    const lost = new Map(view.routes.map(item => [item.route, item]));
    const { line, route: chosen } = parts();
    const picked = new Set(line ? line.routes : chosen == null ? [] : [chosen]);
    const most = Math.max(...routes.map(route => route.capacity));
    const land = svgElement("g", { class: "site-outline" }, ...(outline ? [
      svgElement("path", { class: "site-land", d: closed(outline.land) }),
      svgElement("path", { class: "site-state", d: outline.states.map(arc => `M${arc.join(" ")}`).join("") })] : []));
    const order = routes.map((_, i) => i).sort((a, b) => lost.has(a) - lost.has(b) || picked.has(a) - picked.has(b));
    ground = svgElement("g", { class: "site-ground" }, land, ...order.map(i => {
      const route = routes[i], d = path(route);
      const size = 1 + (most ? 4 * Math.sqrt(route.capacity / most) : 0);
      return svgElement("g", { class: "site-route", "data-key": `route:${i}`, "data-state": lost.has(i) ? "reduced" : "up",
        "data-selected": picked.has(i) ? "" : null },
      svgElement("title", {}, routeText(i).join("\n")),
      svgElement("path", { class: "site-hit", d }),
      svgElement("path", { class: "site-course", d, "stroke-width": size.toFixed(2) }));
    }), ...view.breaks.map(item => svgElement("path", { class: "site-break", d: path(item) })));
  }

  function routeText(index) {
    const { links, capacity } = view.map.routes[index];
    const lost = view.routes.find(item => item.route === index);
    const rate = capacity.toLocaleString("en-US");
    return [...(lost ? lost.text : [`${links} ${links === 1 ? "link" : "links"}`]),
      lost?.down ? `capacity ${rate}, ${lost.down.toLocaleString("en-US")} of it down` : `capacity ${rate}`];
  }

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!view || !width) return;
    const { points: at, marks, place } = layoutSites(view, width, height, camera);
    canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
    if (place) {
      if (!ground) drawGround();
      ground.setAttribute("transform", `translate(${place.x} ${place.y}) scale(${place.perKm})`);
      ground.toggleAttribute("data-close", width / place.perKm < outlineKm);
      canvas.replaceChildren(ground);
    } else {
      canvas.replaceChildren();
    }

    if (place && place.room < height) {
      canvas.append(svgElement("rect", { class: "site-strip", x: 0, y: place.room, width, height: height - place.room }));
    }

    // Losses lie under the lines, each where its demands go. One scale serves all cases of a run.
    // What goes to several sites of an open city at once stays at the middle of the city.
    const receivers = marks.flatMap(mark => mark.open
      ? [...mark.sites.map(i => [at[i], view.sites[i].delivery]), [mark, view.cities[mark.city]?.several, mark.city]]
      : [[mark, view.cities[mark.city].delivery]]);
    for (const [{ x, y }, delivery, city] of receivers) {
      const lost = delivery?.lost.approx;
      if (!lost) continue;
      const r = Math.max(3, 24 * Math.sqrt(lost / view.losses.scale.approx));
      const own = city == null ? null : view.cities[city];
      canvas.append(svgElement("circle", { class: "site-lost", cx: x, cy: y, r: r.toFixed(1), "data-key": own && `city:${city}` },
        ...(own ? [svgElement("title", {}, [own.name, ...own.text].join("\n"))] : [])));
    }

    const { site: chosen, line: picked, loss } = parts();
    for (const line of [...view.lines].sort((a, b) => worse[a.state] - worse[b.state])) {
      const [a, b] = line.ends.map(end => at[end]);
      // The map draws a connection between cities along its routes.
      if (line.routes.length || a.x === b.x && a.y === b.y) continue;
      const ends = { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
      canvas.append(svgElement("g", { class: "site-line", "data-key": lineKey(line), "data-state": line.state,
        "data-selected": line === picked ? "" : null },
      svgElement("title", {}, [lineName(line), ...line.text].join("\n")),
      svgElement("line", { class: "site-hit", ...ends }), svgElement("line", { class: "site-wire", ...ends })));
    }
    if (loss) {
      const spot = end => at[view.sites.findIndex(site => siteKey(site) === siteKey(end))];
      for (const a of loss.from.map(spot).filter(Boolean)) {
        for (const b of loss.to.map(spot).filter(Boolean)) {
          const bend = { x: (a.x + b.x) / 2 - (b.y - a.y) / 5, y: (a.y + b.y) / 2 + (b.x - a.x) / 5 };
          canvas.append(svgElement("path", { class: "site-loss", d: `M${a.x} ${a.y}Q${bend.x} ${bend.y} ${b.x} ${b.y}` }));
        }
      }
    }
    for (const mark of marks) drawMark(mark, at, chosen);
    // A break can be shorter than a pixel, so its middle has a mark of a fixed size.
    if (place) {
      for (const { name, paths, city } of view.breaks) {
        const mark = marks.find(item => city != null && item.city === city);
        // An open city shows the state of its own sites and links.
        if (mark?.open) continue;
        const line = paths[Math.floor(paths.length / 2)];
        const middle = 2 * Math.floor((line?.length ?? 0) / 4);
        const [x, y] = mark ? [mark.x + 11, mark.y - 9]
          : [place.x + line[middle] * place.perKm, place.y + line[middle + 1] * place.perKm];
        canvas.append(svgElement("path", { class: "site-cross", d: `M${x - 5} ${y - 5}l10 10m0 -10l-10 10` },
          svgElement("title", {}, `${name}: down`)));
      }
    }

    // Names that would cover each other are left to the tooltip; those of sites with a loss come first.
    const weight = mark => mark.sites.some(i => view.sites[i].loses_traffic || view.sites[i].state !== "up") ? 0 : 1;
    const named = [...marks].sort((a, b) => weight(a) - weight(b) || b.sites.length - a.sites.length);
    for (const { left, base, label, name } of placeLabels(named, width, height)) {
      canvas.append(svgElement("text", { class: "site-label", x: left, y: base }, svgElement("title", {}, name), label));
    }
    if (place) {
      const bar = scaleBar(place.perKm, 110), y = place.room - 10;
      canvas.append(svgElement("path", { class: "site-scale", d: `M10 ${y - 5}v5h${bar.width}v-5` }),
        svgElement("text", { class: "site-label", x: 14 + bar.width, y }, bar.text));
    }
  }

  function drawMark(mark, at, chosen) {
    if (mark.open) {
      for (const i of mark.sites) {
        const site = view.sites[i], { x, y } = at[i];
        canvas.append(svgElement("g", { class: "site-place", "data-key": siteKey(site), "data-state": site.state,
          "data-source": site.source, "data-selected": site === chosen ? "" : null },
        svgElement("title", {}, [site.name, ...site.text].join("\n")),
        svgElement("circle", { class: "site-dot", cx: x, cy: y, r: 5 })));
      }
      return;
    }
    const sites = mark.sites.map(i => view.sites[i]);
    const down = sites.every(site => site.state === "down");
    const state = down ? "down" : sites.some(site => site.state !== "up") ? "reduced" : "up";
    canvas.append(svgElement("g", { class: "site-place", "data-key": `city:${mark.city}`, "data-state": state,
      "data-source": sites[0].source, "data-selected": selected === `city:${mark.city}` ? "" : null },
    svgElement("title", {}, [mark.name, `${sites.length} sites`].join("\n")),
    svgElement("circle", { class: "site-dot", cx: mark.x, cy: mark.y, r: 8 }),
    svgElement("text", { class: "site-count", x: mark.x, y: mark.y + 3.5 }, String(sites.length))));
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

  // Buttons that select other parts of the map.
  function choices(rows) {
    return element("ul", { class: "site-objects" }, ...rows.map(({ key, name, state, text }) => {
      const choose = element("button", { class: "object-link", type: "button" }, name);
      choose.addEventListener("click", () => select(key));
      return element("li", { "data-state": state }, choose, element("span", {}, ` · ${text[0]}`));
    }));
  }

  function describe() {
    const { site, line, loss, city, route } = parts();
    const lines = text => text.map(part => element("p", { class: "value" }, part));
    if (site) facts.replaceChildren(element("h3", {}, site.name), ...lines(site.text), objectRow(site));
    else if (line) facts.replaceChildren(element("h3", {}, lineName(line)), ...lines(line.text), objectRow(line));
    else if (city != null) {
      const inside = view.sites.filter(item => item.city === city).map(item => ({ ...item, key: siteKey(item) }));
      facts.replaceChildren(element("h3", {}, view.cities[city].name), ...lines(view.cities[city].text), choices(inside));
    } else if (route != null) {
      const over = view.lines.filter(item => item.routes.includes(route))
        .map(item => ({ ...item, key: lineKey(item), name: lineName(item) }));
      facts.replaceChildren(element("h3", {}, "Shared route"), ...lines(routeText(route)), choices(over));
    } else facts.replaceChildren(...lines(view.text));
    const { omitted, losses } = view;
    if (omitted.sites || omitted.lines) {
      facts.append(element("p", { class: "case-muted" },
        `Not drawn: ${omitted.sites} sites, ${omitted.lines} connections`));
    }
    if (site || line || city != null || route != null) return;
    if (view.breaks.length || view.breaks_omitted) {
      facts.append(element("h3", {}, "Down by itself"), element("ul", { class: "site-objects" },
        ...view.breaks.map(({ ref, name }) => {
          const open = element("button", { class: "object-link", type: "button" }, name);
          open.addEventListener("click", () => onSelect(ref, open));
          return element("li", { "data-state": "down" }, open);
        }), ...(view.breaks_omitted ? [element("li", { class: "case-muted" }, `${view.breaks_omitted} more not on the map`)] : [])));
    }
    if (!losses) return;
    facts.append(element("h3", {}, losses.text), element("ol", { class: "site-losses", tabindex: losses.items.length ? "0" : null },
      ...losses.items.map((item, i) => {
        const show = element("button", { class: "object-link", type: "button", title: item.demand,
          "aria-pressed": String(item === loss) }, `${names(item.from)} → ${names(item.to)}`);
        show.addEventListener("click", () => {
          select(item === loss ? null : lossKey(item));
          facts.querySelector(".site-losses")?.querySelectorAll("button")[i]?.focus({ preventScroll: true });
        });
        return element("li", {}, show, element("span", { class: "value" },
          [` ${item.text}`, ...(item.cause ? [item.cause] : [])].join(" · ")));
      })));
    if (losses.total > losses.items.length) {
      facts.append(element("p", { class: "case-muted" }, `${losses.total - losses.items.length} more demands not listed`));
    }
  }

  function explain() {
    const text = [];
    const has = source => view.sites.some(site => site.source === source);
    if (view.ref) {
      text.push(mapped()
        ? "Red line or cross: what failed. Amber line: links that lost capacity. Red circle: traffic lost on the way to the place."
        : "Red line: every link is down. Amber line: some links are down, drained or without circuits. " +
          "Red circle: traffic lost on the way to the site.");
    }
    if (mapped()) {
      const { outline, text: counts, conflicts } = view.map;
      text.push("Line width: capacity of the links that share the route.");
      if (has("estimated")) text.push("Dashed mark: place estimated from lengths.");
      if (has("unplaced")) text.push("Dotted mark: direction unknown, drawn at the known point that leads to it.");
      if (view.sites.some(site => site.city == null)) text.push("Sites in the row below the map have no place.");
      if (outline) text.push("Outline: Natural Earth.");
      legend.replaceChildren(element("p", {}, text.join(" ")), ...counts.map(line => element("p", {}, line)),
        ...(conflicts.total ? [element("ul", {}, ...conflicts.items.slice(0, 3).map(item => element("li", {}, item.text)))] : []));
      return;
    }
    legend.replaceChildren(element("p", {}, text.join(" ")));
  }

  // Facts, buttons and drawing of one case would pass for those of the next.
  function empty() {
    view = loaded = ground = undefined;
    for (const part of [canvas, picker, facts, legend]) part.replaceChildren();
    canvas.setAttribute("aria-label", "Network by site");
  }

  // Another network starts afresh. In the same one, a part stays selected if the next view still has it.
  // A demand stays selected in any case, and shows again in the next one where it loses traffic.
  function fill(next, network) {
    if (network !== drawn) {
      camera = { x: 0, y: 0, scale: 1 };
      selected = undefined;
    } else if (next.map !== numbered && /^(city|route):/.test(selected)) {
      selected = undefined;
    }
    drawn = network;
    numbered = next.map;
    view = next;
    const { site, line, city, route } = parts();
    if (!site && !line && city == null && route == null && !selected?.startsWith("loss:")) selected = undefined;
    const reached = item => item.state !== "up" ? ` · ${item.text[0]}` : "";
    picker.replaceChildren(element("option", { value: "" }, "Choose a site or a connection"),
      element("optgroup", { label: "Sites" }, ...view.sites.map(site =>
        element("option", { value: siteKey(site) }, site.name + reached(site)))),
      element("optgroup", { label: "Connections" }, ...view.lines.map(line =>
        element("option", { value: lineKey(line) }, lineName(line) + reached(line)))));
    explain();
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
      // The map under the network is the same for every case of a run.
      const map = known?.row === target.row ? known.map : undefined;
      const next = await read(target, !map, operation.signal);
      if (operation.signal.aborted || !next) return;
      loaded = key;
      known = { row: target.row, map: map ?? next.map };
      message.hidden = true;
      fill({ ...next, map: known.map }, target.row);
    } catch (error) {
      if (operation.signal.aborted) return;
      message.replaceChildren(error.message, issueDetails(error.issues));
    } finally {
      if (request === operation) root.removeAttribute("aria-busy");
    }
  }

  let leading;
  function lead(leads) {
    if (!touched) root.open = leads;
    // Moving the section takes the focus from what is inside, so it moves only when it has to.
    if (leading !== leads) stand(leading = leads);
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
    // Shows a case. A leading section opens by itself, until the person opens or closes it.
    show(target, leads) {
      wanted = target;
      if (loaded !== JSON.stringify(target)) empty();
      lead(leads);
      load();
    },
    // Shows a network that is already read, before any case.
    present(next, leads) {
      lead(leads);
      fill(next, JSON.stringify(next.sites.map(site => site.ref)));
    },
    clear() {
      request?.abort();
      root.removeAttribute("aria-busy");
      message.hidden = true;
      wanted = undefined;
      empty();
    },
  };
}
