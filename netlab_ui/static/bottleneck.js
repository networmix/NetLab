// What holds the healthy network at its greatest scale: the places on one side, and the corridors that leave
// or enter them. The answer decides whether a boundary is established and writes the sentences about it.
import { dataTable } from "./data-table.js";
import { element } from "./dom.js";
import { absent, nameText, quantityText, unitText } from "./quantity.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const total = (count, one, many) => `${count} ${count === 1 ? one : many}`;

// A scale as the command line writes it, with the sign that a multiple has on the screens. In a column all have as many
// decimals as the longest.
const plain = ({ approx }) => String(Number(approx.toPrecision(8)));
const decimals = scale => plain(scale).split(".")[1]?.length ?? 0;
export const scaleText = (scale, places = 0) => `${decimals(scale) < places ? scale.approx.toFixed(places) : plain(scale)}×`;

// Two amounts that differ never read alike: the fraction that tells them apart stays.
function amounts(...values) {
  const texts = values.map(value => quantityText(value));
  const alike = values.some((value, i) => values.some((other, k) => value.exact !== other.exact && texts[i] === texts[k]));
  return alike ? values.map(({ approx }) => String(Number(approx.toPrecision(12)))) : texts;
}

// What the boundary carries and what needs it, in the numbers of the answer.
export function boundaryLines(name, { status, scale, next_scale: next, boundary }, places) {
  const { capacity, needed, needed_next: following, load, limit } = boundary;
  const unit = unitText(capacity.unit);
  if (status === "established") {
    const [there, asked] = amounts(capacity, following);
    return [`${there} ${unit} of capacity, ${asked} needed at ${scaleText(next, places)}`];
  }
  const [must, crossing] = needed ? amounts(needed, ...load ? [load] : []) : [];
  return [`${name}: ${quantityText(capacity)} ${unit} of capacity allow ${scaleText(limit, places)}`,
    ...must ? [`At ${scaleText(scale, places)}: ${must} must cross${crossing ? `, ${crossing} cross` : ""}`] : []];
}

// The corridors in the direction of the boundary: from its places to the others, or the reverse. Their use is that of
// the scale the network reaches, not of the next one.
export function corridorTable({ direction, corridors, corridor_count: count, capacity, load }, scale, places) {
  const known = !absent(load);
  const columns = [{ key: "corridor", label: "Corridor", kind: "dimension" },
    { key: "capacity", label: "Capacity", note: unitText(capacity.unit), kind: "metric" },
    ...known ? [{ key: "load", label: scale ? `In use at ${scaleText(scale, places)}` : "In use", note: unitText(load.unit), kind: "metric" }] : []];
  const rows = corridors.map(({ ends: [inside, outside], ...item }, id) => ({ id, ...item,
    corridor: (direction === "in" ? [outside, inside] : [inside, outside]).join(" → ") }));
  const all = corridors.length < count ? `All ${count}, the first ${corridors.length} listed` : "All";
  return dataTable({ label: "Corridors", columns, rows, className: "bottleneck-corridors",
    footer: count > 1 ? { corridor: all, capacity, load } : undefined,
    cell: (row, column) => column.key === "load" && row.capacity.approx ? { bar: Math.min(1, row.load.approx / row.capacity.approx) } : {} });
}

// The name of a boundary gives one or two places in full.
function placesOf({ places, place_count: count }) {
  if (count < 3) return "";
  const rest = count - places.length;
  return element("details", {}, element("summary", { "data-focus": "bottleneck:places" }, total(count, "place", "places")),
    element("p", {}, `${places.join(", ")}${rest ? ` and ${rest} more` : ""}`));
}

// One row at its scale, below words that say whether it is established. The closest boundary of an answer that is not
// is no cause, so it stays folded.
export function boundaryDetails(name, row, places) {
  const { status, boundary, scale } = row;
  if (!boundary) return [];
  const parts = [...boundaryLines(name, row, places).map(line => element("p", {}, line)), corridorTable(boundary, scale, places), placesOf(boundary)];
  return status === "established" ? parts
    : [element("details", {}, element("summary", { "data-focus": "bottleneck:nearest" }, "The nearest boundary found"), ...parts)];
}

// The rows that one boundary holds, then those without an established one. Every row keeps the name of its boundary.
export function heldGroups({ boundaries, unnamed }) {
  const names = new Map(boundaries.flatMap(item => item.rows.map(row => [row, item.name])));
  const of = (rows, status) => rows.filter(row => (row.status === "established") === status);
  const several = new Set([...boundaries.flatMap(item => item.rows), ...unnamed].map(row => row.question)).size > 1;
  const titled = (question, title) => several ? `${question}: ${title}` : title;
  const groups = boundaries.map(item => ({ title: titled(item.question, item.name), rows: of(item.rows, true) }));
  const open = new Map();
  for (const row of [...boundaries.flatMap(item => of(item.rows, false)), ...unnamed]) {
    open.set(row.question, [...open.get(row.question) ?? [], row]);
  }
  return [...groups.filter(item => item.rows.length), ...[...open].map(([question, rows]) => ({ title: titled(question, "Not established"), rows }))]
    .map(item => ({ ...item, rows: item.rows.map(row => ({ ...row, name: names.get(row) })) }));
}

// The decimals of the scales on the study screen, so that one scale reads alike in each of its tables.
export function scalePlaces({ bottleneck, extra_capacity: extra }) {
  const held = bottleneck ? [...bottleneck.boundaries.flatMap(item => item.rows), ...bottleneck.unnamed] : [];
  const compared = extra ? extra.rows.flatMap(({ before, after }) => [before, after]) : [];
  return Math.max(0, ...[...held, ...compared].map(({ scale }) => scale ? decimals(scale) : 0));
}

const reached = ({ scale }, places) => scale ? scaleText(scale, places) : "–";
const refOf = ({ question, row }) => ({ question, row });

// The block of the study screen: a line per seed under what holds it and a column per variant, then the corridors of
// the chosen scale. A scale is chosen by its question and row.
export function bottleneckBlock(study, chosen, { onChoose, caseOf }) {
  const { bottleneck: answer, variants, axes, axis_label: axisLabel } = study;
  if (!answer) return "";
  const places = scalePlaces(study);
  const axis = axes.find(item => item.label === axisLabel)?.key;
  // The coordinates that a row shares with those of other variants.
  const sharedText = ({ coordinates, variant }) => nameText(Object.fromEntries(Object.entries(coordinates).filter(([key]) =>
    typeof variant === "object" && variant !== null ? !Object.hasOwn(variant, key) : key !== axis)));
  const groups = heldGroups(answer);
  const entries = groups.flatMap(({ rows }) => rows);
  const shown = entries.find(row => same(refOf(row), chosen)) ?? entries[0];
  const columnOf = row => variants.findIndex(item => same(item.key, row.variant));
  const lines = groups.flatMap(({ title, rows }, group) => {
    const found = new Map();
    for (const row of rows) {
      const at = sharedText(row);
      if (!found.has(at)) found.set(at, { id: `${group}:${at}`, shared: at || "Scale", cells: [] });
      const line = found.get(at), column = columnOf(row);
      line.cells[column] = row;
      line[`v${column}`] = row.scale ?? undefined;
    }
    return [{ inside: [element("strong", {}, title)] }, ...found.values()];
  });
  const columns = [{ key: "shared", label: "Held by", kind: "dimension" },
    ...variants.map((item, index) => ({ key: `v${index}`, label: item.label, kind: "metric", display: "ratio" }))];
  const table = dataTable({ label: "Bottleneck by variant", columns, rows: lines, className: "bottleneck-rows", cell(line, column, index) {
    const row = index && line.cells[index - 1];
    if (!row) return {};
    const current = row === shown, text = reached(row, places);
    const control = element("button", { type: "button", class: "study-cell", "aria-pressed": String(current), "data-focus": `bottleneck:${JSON.stringify(refOf(row))}`,
      "aria-label": `${column.label}, ${line.shared}: ${text}` }, text);
    control.addEventListener("click", () => onChoose(refOf(row)));
    return { control, current };
  } });
  const { status, text: [first] } = shown;
  return element("section", { class: "bottleneck", "aria-label": "Bottleneck" }, element("h2", {}, "Bottleneck"),
    element("p", { class: "screen-note" }, `The largest scale with no failure${entries.length > 1 ? ". Choose a number to see its corridors." : ""}`),
    element("div", { class: "bottleneck-pair" }, ...entries.length > 1 ? [table] : [],
      element("div", { class: "bottleneck-shown" },
        element("p", { class: "screen-note" }, [variants[columnOf(shown)]?.label, sharedText(shown), `scale ${reached(shown, places)}`].filter(Boolean).join(" · ")),
        element("h3", {}, status === "established" ? shown.name : "Not established"),
        shown.boundary ? "" : element("p", {}, first), ...boundaryDetails(shown.name, shown, places),
        element("p", {}, element("a", { href: caseOf(shown.ref) }, "Case with no failure")))));
}
