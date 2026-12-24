// What the extra capacity of one variant over another buys: the scales and boundaries before and after, the added
// cost, both gains and their prices. The answer writes every word that stands in place of a number.
import { scalePlaces, scaleText } from "./bottleneck.js";
import { dataTable } from "./data-table.js";
import { chooser, element } from "./dom.js";
import { nameText, quantityText, unitText } from "./quantity.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

function scales({ rows }, labels, places) {
  const columns = [{ key: "shared", label: "Largest scale with no failure", kind: "dimension" },
    ...labels.map((label, index) => ({ key: index ? "after" : "before", label, kind: "dimension" }))];
  return dataTable({ label: "Scales before and after", columns, className: "capacity-scales",
    rows: rows.map(({ coordinates, ...sides }, id) => ({ id, shared: nameText(coordinates) || "Scale", sides })),
    cell({ sides }, { key }) {
      const side = sides[key];
      if (!side) return {};
      return { text: side.scale ? scaleText(side.scale, places) : "–", note: side.held ?? side.reason };
    } });
}

// The planned load that a mean delivery and its price are for. The pairs of several seeds can differ in it.
function plannedText([least, most]) {
  if (!least) return "at the planned demand";
  const ends = [...new Set([least, most].map(load => quantityText(load)))];
  return `at the planned ${ends.join(" to ")} ${unitText(least.unit)}`;
}

export function capacityBlock(study, { onChoose }) {
  const { extra_capacity: answer, variants } = study;
  if (!answer) return "";
  const { label, before, after, fields } = answer;
  const labelOf = key => variants.find(item => same(item.key, key))?.label ?? nameText(key);
  const options = variants.map((item, index) => [index, item.label]);
  const pick = (title, side, chosen, other) => chooser(title, `capacity:${side}`, options, variants.findIndex(item => same(item.key, chosen)), index => {
    const key = variants[index].key;
    // One variant cannot stand on both sides, so choosing the other one swaps them.
    onChoose({ before, after, ...same(key, other) ? { before: after, after: before } : { [side]: key } });
  });
  const columns = [{ key: "label", label: "Change", kind: "dimension" }, { key: "value", label: labelOf(after), kind: "metric" }];
  return element("section", { class: "capacity", "aria-label": label }, element("h2", {}, label),
    element("div", { class: "screen-controls" }, pick("From", "before", before, after), pick("To", "after", after, before)),
    fields.length ? element("div", { class: "bottleneck-pair" },
      dataTable({ label, columns, className: "capacity-fields", rows: fields,
        cell: ({ text, notes, planned, value }, { key }) => key === "label" ? { note: [...planned ? [plannedText(planned)] : [], ...notes].join(" · ") || undefined }
          : { text: text ?? undefined, note: text === null && value?.unit ? value.unit : undefined } }),
      scales(answer, [labelOf(before), labelOf(after)], scalePlaces(study)))
      : element("p", { class: "screen-note" }, "No pair of rows is ready yet"));
}
