// The answers of a run in names and values. The whole line that NetLab prints for an answer is the tooltip of its values.
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricText } from "../../metrics/text.js";
import { readingText } from "../../metrics/reading.js";
import { exactText, readableReadingFormatter } from "../../quantity.js";
import { text } from "./text.js";

/** The words of a line as NetLab prints them. A name keeps its spelling. */
export function answerLine({ text: said, name, capitalize }) {
  if (name !== null) return `${name}: ${said}`;
  return capitalize && said ? said[0].toUpperCase() + said.slice(1) : said;
}

/** A value, or the part of a whole in the unit of both. */
function amountText({ value, bound, of }) {
  if (Array.isArray(value)) {
    if (of) return text.ofWhole(value.map(end => exactText(end, false)).join(" to "), exactText(of));
    return value.map(end => end.text ?? readingText({ value: end })).join(" to ");
  }
  if (value === null || typeof value !== "object") return String(value ?? "");
  if (value.text) return readingText({ value, bound }, { format: () => [value.text] });
  if (!value.unit) return readingText({ value, bound });
  const format = readableReadingFormatter([value, of]);
  if (!of) return readingText({ value, bound }, { format });
  const [, unit] = /( \S+)$/.exec(format([{ value: of }])[0]);
  return text.ofWhole(readingText({ value, bound }, { format: readings => format(readings).map(one => one.replace(unit, "")) }), format([{ value: of }])[0]);
}

/** The cases or draws behind a value, or only how many there are. */
function countText({ count, total, kind }) {
  const all = total ?? count, one = all === 1 ? kind.replace(/^(\w+)s\b/, "$1") : kind;
  return `${count !== null && total !== null ? text.ofWhole(count.toLocaleString("en-US"), total.toLocaleString("en-US")) : all.toLocaleString("en-US")} ${one}`;
}

function intervalText({ low, high, level }) {
  const range = text.range(readingText({ value: low }), readingText({ value: high }));
  return level ? text.interval(level.text, range) : range;
}

/** The parts of a line. A fact that names a case has the numbers of this case after it. `caseLink` gives the address of a case, or null if nothing opens it. */
function parts(facts, caseLink) {
  const told = new Set();
  return facts.flatMap((fact, i) => {
    // The number of all draws stands once in a line.
    const { share, count, interval, case: place } = fact, counted = count && countText(count), all = count && `${count.total ?? count.count} ${count.kind}`;
    const behind = [share ? readingText({ value: share }) : "", counted && !(count.count === null && told.has(all)) ? counted : "", interval ? intervalText(interval) : ""].filter(Boolean).join(", ");
    if (all) told.add(all);
    // A name that ends in a number stands apart from the value.
    const amount = amountText(fact), name = (fact.metric ? metricText(fact.metric).name : fact.label)?.replace(/ [\d.]+$/, "$&:");
    const said = [name, amount, amount && behind ? `(${behind})` : behind].filter(Boolean).join(" ");
    if (!place) return [`${i ? " · " : ""}${said}`];
    const href = caseLink(place), named = text.caseNumber(place.number);
    return [`${i ? " · " : ""}${said}, `, href ? element("a", { href }, named) : named];
  });
}

/** The values of one line, with their names. */
export const answerFacts = (line, caseLink = () => null) => tip(element("span", {}, line.name === null ? "" : `${line.name}: `, ...parts(line.facts, caseLink)), answerLine(line));
