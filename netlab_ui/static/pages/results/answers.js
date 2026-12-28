// The answers of a run in names and values. The whole line that NetLab prints for an answer is the tooltip of its values.
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricText } from "../../metrics/text.js";
import { readingText } from "../../metrics/reading.js";
import { readableReadingFormatter } from "../../quantity.js";

/** The words of a line as NetLab prints them. A name keeps its spelling. */
export function answerLine({ text, name, capitalize }) {
  if (name !== null) return `${name}: ${text}`;
  return capitalize && text ? text[0].toUpperCase() + text.slice(1) : text;
}

function factText({ label, metric, value, bound }) {
  const shown = value === null || typeof value !== "object" ? String(value)
    : readingText({ value, bound }, value.unit ? { format: readableReadingFormatter([value]) } : {});
  return [metric ? metricText(metric).name : label, shown].filter(Boolean).join(" ");
}

/** The values of one line, with their names. */
export const answerFacts = line => tip(element("span", {}, `${line.name === null ? "" : `${line.name}: `}${line.facts.map(factText).join(" · ")}`), answerLine(line));
