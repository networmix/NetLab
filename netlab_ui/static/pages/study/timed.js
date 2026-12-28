import { svgElement as svg } from "../../dom.js";
import { button, element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { apart, exactEnd, exactShares, greatest, lacking, lackingTip } from "../../metrics/reading.js";
import { axisPercent, momentText, quantityReadingTexts, readableQuantities, readableReadingFormatter, tooltipQuantityText, tooltipShareText } from "../../quantity.js";
import { amountTip, studyClock } from "./amounts.js";
import { overviewTable } from "./compare.js";
import { swatch } from "./marks.js";
import { over, same, stateTip, variantHeading } from "./names.js";
import { text } from "./text.js";

const phases = ["loss_after", "loss_during"];
const metrics = [...phases, "convergence", "loss"];

function rankedLoss(series, width, comparison) {
  const words = text.timed;
  const linesFor = (values, name, other = false) => phases.flatMap(phase => values[phase].length
    ? [{ points: values[phase], phase, style: phase === "loss_after" ? "after" : "during", name, other }]
    : []);
  const lines = [...linesFor(series, comparison?.ownName),
    ...comparison ? linesFor(comparison.series, comparison.name, true) : []];
  if (!lines.length) return "";
  const peak = Math.max(...lines.map(({ points }) => points[0][1]));
  const step = peak <= 0.1 ? 0.025 : peak <= 0.5 ? 0.1 : 0.25;
  const marks = Math.max(1, Math.ceil(peak / step));
  const left = 46, right = width - 12, top = 12, base = 276;
  const x = rank => left + rank * (right - left);
  const y = share => base - share / (marks * step) * (base - top);
  const graph = svg("svg", { class: "curves", width, height: base + 26, viewBox: `0 0 ${width} ${base + 26}`, role: "img", "aria-label": words.chart });
  for (let i = 0; i <= marks; i += 1) {
    const at = y(i * step);
    graph.append(svg("line", { class: "grid", x1: left, x2: right, y1: at, y2: at }),
      svg("text", { class: "axis", x: left - 8, y: at + 4 }, axisPercent(i * step)));
  }
  for (const rank of [0, 0.25, 0.5, 0.75, 1]) {
    const align = rank === 0 ? "first" : rank === 1 ? "last" : "";
    graph.append(svg("text", { class: align, x: x(rank), y: base + 20 }, rank === 1 ? words.allCases : axisPercent(rank)));
  }
  for (const { points, style, other } of lines) {
    const rows = points.map(([end, share]) => `V${y(share)}H${x(end)}`);
    const shape = `M${left},${y(points[0][1])}${rows.join("")}`;
    graph.append(svg("path", {
      class: other ? `${style} other` : style,
      d: style === "after" && !other ? `${shape}V${base}H${left}Z` : shape,
    }));
  }
  return element("div", { class: "timed-loss" }, element("h3", {}, tip(element("span", {}, words.chart), words.chartTip)), graph,
    element("p", { class: "keys" }, ...lines.map(({ phase, style, name, other }) =>
      element("span", {}, element("i", { class: other ? `${style} other` : style }),
        name ? `${name} · ${words.phase[phase]}` : words.phase[phase]))));
}

function caseLink({ case_ref: ref, several_events }, link, variant, axis, label = null, exact = null) {
  const words = text.timed;
  const caption = label ?? (several_events ? words.run : words.case);
  if (!ref) return tip(element("span", { title: exact }, caption), exact);
  const run = variant?.rows.find(one => one.revision === ref.record_revision);
  const name = run?.point;
  const href = link(ref, several_events ? { several_events } : null);
  const index = (several_events ? words.runRecord : words.caseRecord)(ref.run_index);
  const title = [exact, variant && variantHeading(axis, variant), name, run?.record ?? run?.row, index].filter(Boolean).join(" · ");
  const target = element(href ? "a" : "span", { href, title }, caption);
  if (exact) tip(target, title, { tapFirst: true });
  return name ? element("span", {}, target, element("small", {}, name)) : target;
}

function stoppedRuns(rows, variants, link, axis) {
  const words = text.timed;
  return rows.flatMap(row => {
    if (!row.stopped.length) return [];
    const variant = variants.find(one => one.variant_key === row.variant_key);
    const total = row.stopped.reduce((count, group) => count + group.count, 0);
    const heading = words.stoppedCases(variantHeading(axis, variant), total);
    return [element("section", { class: "timed-stops", "aria-label": heading },
      element("h3", {}, heading),
      element("ul", {}, ...row.stopped.map(group => {
        const { start, end, horizon } = group;
        let coverage = "";
        if (start) {
          const clock = studyClock([horizon], [start, end, horizon]);
          coverage = tip(element("span", {}, ` · ${words.interval(clock(start), clock(end), clock(horizon))}`),
            words.coveredTip(momentText(start), momentText(end), momentText(horizon)));
        }
        return element("li", {}, stateTip(group, `${group.state} · ${group.count}`), coverage, " · ", caseLink(group, link, variant, axis));
      })))];
  });
}

const isPhase = key => key.startsWith("loss_");

function maximumTexts(key, readings) {
  if (isPhase(key)) return quantityReadingTexts(readings, { display: "percent" });
  return readableReadingFormatter(readings.map(reading => reading?.value))(readings);
}

function maximumText(reading, value, largest = true) {
  if (reading.bound === "at_least") return text.timed.atLeast(value);
  return largest ? greatest(value, reading.value.approx) : value;
}

function referenceReading(key, own, peer, value, other, runs) {
  const words = text.timed;
  if (!peer?.value) {
    if (key !== "convergence" || !peer) return "";
    const [explanation, options] = lackingTip(peer);
    const lines = (peer.omissions ?? []).map(({ state, message, count }) => [`${state} · ${count}`, message]);
    return element("span", { class: "beside" },
      tip(element("span", {}, text.vs(peer.omissions?.length === 1 ? peer.omissions[0].state : lacking(peer))),
        explanation, { ...options, lines: [...lines, ...options.lines ?? []] }));
  }

  const phase = isPhase(key);
  // The number of the other study is of one of its runs as well.
  const point = runs?.find(run => run.revision === peer.case_ref?.record_revision)?.point;
  const target = element("span", { class: "beside" }, text.vs(maximumText(peer, value, !phase)), point ? element("small", {}, ` ${point}`) : "");
  if (phase) return tip(target, null, { lines: exactShares([text.thisRun, own], [text.otherRun, peer], false) });

  const lines = [[text.otherRun, tooltipQuantityText(peer.value)]];
  if (key === "convergence") {
    if (own?.value) lines.unshift([text.thisRun, tooltipQuantityText(own.value)]);
    return tip(target, words.convergenceDifference, { lines });
  }
  return tip(target, other.offered_differs ? words.differentOffer : words.volumeDifference, { lines });
}

function reading(key, row, link, value, variant, axis, absent = "") {
  const words = text.timed, measured = row?.metrics[key];
  const marked = (...parts) => tip(element("span", { class: "timed-reading" }, ...parts), absent);
  if (!row) return [absent ? marked("–") : "–"];
  const { value: maximum, bound, known, failure_total: total, positive, omissions = [] } = measured;
  const phase = isPhase(key);
  const notes = omissions.map(reason => element("small", {}, stateTip(reason, `${reason.state} · ${reason.count}`)));
  // The placement also gives loss after convergence for cases that stopped. Keep their stop reasons with that value.
  const stops = key === "loss_after" ? row.stopped.map(group => ({ kind: "stopped", ...group }))
    : measured.gaps.filter(gap => gap.kind === "stopped");
  const stopped = stops.reduce((n, group) => n + group.count, 0);
  const note = (label, ...details) => element("small", {}, tip(element("span", {}, label), ...details));
  if (stopped) notes.push(note(maximum ? words.stopped(stopped) : `${stopped} ${stops[0].state}`, ...lackingTip({ gaps: stops, known })));
  for (const [state, gaps] of Map.groupBy(row.run_omissions ?? [], gap => gap.state)) {
    const count = gaps.reduce((total, gap) => total + gap.count, 0);
    notes.push(note(`${count} ${state}`, ...lackingTip({ gaps, known })));
  }
  if (!maximum) {
    const [explanation, options] = lackingTip(measured);
    const needsOther = !notes.length || absent || (options.lines?.length ?? 0) > omissions.length;
    const state = needsOther ? tip(element("span", {}, notes.length ? "–" : lacking(measured)),
      [explanation, absent].filter(Boolean).join(" "), options) : "";
    return [element("span", { class: "timed-reading" }, state,
      known ? element("small", {}, words.zeroIn(key, known, total)) : "", ...notes)];
  }
  const shown = maximumText(measured, value);
  const end = key === "loss_after" ? exactEnd(measured, row.metrics.loss_simulated) : [];
  const exact = end.length ? end.map(line => line.join(" ")).join("\n") : (phase ? tooltipShareText : tooltipQuantityText)(maximum);
  const [explanation, options] = lackingTip(measured);
  return [element("span", { class: "timed-reading" },
    element("strong", {}, caseLink(measured, link, variant, axis, shown, [exact, absent].filter(Boolean).join("\n"))),
    bound === "at_least" ? note(words.measured(known, total),
      [words.measuredTip, explanation].filter(Boolean).join(" "), options) : "",
    phase ? element("small", {}, words.failures(positive, known)) : "",
    ...notes)];
}

function worstCases(rows, variants, link, axis) {
  const words = text.timed;
  return rows.flatMap(row => {
    const variant = variants.find(one => one.variant_key === row.variant_key);
    if (!row.worst) return [];
    const keys = ["peak_loss", "time_with_loss"];
    const different = keys.filter(key => {
      const { case_ref: ref, complete } = row.metrics[key];
      return !complete || ref && Object.keys(ref).some(name => ref[name] !== row.worst.case_ref[name]);
    });
    const complete = row.metrics.loss.complete;
    return [element("section", { class: "answer-variant" }, element("h3", {}, variantHeading(axis, variant)),
      element("p", {}, tip(element("span", {}, complete ? words.worst : words.worstMeasured), complete ? words.worstTip : words.worstRecordedTip),
        " · ", caseLink(row.worst, link, variant, axis)),
      element("dl", { class: "facts" }, ...keys.flatMap(key => [
        element("dt", {}, words[key]), element("dd", {}, row.worst.readings[key].state ? stateTip(row.worst.readings[key])
          : amountTip(row.worst.readings[key], readableQuantities([row.worst.readings[key]])[0])),
      ]), ...different.flatMap(key => [
        element("dt", {}, words.maximum(words[key])), element("dd", {}, ...reading(key, row, link, maximumTexts(key, [row.metrics[key]])[0], variant, axis)),
      ])))];
  });
}

export function timedComparison(rows, variants, chosen, choose, axis, width, link, more, comparison, other) {
  const words = text.timed, byVariant = new Map(rows.map(row => [row.variant_key, row]));
  const table = element("table", { class: "compare", "aria-label": words.title });
  const minimum = 128 + 112 * variants.length;
  const column = variant => variant === chosen ? "number chosen" : "number";
  const headings = variants.map((variant, i) => {
    const runs = byVariant.get(variant.variant_key)?.runs;
    const pick = button(variantHeading(axis, variant), () => choose(variant),
      { class: "quiet", "aria-pressed": String(variant === chosen) });
    return element("th", { scope: "col", class: column(variant) },
      element("span", { class: "variant" }, swatch(i), pick), runs ? over(runs) : "");
  });
  const compared = variants.map(variant => byVariant.get(variant.variant_key));
  const references = variants.map(variant => other?.timed_series?.find(line => line.own_variants.some(value => same(value, variant.variant))));
  const theirPhases = references.map(line => line?.phases);
  const untilEnd = [...rows.map(row => row.metrics), ...theirPhases].some(readings =>
    Object.keys(readings?.loss_simulated?.reasons ?? {})
      .some(reason => reason === "did-not-converge" || reason === "no-time-after-convergence"));
  // A simulation has its own line where it ends with another loss than the placement has, as on Case.
  const ends = [...compared.map(row => row?.metrics), ...theirPhases].some(readings =>
    apart(readings?.loss_simulated, readings?.loss_after));
  const keys = [...phases, ...ends ? ["loss_simulated"] : [], ...untilEnd ? ["loss_at_end"] : [], ...metrics.slice(phases.length)];
  table.append(element("thead", {}, element("tr", {},
    element("th", { scope: "col" }, axis ?? text.variant), ...headings)));
  const body = keys.map(key => {
    const volume = key === "loss";
    const beside = references.map(line => isPhase(key) ? line?.phases?.[key] : line?.[volume ? "lost_volume" : key]);
    const texts = maximumTexts(key, [...compared.map(row => row?.metrics[key]), ...beside]), values = texts.slice(0, variants.length), theirValues = texts.slice(variants.length);
    const cells = variants.map((variant, i) => {
      const peer = beside[i], absent = volume && other && !peer?.value;
      return element("td", { class: column(variant) },
        ...reading(key, compared[i], link, values[i], variant, axis, absent ? [text.noOtherReading, other.scope_reason].filter(Boolean).join(" ") : ""),
        referenceReading(key, compared[i]?.metrics[key], peer, theirValues[i], other, references[i]?.rows));
    });
    const name = key === "loss_simulated" || key === "loss_at_end" ? metricName(key) : words[key];
    return element("tr", {}, element("th", { scope: "row" }, name), ...cells);
  });
  table.append(element("tbody", {}, ...body));
  const current = byVariant.get(chosen?.variant_key);
  const chart = current && rankedLoss(current.series, Math.max(280, Math.floor(width)), comparison);
  return [overviewTable(table, { width, minimum, label: words.title }),
    ...stoppedRuns(rows, variants, link, axis),
    chart ? element("section", {}, element("h2", {}, variantHeading(axis, chosen)), chart) : "",
    ...more ? worstCases(rows, variants, link, axis) : []];
}
