// The small marks of a study: the color of a variant, the values of single runs and a bar of a share.
import { svgElement as svg } from "../../../dom.js";
import { hue } from "./names.js";

export const swatch = at => svg("svg", { class: "swatch", viewBox: "0 0 10 10", "aria-hidden": "true" }, svg("circle", { cx: 5, cy: 5, r: 5, fill: hue(at) }));

/** The dashed line of another run in a legend. */
export const dashed = () => svg("svg", { class: "dashed", viewBox: "0 0 24 10", "aria-hidden": "true" }, svg("line", { x1: 0, x2: 24, y1: 5, y2: 5 }));

/** The values of one metric in every run, on the scale that all variants share. A run that is left out is a ring. */
export function dots(points, [low, high]) {
  const at = value => high > low ? 4 + 92 * (value - low) / (high - low) : 50;
  return svg("svg", { class: "dots", "aria-hidden": "true" }, svg("line", { x1: "0%", x2: "100%", y1: 6, y2: 6 }),
    ...points.filter(one => Number.isFinite(one.value?.approx)).map(one => svg("circle", { cx: `${at(one.value.approx)}%`, cy: 6, r: 4, class: one.included ? null : "out" })));
}

/** A share of a whole, with the part of it that is `inner`. */
export function bar(share, inner) {
  const width = value => `${Math.min(100, 100 * value)}%`;
  return svg("svg", { class: "bar", "aria-hidden": "true" }, svg("rect", { class: "whole", width: "100%", height: 8, rx: 2 }),
    svg("rect", { class: "part", width: width(share), height: 8, rx: 2 }), svg("rect", { class: "inner", width: width(inner), height: 8, rx: 2 }));
}
