import { readTupleKey, tupleKey } from "../../identity.js";
import { readKey } from "./names.js";

/** A secondary value remains typed on the way from the URL to the screen request. */
export function axisSelection({ axis, axis_values }) {
  const pairs = readTupleKey(axis_values) ?? [];
  const coordinate_values = Object.fromEntries(pairs.flatMap(pair => {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string") return [];
    const [name, key] = pair, value = readKey(key);
    return name !== axis && value ? [[name, value]] : [];
  }));
  return { ...axis ? { axis } : {}, ...Object.keys(coordinate_values).length ? { coordinate_values } : {} };
}

export const axisAddress = values => values.size ? tupleKey([...values]) : null;
