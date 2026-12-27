// The steps into a drawing carry the kind and name of each container.
import { readTupleKey, tupleKey } from "../identity.js";

export const drawingPath = (kind, address) => address.split("/").map(name => ({ kind, name }));
export const drawingAddress = (path, kind) => path.filter(step => step.kind === kind).map(step => step.name).join("/");
export const sameStep = (a, b) => Boolean(a && b && a.kind === b.kind && a.name === b.name);
export const samePath = (a, b) => a.length === b.length && a.every((step, i) => sameStep(step, b[i]));
export const writeDrawingPath = path => path.length ? tupleKey(path.map(({ kind, name }) => [kind, name])) : null;

export function readDrawingPath(key) {
  const steps = readTupleKey(key);
  if (!steps?.length || !steps.every(step => Array.isArray(step) && step.length === 2
    && ["place", "node"].includes(step[0]) && typeof step[1] === "string" && step[1].length)) return null;
  return steps.map(([kind, name]) => ({ kind, name }));
}
