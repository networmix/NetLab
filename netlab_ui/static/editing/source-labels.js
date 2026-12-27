import { stepOf } from "./steps.js";
import { text } from "../pages/model/text.js";

function modelPath(path) {
  return path[0] === "recipe" && path[2] === "add" && path.length > 3 && path[3] !== "file"
    ? path.slice(3) : path;
}

export function sourceFieldLabel(schema, location) {
  const path = modelPath(location);
  if (path[0] === "recipe" && path.length > 3) {
    let fields = stepOf({ [path[2]]: {} }).fields, field;
    for (const key of path.slice(3)) {
      field = fields?.find(one => one.name === key);
      fields = field?.inner;
    }
    if (field) return field.label;
  }
  return schema?.specOf(path)?.label ?? text.words(String(path.at(-1) ?? "model"));
}

export function recordedDifference(schema, { path: location, recorded, status }) {
  const path = modelPath(location);
  const [section, name] = path, key = path.at(-1);
  if (section === "failures" && key === "links" && (recorded === "*" || recorded === "**")) {
    const unit = recorded === "*" ? text.fail.bundle : text.fail.wire;
    return `${name}: ${text.fail.unit} ${unit.toLowerCase()}`;
  }
  if (section === "study" && name === "vars" && typeof key === "string" && Array.isArray(recorded)) {
    return `${key}: ${recorded.join(", ")}`;
  }
  const field = sourceFieldLabel(schema, path), prefix = section !== "recipe" && path.length >= 3 && typeof name === "string" ? `${name}: ` : "";
  const value = Array.isArray(recorded) ? recorded.join(", ") : recorded;
  if (status === "current") return `${prefix}No ${field.toLowerCase()}`;
  return `${prefix}${field}${value == null ? "" : ` ${value}`}`;
}
