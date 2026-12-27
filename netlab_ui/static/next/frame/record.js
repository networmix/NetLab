// The record that an address names, for every page of the results.
import { element } from "./controls.js";
import { text } from "./text.js";

/** Opens the record, so that the server can answer about it. When the project has no such file, the page says so and gets false. */
export async function openRecord({ files }, host, path, visit) {
  if (!path || await visit(files.openRecord(path, visit))) return true;
  host.append(element("p", { class: "empty" }, text.missing.file(path)));
  return false;
}
