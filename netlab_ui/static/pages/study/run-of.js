// Which run of a study a page of one record shows, when a page of that study has opened it.
import { readAddress } from "../../frame/address.js";
import { runName, variantOf } from "./names.js";
import { axisSelection } from "./selection.js";

/** The coordinates that the page above has chosen decide which of them its runs differ in. */
function chosenIn({ page, state }) {
  if (page === "study") return axisSelection(state);
  const { axis, coordinates, coordinate_values } = JSON.parse(state.selection ?? "{}");
  return { axis, coordinates, coordinate_values };
}

/** What a page writes of the run: its variant and its seed, or an empty text. */
export const saidOf = run => run ? runName({ point: run.variant, seed: run.seed == null ? null : { value: run.seed } }) : "";

/**
 * The variant and the seed of a run in the words of the study or the table that opened it, or null for a run without
 * coordinates. The record is found by its content, whatever its file is called.
 */
export async function runAbove({ above, revision, question }, visit, find) {
  const opener = above && readAddress(above);
  if (!["study", "tables"].includes(opener?.page) || !opener.state.record) return null;
  const file = await find(opener.state.record);
  if (!file) return null;
  const from = opener.state.revision, target = file.kind === "plan" ? { plan: file.id, plan_revision: from }
    : { record: file.id, record_revision: from, study_rows: true };
  const found = await visit.request("/screens/table", {
    ...target, table: "runs", include_axes: true, limit: 1,
    selection: { question, ...chosenIn(opener), records: [revision] },
  });
  const [row] = found.rows;
  return row && Object.keys(row.coordinates).length ? { variant: variantOf(found.axis, row), seed: row.seed } : null;
}
