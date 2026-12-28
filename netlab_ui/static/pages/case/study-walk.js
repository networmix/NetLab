import { readAddress } from "../../frame/address.js";
import { variantHeading } from "../study/names.js";
import { rowsQuery } from "../study/rows.js";

const numberOf = value => value === undefined || value === null ? undefined : Number(value);

/**
 * Read the same checked, sorted list that opened this case. A neighbour with several events has the page of a run, with
 * the same way back.
 */
export async function studyWalk(state, visit, { href, find }) {
  const above = readAddress(state.above);
  if (above?.page !== "study" || above.state.tab !== "cases" ||
      !above.state.record || !above.state.revision || !above.state.snapshot) return null;
  const from = above.state;
  const [question, study, design, rank] = JSON.parse(state.case_walk);
  if (typeof question !== "string" || !Number.isSafeInteger(rank) || rank < 0) return null;
  const file = await find(from.record);
  if (!file) return null;
  const target = file.kind === "plan" ? { plan: file.id, plan_revision: from.revision }
    : { record: file.id, record_revision: from.revision };
  const query = rowsQuery(from, { question, study }, design && { variant_key: design });
  const read = cursor => visit.request("/screens/table", { ...target, ...query, cursor });
  const page = await read(from.cursor);
  const index = rank - page.offset;
  const here = page.rows[index]?.case_ref;
  if (!here || here.question !== state.question || here.record_revision !== state.revision ||
      here.study_index !== Number(state.study ?? 0) || here.case_index !== numberOf(state.case) || here.run_index !== numberOf(state.run)) return null;

  async function beside(step, cursor) {
    const adjacent = index + step;
    if ((adjacent < 0 || adjacent >= page.rows.length) && !cursor) return null;
    const samePage = adjacent >= 0 && adjacent < page.rows.length;
    const list = samePage ? page : await read(cursor);
    const nextRank = rank + step;
    const row = list.rows[nextRank - list.offset], ref = row?.case_ref;
    const record = ref && list.case_records?.[ref.record_revision];
    if (!record) return null;
    const place = {
      record, revision: ref.record_revision, question: ref.question, study: ref.study_index || null, run: ref.run_index,
      above: href("study", { ...from, cursor: samePage ? from.cursor : cursor }),
    };
    return row.several_events ? { page: "run", state: place }
      : { page: "case", state: { ...place, case: ref.case_index, case_walk: JSON.stringify([question, study, design, nextRank]) } };
  }
  const [previous, next] = await Promise.all([beside(-1, page.previous), beside(1, page.next)]);
  const { variant_label: label, point, seed, name, runs, failure_label, failure_kinds, occurrences, total_occurrences: total, chance } = page.rows[index];
  // The label is one text for every kind, so their number has a field of its own.
  const kinds = failure_label ? [failure_label] : failure_kinds ?? [], kindCount = failure_kinds?.length ?? 0;
  // The number covers the runs that the list has read: those of one seed, or of every seed or point once none is missing.
  const complete = runs > 1 && page.runs.used === page.runs.planned;
  const together = !complete ? null : page.point_label === "points" ? "points" : seed != null && !from.seed ? "seeds" : null;
  const often = occurrences?.approx && total?.approx ? { times: occurrences.approx, total: total.approx, runs, together, kinds, kindCount } : chance?.approx ? { share: chance.approx, runs, together, kinds, kindCount } : null;
  return { rank, failures: page.total, previous, next, variant: [variantHeading(page.axis, { label }), point].filter(Boolean).join(" · "), seed, name, often };
}
