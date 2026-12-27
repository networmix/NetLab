/** The name and the number of the expansion occupy separate fields of a Case address. */
export const demandAddress = ([demand, demand_part]) => ({ demand, demand_part, whole_demand: null });

export function demandChoice({ demand, demand_part }) {
  if (!demand || !/^(0|[1-9][0-9]*)$/.test(demand_part)) return null;
  const part = Number(demand_part);
  return Number.isSafeInteger(part) ? [demand, part] : null;
}

export const sameDemand = (a, b) => Boolean(a && b && a[0] === b[0] && a[1] === b[1]);
