/** The name and the number of the expansion occupy separate fields of a Case address. */
export const demandAddress = ([demand, demand_part]) => ({ demand, demand_part });

export function demandChoice({ demand, demand_part }) {
  const part = Number(demand_part ?? 0);
  return demand && Number.isSafeInteger(part) && part >= 0 ? [demand, part] : null;
}

export const sameDemand = (a, b) => Boolean(a && b && a[0] === b[0] && a[1] === b[1]);
