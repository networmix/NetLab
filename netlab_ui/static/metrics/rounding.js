// What is said of two answers that rounded the same traffic by different quanta.
import { exactText } from "../dom.js";
import { quantityText } from "../quantity.js";

/** The quanta of the two answers, and how much traffic that moved to other pairs, where the amounts are known. */
export function roundingText({ quantum: [first, second], moved }) {
  const quanta = `Traffic rounded by ${exactText(first, false)} and ${exactText(second)}`;
  return moved ? `${quanta}, which moved ${quantityText(moved, "number", true)} to other pairs` : quanta;
}
