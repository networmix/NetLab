import { exactText } from "../../dom.js";
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { absent, runClock, scaleReading } from "../../quantity.js";

/** A time row uses the clock of the longest run, including when its runs use different time units. */
export function studyClock(horizons, moments) {
  const milliseconds = time => time.approx * (time.unit === "s" ? 1000 : 1);
  const length = horizons.filter(time => !absent(time)).reduce((longest, time) =>
    longest && milliseconds(longest) >= milliseconds(time) ? longest : time, null);
  const converted = time => absent(time) || length.unit === time.unit ? time
    : scaleReading({ value: time }, time.unit === "s" ? 3 : -3, length.unit).value;
  const clock = runClock(length, moments.filter(time => !absent(time)).map(converted));
  return value => clock.text(converted(value));
}

export const amountTip = (value, label) => value?.exact ? tip(element("span", {}, label), exactText(value)) : label;
