// The words of the page with the results of a file or a record.
const many = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;

export const text = {
  none: "No results", reading: "Reading…", run: "Run", status: "Status", study: "Study", tables: "Tables", course: "Over time", questions: "Questions", question: "Question", answer: "Answer", failures: "Failures",
  states: { refused: "Refused", not_answered: "Not answered" },
  warnings: n => many(n, "warning"),
  kinds: { run: n => `Runs (${n})`, link: n => `Any one link (${n})`, node: n => `Any one node (${n})`, place: n => `Any one place (${n})`, cable: n => `Any one cable (${n})`, other: n => `Failures (${n})`,
    demand: n => `Draws of the demand (${n})`, demand_and_failure: n => `Draws of the demand and failures (${n})` },
  failed: { run: "Run", link: "Failed link", node: "Failed node", place: "Failed place", cable: "Failed cable", other: "Failure", demand: "Draw", demand_and_failure: "Draw and failure" },
  draw: { name: n => `Draw ${n}`, both: (n, name) => `Draw ${n}: ${name}`, mean: "Mean demand", healthy: "No failure, mean demand", traffic: "Traffic, × mean" },
  runs: { name: n => `Run ${n}`, drawn: (n, draw) => `Run ${n}, ${draw}`, draw: n => `draw ${n}`, mean: "mean demand", highest: "Highest loss at one time", lost: value => `${value} lost at one time` },
  or: " or ", others: n => `${n} more`, healthy: "No failure", scale: (factor, fit) => `No failure, traffic ${fit === "at_least" ? "at least " : ""}${factor}`, upTo: value => `up to ${value}`, lossIn: (n, all, one) => `in ${n} of ${many(all, one)}`,
  one: { failure: "failure", draw: "draw" },
  change: (more, less, all, one) => `higher in ${more}, lower in ${less} of ${many(all, one)}`,
  unfinished: n => `${many(n, "run")} ended earlier`, notTimed: "Not simulated", notRecorded: "Not recorded", unsettled: "longer than simulated", unmoved: "–", span: (from, to) => `${from} to ${to}`,
  loss: (after, during) => during === null ? `${after} lost` : `${after} lost, ${during} during convergence`,
  moving: (during, time) => `${during} lost during convergence, ${time}`,
  key: { healthy: "without failures", mean: "at mean demand", after: "after convergence", more: "added by rerouting", during: "during convergence" },
  times: value => `${Number(Number(value).toPrecision(3))}×`,
  fullest: "Fullest link", find: one => `Find a ${one}`, found: (n, one) => many(n, one), nothing: "Nothing found",
  rest: (n, most, one) => `${many(n, `more ${one}`)}, up to ${most}`, all: "Show all", between: (a, b) => `${a} – ${b}`,
};
