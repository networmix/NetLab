// The words of the page with the results of a file or a record.
const many = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;

export const text = {
  none: "No results", run: "Run", status: "Status", study: "Study", tables: "Tables", course: "Over time", questions: "Questions", question: "Question", answer: "Answer", failures: "Failures",
  states: { refused: "Refused", not_answered: "Not answered" },
  warnings: n => many(n, "warning"),
  kinds: { run: n => `Runs (${n})`, link: n => `Any one link (${n})`, node: n => `Any one node (${n})`, place: n => `Any one place (${n})`, cable: n => `Any one cable (${n})`, other: n => `Failures (${n})` },
  failed: { run: "Run", link: "Failed link", node: "Failed node", place: "Failed place", cable: "Failed cable", other: "Failure" },
  runs: { name: n => `Run ${n}`, highest: "Highest loss at one time", lost: value => `${value} lost at one time` },
  or: " or ", others: n => `${n} more`, healthy: "No failure", scale: (factor, fit) => `No failure, traffic ${fit === "at_least" ? "at least " : ""}${factor}`, upTo: value => `up to ${value}`, lossIn: (n, all) => `in ${n} of ${many(all, "failure")}`,
  change: (more, less, all) => `higher in ${more}, lower in ${less} of ${many(all, "failure")}`,
  unfinished: n => `${many(n, "run")} ended earlier`, notTimed: "Not simulated", notRecorded: "Not recorded", unsettled: "longer than simulated", unmoved: "–",
  loss: (after, during) => during === null ? `${after} lost` : `${after} lost, ${during} during convergence`,
  moving: (during, time) => `${during} lost during convergence, ${time}`,
  key: { healthy: "without failures", after: "after convergence", more: "added by rerouting", during: "during convergence" },
  times: value => `${Number(Number(value).toPrecision(3))}×`,
  fullest: "Fullest link", find: "Find a failure", found: n => many(n, "failure"), nothing: "Nothing found",
  rest: (n, most) => `${many(n, "more failure")}, up to ${most}`, all: "Show all", between: (a, b) => `${a} – ${b}`,
};
