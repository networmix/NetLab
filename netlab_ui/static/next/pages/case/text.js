// The words of the page of one case.
const many = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;

export const text = {
  group: { title: "Failure group", clear: "Clear", members: n => many(n, "failure") },
  back: "All failures", none: "No case is chosen", healthy: "No failure", parts: "Parts of the case",
  event: time => `Events at ${time}`, changes: { failed: "fails", outage_start: "fails", repaired: "recovers", outage_end: "recovers", task_start: "starts", task_end: "ends" },
  from: { tables: "Tables", study: "Study", results: "All failures", run: "Run" },
  title: (name, n) => `${name} ${n === 1 ? "fails" : "fail"}`, between: (a, b) => `${a} – ${b}`, flow: (a, b) => `${a} → ${b}`,
  runName: n => `Run ${n}`,
  simulated: time => `${time} simulated`,
  simulate: {
    run: "Simulate", save: "Save and simulate", cancel: "Cancel", times: "Times of the simulation", time: "Time", value: "Value", from: "From", file: "Model", standard: "Default", of: "Of", many: n => `${n} places`, missing: "Not stated",
    required: (label, target) => `${label} of ${target}`, unknown: "The model has no value for it", later: "–", again: "Check again",
    steps: { changed: () => "", needed: () => "Fill in what the model leaves out", asking: () => "Preparing the question…", checking: n => `The simulator checks the question… ${n} s`, ready: () => "" },
    adds: "Added to the model", exists: name => `The model already asks this in ${name}`, unsaved: "Your other changes to the model are saved too",
    noFile: "The model of this record is not in the project", other: name => `${name} has unsaved changes`, untitled: "The new model", tooLarge: "The model is too large to change here",
    model: "Open the model", busy: "Another run is in progress", moved: "The model has changed", elsewhere: name => `Open ${name} to undo the change to it`, saved: name => `${name} is saved with the question`, idle: why => `The run has not started: ${why}`, undo: "Undo", undone: name => `${name} is as it was before`,
  },
  rank: (at, all) => `${at} of ${all}`, previous: "Previous failure", next: "Next failure",
  when: { title: "Time", before: "Before failure", during: "During convergence", after: "After convergence" },
  earlier: "Earlier", later: "Later", unfinished: "longer than simulated", notTimed: "Not simulated", notRecorded: "Not recorded", unmoved: "–",
  times: value => `${Number(Number(value).toPrecision(3))}×`, at: (name, when) => `${name}, ${when}`,
  find: "Find", found: n => many(n, "row"), nothing: "Nothing found", all: "Show all",
  history: { title: n => `Events (${n})`, name: "Events", first: n => `First ${n}` },
  twin: (question, lost) => `${question}: ${lost} lost`,
  scale: {
    back: "Results", links: "Tightest links", between: "Between places", more: n => `+ ${many(n, "more pair")} of places`,
  },
  scaleTabs: { limit: "Limit", nodes: "Nodes", links: "Links" },
  tabs: { loss: "Loss", demands: "Demands", path: "Path", nodes: "Nodes", links: "Links" },
  causes: { down: "Blackhole", loop: "Micro-loop", no_route: "No route", capacity: "Congestion", drop: "Dropped", hard_drain: "Drained" },
  chart: { lost: "Lost traffic", unknown: "Lost traffic over time is not recorded", healthy: "without failures", last: "Last FIB update", demands: n => many(n, "demand"), fewer: "Show fewer", more: n => `+ ${n}` },
  steps: {
    detection: "Failure detection", link_down: "Link-down delay", member_up: "LAG member recovery", hold: "Hold timer", discovery: "Neighbor discovery", hello: "Hello propagation", adjacency: "Adjacency announcement",
    session: "BGP session establishment", flooding: "IGP flooding", spf: "SPF delay", route_delete: "Route delete delay", bgp_decision: "BGP decision process", bgp_update: "BGP UPDATE propagation",
    controller_read: "Controller period", controller: "Controller delay", fib_update: "FIB update",
  },
  looks: { detection: "Detection", session: "Session setup", propagation: "Propagation", computation: "Route computation", deletion: "Delete delay", controller: "Controller", install: "FIB update" },
  loss: { places: "Where traffic is lost", demands: "Lost traffic by demand", place: "Place", cause: "Cause", demand: "Demand", healthy: "Without failures", delivered: "Delivered", lost: "Lost", none: "Nothing is lost", notRecorded: "Lost traffic is not recorded", unknown: "Places of loss are not recorded", more: n => `${many(n, "more demand")}` },
  demands: { from: "From", to: "To", corner: "Src \\ Dst", none: "No loss", lasting: "Not recovered", upTo: value => `up to ${value}`, noTimes: "This answer has no times", notRecorded: "Recovery times are not recorded", full: "Congestion only", other: n => `${many(n, "demand")} without loss` },
  path: { choose: "Choose a demand", none: "Paths are not recorded", ways: "Paths at this time", changes: "Path over time", step: "Step", node: "Node", share: "Share", ends: { delivered: "", no_route: "no route", blackhole: "blackhole", loop: "loop" }, more: n => `+ ${many(n, "path")}` },
  nodes: { node: "Node", received: "Received", offered: "Offered", all: "All nodes", updates: "FIB updates", none: "No FIB updates", unknown: "FIBs are not recorded", notRecorded: "Received traffic is not recorded", several: "No demand ends at a single node", more: n => many(n, "more node"), of: name => `Links of ${name}`, routes: n => many(n, "destination") },
  fib: {
    title: "Forwarding table", destination: "Destination", next: "Next hop", protocol: "Protocol", update: "Next update", was: hops => `was ${hops}`, noRoute: "No route", tunnel: "Tunnel",
    protocols: { igp: "IGP", open_r: "Open/R", bgp: "BGP" }, changed: (n, all) => `${n} of ${many(all, "route")} changed`, first: n => `First ${n}`,
  },
  links: { failed: n => `Failed links (${n})`, link: "Link", load: "Load", capacity: "Capacity", utilization: "Utilization", unknown: "Loads are not recorded", compute: "Compute loads", settled: "Loads after convergence", source: question => `From the placement answer ${question}`, show: "Show loads", more: n => many(n, "more direction"), others: n => many(n, "more link") },
};
