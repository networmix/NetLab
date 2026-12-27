// The words of the page of one case.
const many = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;

export const text = {
  group: { title: "Failure group", clear: "Clear", members: n => many(n, "failure") },
  back: "All failures", run: "Run", none: "No case is chosen", healthy: "No failure", parts: "Parts of the case",
  event: time => `Events at ${time}`, changes: { failed: "fails", outage_start: "fails", repaired: "recovers", outage_end: "recovers" },
  title: (name, n) => `${name} ${n === 1 ? "fails" : "fail"}`, between: (a, b) => `${a} – ${b}`, flow: (a, b) => `${a} → ${b}`,
  rank: (at, all) => `${at} of ${all}`, previous: "Previous failure", next: "Next failure",
  when: { title: "Time", before: "Before failure", during: "During convergence", after: "After convergence" },
  earlier: "Earlier", later: "Later", unfinished: "longer than simulated", notTimed: "Not simulated",
  tabs: { loss: "Loss", demands: "Demands", path: "Path", nodes: "Nodes", links: "Links" },
  causes: { down: "Blackhole", loop: "Micro-loop", no_route: "No route", capacity: "Congestion", drop: "Dropped", hard_drain: "Drained" },
  chart: { lost: "Lost traffic", healthy: "without failures", last: "Last FIB update", demands: n => many(n, "demand"), fewer: "Show fewer", more: n => `+ ${n}` },
  steps: {
    detection: "Link state detection", link_down: "Link-down delay", member_up: "LAG member recovery", hold: "Hold timer", discovery: "Neighbor discovery", hello: "Hello propagation", adjacency: "Adjacency announcement",
    session: "BGP session establishment", flooding: "IGP flooding", spf: "SPF delay", route_delete: "Route delete delay", bgp_decision: "BGP decision process", bgp_update: "BGP UPDATE propagation",
    controller_read: "Controller period", controller: "Controller delay", fib_update: "FIB update",
  },
  looks: { detection: "Detection", session: "Session setup", propagation: "Propagation", computation: "Route computation", deletion: "Delete delay", controller: "Controller", install: "FIB update" },
  loss: { places: "Where traffic is lost", demands: "Demands that lose traffic", place: "Place", cause: "Cause", lost: "Lost", none: "Nothing is lost", unknown: "Places of loss are not recorded", more: n => `${many(n, "more demand")}` },
  demands: { from: "From", to: "To", corner: "Src \\ Dst", none: "No loss", lasting: "Not recovered", upTo: value => `up to ${value}`, noTimes: "This answer has no times", other: n => `${many(n, "demand")} without loss` },
  path: { choose: "Choose a demand", none: "Paths are not recorded", ways: "Paths at this time", changes: "Path over time", step: "Step", node: "Node", share: "Share", ends: { delivered: "", no_route: "no route", blackhole: "blackhole", loop: "loop" }, more: n => `+ ${many(n, "path")}` },
  nodes: { node: "Node", received: "Received", offered: "Offered", all: "All nodes", updates: "FIB updates", none: "No FIB updates", unknown: "FIBs are not recorded", routes: n => many(n, "destination") },
  fib: {
    title: "Forwarding table", destination: "Destination", next: "Next hop", protocol: "Protocol", update: "Next update", was: hops => `was ${hops}`, noRoute: "No route", tunnel: "Tunnel",
    protocols: { igp: "IGP", open_r: "Open/R", bgp: "BGP" }, changed: (n, all) => `${n} of ${many(all, "route")} changed`, first: n => `First ${n}`,
  },
  links: { link: "Link", load: "Load", capacity: "Capacity", utilization: "Utilization", unknown: "Loads are not recorded", compute: "Compute loads", more: n => many(n, "more direction") },
};
