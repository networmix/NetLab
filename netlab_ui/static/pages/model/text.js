// The words of the model page.
import { text as frameText } from "../../frame/text.js";

const count = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
const bytes = n => `${(n / 1e6).toLocaleString("en-US", { maximumFractionDigits: 2 })} MB`;
const list = names => new Intl.ListFormat("en").format(names);

export const text = {
  badSelectionAddress: "The selection in this Model address has an invalid format.",
  badLevelAddress: "A Model address must give the kind and name of each level of the drawing.",
  large: {
    size: (size, most) => `This file has ${bytes(size)}, and the editor takes at most ${bytes(most)}.`, change: "Change it in another program.",
    good: "NetLab accepts this model.", again: "Check again",
  },
  list, more: n => `and ${n} more`, notListed: n => `${count(n, "object")} of a large model not listed.`,
  /** How many elements a selection takes. */
  elements: { nodes: n => count(n, "node"), links: n => count(n, "link"), physical: n => n === 1 ? "1 cable or place" : `${Number(n).toLocaleString("en-US")} cables and places`, domains: n => count(n, "domain"), demands: n => count(n, "demand") },
  use: "Use", cancel: "Cancel", restore: "Restore", lost: names => `What you typed in ${names} was not taken.`, close: "Close", add: "Add", change: "Change", needNumber: "Enter a number above zero.", needName: "Enter a name.",
  taken: name => `${name} already exists.`, moved: "The text has changed, so choose again.", needZero: "Enter zero or a larger number.", needCount: "Enter a whole number above zero.", wait: "Wait until the network is checked.",
  held: { check: "Possible when the network on the page is checked.", field: "Possible when the open field is finished." }, copies: "Copies",
  actions: { undo: "Undo", redo: "Redo", save: "Save" },
  remove: { references: "These lines name what you are deleting and will change along with it." },
  save: { title: "Save the model", copy: "Save a copy", name: "File name", first: "model.yaml", form: "Enter a file name without folder separators.", folder: "Open a project folder to save the model." },
  bar: { source: "YAML", map: "Map", diagram: "Diagram", settings: "Settings", variant: "Variant" },
  census: {
    build: "Build the map", stop: "Stop", unbuilt: "Map not built", before: "Drawing from before the change", variant: name => `Map of ${name} not built`,
    running: ({ step, seconds }) => ["Building the map from Census data", ...step ? [`step ${step.index} of ${step.total}`] : [], `${Math.floor(seconds)} s`].join(", "),
    other: "NetLab is building the map of another model.", first: "Build the map first.",
  },
  status: {
    linksShown: (shown, total) => `${shown.toLocaleString("en-US")} of ${count(total, "link")} shown`,
    shown: { nodes: n => `${count(n, "node")} shown`, links: n => `${count(n, "link")} shown` },
    capacityChangeCount: (n, exact, coverage) => `Capacity changes: ${exact ? count(n, "link") : n ? `at least ${count(n, "link")}` : "–"} · ${coverage}`,
    drawingPending: "Checking this draft", drawingUnavailable: "Unavailable for this draft",
    nodes: n => count(n, "node"), links: n => count(n, "link"), check: seconds => `Checking, ${seconds} s`, previous: "Previous drawing", previousTip: "This drawing is from before the latest change.", variant: name => `Error in ${name}`, built: (n, all) => `Checked ${n} of ${count(all, "run")}`, after: name => `After: ${name}`, whole: "Show the whole network", before: "Drawing from before the error", errors: n => count(n, "error"), line: n => `Line ${n}`,
    totals: { nodes: "Nodes", links: "Links", capacity: "Total capacity", traffic: "Total traffic" },
    wholeBlocked: (message, step) => step ? `${step}. ${message}` : message,
    editTotals: "Edit totals", modelStatus: "Model status", moreTotals: n => `and ${n.toLocaleString("en-US")} more`,
    direction: (from, to, both = false) => `${from} ${both ? "↔" : "→"} ${to}`,
    capacity: direction => `Capacity ${direction}`,
    change: (label, before, now) => `${label} ${before} → ${now}`,
  },
  find: { any: "Find by name", place: "Find a city, airport or node", node: "Name of a node", show: "Show", nothing: "Nothing found", airport: (code, city, area) => `${code}: ${city}, ${area}`, city: (name, area) => `${name}, ${area}` },
  paste: {
    title: "Paste a list", label: "Links and coordinates, CSV or GML", sample: "BBN RAND 50\nnode BBN 42.36 -71.06", example: "ARPANET, 1971",
    capacity: "Capacity of every link without one", near: "One place for nodes within", create: "Create", replace: "Replace the model",
    count: (n, one) => count(n, one), unplaced: n => `${count(n, "node")} without coordinates`,
    need: "Paste a list of links.", needCapacity: "Enter a capacity above zero.", needNear: "Enter a distance in km.",
  },
  start: { title: "New model", steps: "Generate in steps", draw: "Draw on the map", drawTip: "Find a city or click the map, and drag between two places to connect them.", help: "Open Help" },
  place: { title: "New place", name: "Name", rename: "Rename", nodes: "Nodes, separated by commas", go: "Add place", open: "Open" },
  node: { place: "Place", none: "No place", add: "Add node" },
  link: { title: "New link", from: "From", to: "To", capacity: "Capacity", delay: "Delay", go: "Add link", needNodes: name => `${name} has no nodes.`, to_: "Add a link to", choose: "Choose a node", between: (a, b) => `${a} – ${b}`, total: "Total capacity" },
  cable: {
    link: "Link", cable: "Cable", go: "Add cable", length: "Length", straight: "Length, straight line", route: "Route", none: "No cable", several: "Several cables",
    take: n => `Use for ${count(n, "link")} between these places`, through: names => `Through ${names}`, by: (way, length, unit) => `${way}, ${length} ${unit}`, about: (way, length, unit) => `${way}, about ${length} ${unit}`,
    unknown: way => `${way}, length not known`, shares: (way, names) => `${way}, shares ${names} with the first`, cables: n => count(n, "cable"),
    move: (node, place) => `Move ${node} to ${place}`, routes: "New routes", moveGo: "Move",
  },
  copy: {
    delete: name => `Delete ${name}`, rename: (from, to) => `Rename ${from} to ${to}`, changeField: field => `Change ${field.toLowerCase()}`, changeCount: name => `Change copies of ${name}`,
    addNode: name => `Add node ${name}`, addLink: ends => `Add link ${ends}`,
    all: (n, reach) => [`All ${n} copies`, reach].filter(Boolean).join(" · "), only: (name, reach) => [`Only ${name}`, reach].filter(Boolean).join(" · "), keeps: names => `Not changed: ${names}, set separately`,
    apart: name => `Later changes to the other copies will not reach ${name}.`, separate: "Make separate", every: (name, n) => `every ${name} (${n})`,
    pattern: "Connect", each: n => `Each with each (${count(n, "link")})`, pairs: n => `Same numbers (${count(n, "link")})`,
    title: name => `Copy ${name}`, go: "Copy", where: "To", hint: "City or empty place", template: "Blueprint name", help: "Links to other places are not copied.",
    renamed: (from, to) => `${from} becomes ${to}.`, stars: lines => `A name with * may select other nodes: check line ${lines}.`,
    needPlace: "Choose a city or an empty place.", occupied: name => `${name} already has nodes.`, obstacle: "This place cannot be copied here, but a blueprint in the text can.",
  },
  as: { title: "AS", name: asn => `AS ${asn}`, none: "No AS", several: "Several", add: "New AS", number: "AS number", need: "Enter a whole number from 1 to 4294967295.", assign: "Assign nodes", done: "Done", hint: asn => `Click a node or place to put it in AS ${asn}.` },
  outline: {
    censusUnavailable: "To build a map from Census data, run pip install 'netlab[geography]' in NetLab's Python environment, then choose Census again.",
    title: "Outline", recipe: "Generation", compare: "Compare", metrics: "Metrics", network: "Network", domains: "Routing", demands: "Traffic", failures: "Failures", questions: "Questions", components: "Equipment", units: "Units", vars: "Variables", blueprints: "Blueprints",
    rules: "Rules", maintenance: "Planned work", campaigns: "Campaigns", health: "Health policies", more: "More", less: "Less", add: name => `Add to ${name}`, all: "Between every pair of nodes", one: "Between two nodes",
    runs: n => count(n, "run"), noAdmission: "no admission", counted: { places: "Places", nodes: "Nodes", links: "Links", cables: "Cables" },
    tips: {
      recipe: "Steps that make the network, from the first to the last.", network: "What the model has now.", domains: "How nodes choose paths and admit traffic.", demands: "Who sends how much to whom.", failures: "What can fail and how often.", questions: "What NetLab computes.", compare: "Values that differ between the runs.", metrics: "What the results show for every variant.",
      components: "Routers and optics with their price and power.", units: "The units of all rates, lengths and times.", vars: "Values that the file uses in several places as `$name`.", blueprints: "Groups of nodes and links that several places share.", rules: "Values for many objects at once.",
      maintenance: "Work that takes parts of the network out of service.", campaigns: "Software changes that reach nodes in stages.", health: "When a group of nodes or links counts as unhealthy.",
    },
  },
  run: {
    label: frameText.run.start, save: "Save and run", saved: name => `${name} is saved`, tip: "Saves the model and runs it.", ask: "Add a question to run the model.", mend: "Correct the errors to run the model.", changed: names => `Stopped, because ${names} changed after the model was checked.`,
    queued: "Run after check", queue: "Runs the model after the check.", cancelQueue: "Press again to cancel the run after this check.",
    options: "Run options", questions: "Questions", some: (n, all) => `Runs ${n} of ${count(all, "question")}.`, solve: "Time limit of one run", build: "Time limit to build the network", seconds: "s", most: n => `At most ${n}`, needLimit: n => `Enter a time up to ${n} s.`, needQuestion: "Choose a question.",
    keep: "Keep in the results", loads: "Load of every link", delivery: "Delivered traffic over time", recovery: "Recovery steps",
    timeLoads: "Load of every link over time", keepTip: "For large networks and long runs, delivery and recovery readings can make the record larger.",
  },
  inputs: {
    menu: "Libraries and results…", title: "Libraries and results", libraries: "Libraries", results: "Results", none: "There is no other model in this folder.",
    openFolder: "Open the project folder with netlab ui to choose libraries and external results.",
    tips: { libraries: "Files with blueprints and equipment that this model uses.", results: "Files with forwarding tables that this model uses." },
    with: names => `With ${names}`, gone: name => `${name} is not in the folder of this model.`,
  },
  settings: { standard: "default", idle: "Steps not used", every: "All", none: "None", values: "Values", runs: "Runs", baseline: "Compare with", empty: "This model has no settings yet.", attribute: name => `${name} (attribute)` },
  times: {
    title: "Times for the simulation", open: "Times…", examples: "Values without a note are examples.", stated: expression => expression ? `From the model: ${expression}` : "From the model", entered: "Entered here", has: value => value === true ? "on" : value === false ? "off" : value, changed: had => `Entered here, ${had} in the model`,
    replaces: (expression, runs) => `Entered here in place of ${expression}${runs > 1 ? ` for all ${runs} runs of the study` : ""}`, fixed: file => file ? `From ${file}, to change there` : "From the model, to change in YAML",
    switchover: "Tunnel heads do not switch over by themselves in a simulation, so this is turned off in the model.", notice: "Failure detection", compute: "SPF delay", decide: "BGP decision process", period: "Controller period", apply: "Controller delay", install: "FIB update",
    follow: "Simulated time", repair: "Local repair", on: "on", off: "off", missing: n => `Link delay, ${count(n, "link")} without it`, own: (n, one) => `${count(n, one)} with another value`, go: "Use", preview: "Changes to the model",
    admission: "Traffic that does not fit is dropped at the full link, so answers without time can change.", need: (label, above) => `${label}: enter a number${above ? " above zero" : " of zero or more"}.`,
  },
  warnings: { title: "To check", count: n => `To check: ${n}`, tip: "Settings that NetLab takes but that look like a slip.", show: "Show", position: (line, column) => `Line ${line}, column ${column}` },
  changes: {
    title: "Changes", tip: "What differs from the saved file.", none: "The model is the same.", fresh: "The saved file does not have this variant.", more: n => `and ${n.toLocaleString("en-US")} more`, unset: "not set",
    said: { added: "added", removed: "deleted" }, from: (before, after) => `${before} → ${after}`,
    kinds: { units: "Units", physical: "Cable or place", nodes: "Node", links: "Link", components: "Equipment", domains: "Routing", demands: "Traffic", failures: "Failure", questions: "Question", campaigns: "Campaign", maintenance: "Planned work", health: "Health policy" },
  },
  optics: {
    prices: "Price and power", hint: "Change copies the optics to Equipment, where you can edit their price and power.",
    change: "Change", changePart: name => `Change ${name}`,
    from: variant => `The links inside the PoPs of ${variant} have these optics.`, noneIn: variant => `${variant} has no optics inside a PoP.`,
    checked: (done, total) => `Variants checked: ${done} of ${total}.`,
    inVariant: (variant, names) => `In ${variant}: ${names}`, otherVariants: "Other variants",
  },
  record: {
    deleted: name => `${name} deleted.`, undoDeletion: "Undo deletion", alsoChanged: "Also changed: ",
    referenced: n => n ? `Delete, referenced by ${count(n, "record")}` : "Delete",
    unset: "Not set", yes: "Yes", no: "No", standard: value => `Default: ${value}`, default: "Default", add: "+ Add a field", find: "Find a field", reset: "Remove this value", yaml: "Show in YAML", duplicate: "Duplicate", remove: "Delete",
    more: name => `More for ${name}`, actions: "Actions", value: "Value", unit: "Unit", step: n => `Step ${n}`, earlier: "Earlier", later: "Later", choose: "Choose a file", perMega: rate => `${rate} per MW`, mixed: "Different", all: "All", some: (n, all) => `${n} of ${all}`, role: "Role", platform: "Platform", optic: "Optic", designed: names => names.length ? `${names.join?.(", ") ?? names} (design)` : "As designed", noneHere: "None in this run", everyDc: "Power of every data centre", eachDc: "One by one", rule: n => `Rule ${n}`, needNumber: "Enter a number.", needValue: "Enter a value.", needWhole: "Enter a whole number.", units: { W: "W", percent: "%" },
    asks: { placement: "Lost traffic", max_scale: "Traffic growth limit", max_flow: "Maximum flow", loss_over_time: "Loss during recovery" },
    askTips: {
      placement: "Places the traffic in every case and shows what is lost.", max_scale: "Finds how many times the traffic can grow.", max_flow: "The most traffic that can go between two groups of nodes, whatever the demands are.", loss_over_time: "Simulates failures, detection and recovery in time.",
    },
    choices: { shortest_paths: "Shortest paths", open_r: "Open/R", bgp: "BGP", centralized_te: "Centralized TE", distributed_te: "Distributed TE", wcmp_controller: "WCMP controller", drop: "Drop traffic", random_hose: "Random hose", ecmp: "ECMP", even: "Equally over the PoPs", single_router: "One router", clos_l16_s4: "Clos: 16 leaf, 4 spine", dragonfly_a3_h2_g7: "Dragonfly: 7 groups of 3", dragonfly_custom_g4: "Dragonfly: 4 groups of 4", per_group: "One for each group", group_pairwise: "Each pair of groups" },
  },
  vary: {
    vary: "Vary between runs", stop: "Stop varying", end: "Stop comparing", title: name => `Vary: ${name}`, between: "Between", named: "New named variants", list: "New list of values", options: "Names of the variants, separated by commas", values: "Values, separated by commas", go: "Vary",
    needTwo: "Enter at least two different ones, separated by commas.", seeds: "Random seeds", noSeed: "Nothing in this model takes a random seed.", field: "Vary a field", add: "Add a variant", name: "Name of the variant", like: "Start with the values of",
    baseline: "Baseline", baselineTip: "The other variants are compared with this one.", none: "None", show: "Show this variant", variants: n => count(n, "variant"),
  },
  metricChoice: {
    title: metric => `Choose a question for ${metric}`, question: "Study question", add: "Apply question and add metric", apply: "Apply binding",
    all: "Use suggested metrics", repair: metric => `Repair binding for ${metric}`,
    defaults: "Study compares its default readings until you choose metrics.", visible: "Metrics and bindings available in the displayed variant.",
    unavailable: "No study question fits this metric and the selected metrics in the displayed variant.",
  },
  metrics: {
    bac: ["Available bandwidth", "The part of the cases in which the network delivers at least each share of the traffic."], draw_losses: ["Loss probability and lost traffic", "How often random cases lose traffic, and how much."], alpha_star: ["Traffic growth limit", "How many times the traffic can grow in the network without failures."],
    cost_power: ["Cost and power", "Price and power of the equipment for each unit of delivered traffic."], latency_stretch: ["Path stretch", "Length of the paths compared with the shortest ones."], delivered: ["Delivered traffic", "Traffic that is delivered without failures."], time_metrics: ["Loss over time", "Largest and average loss during recovery."],
    campaigns: ["Software campaigns", "How the campaigns end."], maintenance: ["Planned work", "How long planned work takes and waits."], health: ["Health of groups", "How often groups break their policy."], finish_by: ["Work done in time", "The part of the runs in which the work ends before the deadline."],
  },
  study: {
    bw_levels: ["Availability levels", "For each level, the traffic that is delivered in at least this part of the cases."], reliable_bw_level: ["Level for reliable cost", "Cost and power are also divided by the traffic that is delivered in this part of the cases."],
    placement: ["Question with failures", "The question whose cases the metrics use."], failure_study: ["Failures", "The failures of this question that the metrics use."], max_scale: ["Question on growth", "The question that finds the growth limit."], max_scale_study: ["Failures of the growth question"], loss_over_time: ["Question over time", "The simulated question."], time_study: ["Failures over time"],
    shared_through: ["Same up to step", "NetLab checks that the variants do not differ up to this step."], campaign: ["Campaign"], campaign_field: ["Field of the campaign"], maintenance_plan: ["Maintenance plan"], health_policy: ["Health policy"], claims: ["Claims to test", "Statements to test on the paired runs."], family: ["Claims tested together"], significance: ["Significance level", "The chance of a false claim that you accept."],
  },
  /** The name of a field that NetLab does not describe. */
  words: name => { const said = String(name).replace(/^attrs\./, "").replaceAll("_", " "); return said[0].toUpperCase() + said.slice(1); },
  fail: {
    nothing: "Nothing fails", what: "What fails", which: "Which of them", many: "How many at once", kinds: { links: "Links", nodes: "Nodes", physical: "Cables and places", domains: "Domains" }, all: "Any", named: "Names", condition: "Condition", choose: now => now ? `Choose a value to replace ${now}.` : "Choose a value to add a condition.", by: name => `By ${text.words(name).toLowerCase()}`,
    pieces: "Cable sections", wholes: "Whole links", wires: "Single wires", unit: "Links fail", wire: "Wire by wire", bundle: "Whole", chance: "Chance of each", equal: "The same", weight: name => `By ${text.words(name).toLowerCase()}`,
    count: n => count(n, "kind"), times: (n, what) => `${n} × ${what}`, together: what => `all ${what} together`, chanceOf: percent => `each with chance ${percent}%`, uptime: "by uptime and repair time", where: name => `condition on ${name}`,
    any: { link: "Any one link", node: "Any one node", cable: "Any one cable", place: "Any one place", mix: "Mix of kinds" }, share: "Share", add: "Add a kind of failure", remove: "Delete this kind",
    needMany: "Enter a whole number above zero, or all.", needShare: "Enter zero or more.",
    about: {
      inter_metro_corridor: "Links between metros along the corridors.", intra_metro: "Links between the PoPs of one metro.", dc_to_pop: "Links from a data centre to the PoPs of its metro.", fabric: "Links between the routers inside a PoP.",
      segment: "Sections of road between two junctions, with the cables of every corridor along them.", access: "The road from a city to its nearest junction.", metro_cable: "Cables inside a metro.",
      port: "Router ports.", lh_port: "Ports of links between metros.", card: "Line cards with their ports.",
    },
    tips: { what: "One case takes elements from these.", named: "Only these can fail, and of them only those with the values above.", condition: "Only elements with these values can fail, such as `attrs.kind: conduit`.", many: "The number of elements that fail together in one case.", unit: "A design with several routers splits a link between two sites into wires, and one wire then takes less capacity with it than the whole link.", chance: "With length, a longer element fails more often.", share: "How often this kind happens compared with the others." },
  },
  mixed: (name, lines) => `Line ${lines}: a pattern selects ${name} together with others, so change it first.`,
};
