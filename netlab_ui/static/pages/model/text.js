// The words of the model page.
import { text as frameText } from "../../frame/text.js";

const count = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
/** Two sizes with as many digits as it takes to tell them apart. */
const sizes = (...all) => { const said = digits => all.map(n => `${(n / 1e6).toLocaleString("en-US", { maximumFractionDigits: digits })} MB`); return [2, 4].map(said).find(names => new Set(names).size === all.length) ?? said(6); };
const list = names => new Intl.ListFormat("en").format(names);

export const text = {
  badSelectionAddress: "The selection in this Model address has an invalid format.",
  badLevelAddress: "A Model address must give the kind and name of each level of the drawing.",
  large: {
    size: (size, most) => { const [has, limit] = sizes(size, most); return `${has}, limit ${limit}`; }, change: "A file over the limit is changed in another program.",
    again: "Check again",
  },
  list, more: n => `and ${n} more`,
  notListed: what => `${what} not listed`, notListedTip: "The model is too large to list all of its objects.",
  /** How many elements a selection takes. */
  elements: { nodes: n => count(n, "node"), links: n => count(n, "link"), physical: n => n === 1 ? "1 cable or place" : `${Number(n).toLocaleString("en-US")} cables and places`, domains: n => count(n, "domain"), demands: n => count(n, "demand") },
  use: "Use", cancel: "Cancel", restore: "Restore", lost: names => `Not taken: ${names}`, close: "Close", add: "Add", change: "Change", needNumber: "Enter a number above zero.", needYaml: "Write this number in the YAML, because the page would round it.", needName: "Enter a name.",
  taken: name => `${name} already exists.`, moved: "The text has changed, so choose again.", needZero: "Enter zero or a larger number.", needCount: "Enter a whole number above zero.", wait: "Wait until the network is checked.",
  held: { check: "Possible when the network on the page is checked.", field: "Possible when the open field is finished." }, copies: "Copies",
  actions: { undo: "Undo", redo: "Redo", save: "Save" },
  remove: { references: "Also changed", referencesTip: "These lines name what you are deleting." },
  save: { title: "Save the model", copy: "Save a copy", name: "File name", first: "model.yaml", form: "Enter a file name without folder separators.", folder: "Open a project folder to save the model." },
  bar: { source: "YAML", map: "Map", diagram: "Diagram", settings: "Settings", variant: "Variant" },
  census: {
    build: "Build the map", stop: "Stop", unbuilt: "Map not built", beforeTip: "This drawing is from before the change.", variant: name => `Map of ${name} not built`,
    running: ({ step, seconds }) => ["Building the map", ...step ? [`step ${step.index} of ${step.total}`] : [], `${Math.floor(seconds)} s`].join(", "),
    other: "Building another map", first: "Build the map first.",
  },
  status: {
    linksShown: (shown, total) => `${shown.toLocaleString("en-US")} of ${count(total, "link")} shown`,
    shown: { nodes: n => `${count(n, "node")} shown`, links: n => `${count(n, "link")} shown` },
    capacityChangeCount: (n, exact, coverage) => `Capacity changes: ${exact ? count(n, "link") : n ? `at least ${count(n, "link")}` : "–"} · ${coverage}`,
    drawingPending: "Checking this draft", drawingUnavailable: "Unavailable for this draft",
    nodes: n => count(n, "node"), links: n => count(n, "link"), check: seconds => `Checking, ${seconds} s`, previous: "Previous drawing", previousTip: "This drawing is from before the latest change.", variant: name => `Error in ${name}`, built: (n, all) => `Checked ${n} of ${count(all, "run")}`, after: name => `After: ${name}`, whole: "Show the whole network", beforeTip: "This drawing is from before the error.", errors: n => count(n, "error"), line: n => `Line ${n}`,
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
  link: { title: "New link", from: "From", to: "To", capacity: "Capacity", delay: "Delay", go: "Add link", needNodes: name => `Add a node to ${name} first.`, to_: "Add a link to", choose: "Choose a node", between: (a, b) => `${a} – ${b}`, total: "Total capacity" },
  cable: {
    link: "Link", cable: "Cable", go: "Add cable", length: "Length", straight: "Length, straight line", route: "Route", none: "No cable", several: "Several cables",
    take: n => `Use for ${count(n, "link")} between these places`, through: names => `Through ${names}`, by: (way, length, unit) => `${way}, ${length} ${unit}`, about: (way, length, unit) => `${way}, about ${length} ${unit}`,
    unknown: way => `${way}, length not known`, shares: (way, names) => `${way}, shares ${names} with the first`, cables: n => count(n, "cable"),
    move: (node, place) => `Move ${node} to ${place}`, routes: "New routes", moveGo: "Move",
  },
  copy: {
    delete: name => `Delete ${name}`, rename: (from, to) => `Rename ${from} to ${to}`, changeField: field => `Change ${field.toLowerCase()}`, changeCount: name => `Change copies of ${name}`,
    addNode: name => `Add node ${name}`, addLink: ends => `Add link ${ends}`,
    all: (n, reach) => [`All ${n} copies`, reach].filter(Boolean).join(" · "), only: (name, reach) => [`Only ${name}`, reach].filter(Boolean).join(" · "), keeps: names => `Not changed: ${names}`,
    apart: name => `Later changes to the other copies will not reach ${name}.`, keepsTip: "These copies have a value of their own.", separate: "Make separate", separated: "Made separate", every: (name, n) => `every ${name} (${n})`,
    pattern: "Connect", each: n => `Each with each (${count(n, "link")})`, pairs: n => `Same numbers (${count(n, "link")})`,
    title: name => `Copy ${name}`, go: "Copy", where: "To", hint: "City or empty place", template: "Blueprint name", help: "Links to other places are not copied.",
    renamed: (from, to) => `${from} → ${to}`, renamedTip: "Each node gets the name of its copy in front.", stars: (lines, n) => `Check line${n === 1 ? "" : "s"} ${lines}`, starsTip: "A name with `*` may select other nodes after the copy.",
    needPlace: "Choose a city or an empty place.", occupied: name => `${name} already has nodes.`, obstacle: "This place cannot be copied here, but a blueprint in the text can.",
  },
  as: { title: "AS", name: asn => `AS ${asn}`, none: "No AS", several: "Several", add: "New AS", number: "AS number", export: "eBGP export", exportTip: "With Own, a node announces to other AS only routes with an empty AS path.", accepted: "Allowas-in", acceptedTip: "How many times the AS number of the node may occur in an AS path that it accepts.", needAccepted: "Enter a whole number, 0 or more.", need: "Enter a whole number from 1 to 4294967295.", assign: "Assign nodes", done: "Done", hint: asn => `Click nodes or places on the map to put them in AS ${asn}.` },
  fact: {
    rule: ({ line, file, nodes, fact }) => `${line ? `The rule on line ${line}${file ? ` of ${file}` : ""}` : `A rule of ${file ?? "the recipe"}`} gives ${fact} to ${nodes}${file ? "" : " and to other nodes"}, so write ${fact} in the records of its nodes instead.`,
    record: ({ line, file, nodes, fact }) => file ? `${line ? `Line ${line} of ${file}` : file} gives ${fact} to ${nodes}, so change it in that file.` : `Line ${line} gives ${fact} to several nodes, so change it in the text.`,
  },
  outline: {
    censusUnavailable: "To build a map from Census data, run pip install 'netlab[geography]' in NetLab's Python environment, then choose Census again.",
    title: "Outline", recipe: "Generation", compare: "Compare", metrics: "Metrics", network: "Network", domains: "Routing", demands: "Traffic", failures: "Failures", questions: "Questions", components: "Equipment", units: "Units", vars: "Variables", blueprints: "Blueprints",
    rules: "Rules", maintenance: "Planned maintenance", campaigns: "Campaigns", health: "Health policies", more: "More", less: "Less", add: name => `Add to ${name}`, all: "Between every pair of nodes", one: "Between two nodes",
    runs: n => count(n, "run"), noAdmission: "no admission", counted: { places: "Places", nodes: "Nodes", links: "Links", cables: "Cables" },
    tips: {
      recipe: "Steps that make the network, from the first to the last.", network: "What the model has now.", domains: "How nodes choose paths and admit traffic.", demands: "Who sends how much to whom.", failures: "What can fail and how often.", questions: "What NetLab computes.", compare: "Values that differ between the runs.", metrics: "What the results show for every variant, with default readings until you choose some.",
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
    menu: "Libraries and results…", title: "Libraries and results", libraries: "Libraries", results: "Results", none: "No other models", noneTip: "Libraries and results are other models in the folder of this one.",
    openFolder: "No project folder", openFolderTip: "Open the folder of the model with `netlab ui` to choose libraries and results.",
    tips: { libraries: "Files with blueprints and equipment that this model uses.", results: "Files with forwarding tables that this model uses." },
    with: names => `With ${names}`, gone: name => `${name} is not in the folder of this model.`,
  },
  settings: { standard: "default", idle: "Steps not used", every: "All", none: "None", values: "Values", runs: "Runs", baseline: "Compare with", empty: "No settings", attribute: name => `${name} (attribute)` },
  times: {
    title: "Times for the simulation", open: "Times…", example: "Example", exampleTip: "An example for what the model does not state, so enter your own value.", stated: (expression, unsaved) => `${unsaved ? "From the draft" : "From the model"}${expression ? `: ${expression}` : ""}`, entered: "Entered here", has: value => value === true ? "on" : value === false ? "off" : value, draftTip: "The draft has changes that are not saved.", changed: (had, unsaved) => `Entered here, ${had} in the ${unsaved ? "draft" : "model"}`,
    replaces: (expression, runs) => `Replaces ${expression}${runs > 1 ? ` in ${runs} runs` : ""}`, fixed: file => `From ${file}`, fixedTip: file => file ? `Change it in ${file}.` : "Change it in YAML.",
    /** The settings behind the fields of the form. */
    fields: { notice: "detection_time", compute: "spf_delay", decide: "decision_delay", period: "controller_period", apply: "controller_delay", install: "fib_update_time", repair: "local_repair", follow: "horizon" },
    /** What a form changes besides its times, and why. */
    named: { switchover: "Tunnel head switchover", admission: "Admission", '["units","time"]': "Time unit", '["units","resolution"]': "Rate resolution", time_outputs: "Kept over time" },
    reasons: {
      switchover: "Tunnel heads do not switch over by themselves in a simulation.", admission: "Traffic that does not fit is dropped at the full link, so answers without time can change too.",
      '["units","time"]': "The times in the file have this unit.", '["units","resolution"]': "A simulation counts rates in steps of this size, and rounds capacity down and offered traffic up.", time_outputs: "The pages of a failure show these readings.",
    },
    newDomain: "Traffic needs a domain that routes it, so the model gets its first one.", unsaved: "The draft has this change, and it is not saved yet.", unknown: "Another rule or file can state the value before, so it is not shown.", withRouting: "NetLab asks for the routing beside it, which stays as it is.", sharing: "These questions get this time: ", other: "changed", more: n => `+ ${n} more`, count: (n, said) => said ? `${n} ${said}` : `${n} changes`, notice: "Failure detection", compute: "SPF delay", decide: "BGP decision process", period: "Controller period", apply: "Controller delay", install: "FIB update",
    follow: "Simulated time", repair: "Local repair", on: "on", off: "off", missing: n => `Link delay, ${count(n, "link")} without it`, own: (n, one) => `${count(n, one)} with another value`, from: (before, after) => `${before} → ${after}`.trim(), go: "Use", preview: "Changes to the draft",
    need: (label, above) => `${label}: enter a number${above ? " above zero" : " of zero or more"}.`,
  },
  warnings: { title: "To check", count: n => `To check: ${n}`, tip: "Settings that NetLab takes but that look like a slip.", show: "Show", position: (line, column) => `Line ${line}, column ${column}` },
  changes: {
    title: "Changes", tip: "What differs from the saved file.", none: "No changes", fresh: "Not in the saved file", freshTip: "The saved file does not have this variant.", more: n => `and ${n.toLocaleString("en-US")} more`, unset: "not set",
    said: { added: "added", removed: "deleted" }, from: (before, after) => `${before} → ${after}`,
    kinds: { units: "Units", physical: "Cable or place", nodes: "Node", links: "Link", components: "Equipment", domains: "Routing", demands: "Traffic", failures: "Failure", questions: "Question", campaigns: "Campaign", maintenance: "Planned maintenance", health: "Health policy" },
  },
  optics: {
    prices: "Price and power", hint: "Change copies the optics to Equipment, where you can edit their price and power.",
    change: "Change", changePart: name => `Change ${name}`,
    from: variant => `Shown for ${variant}`, fromTip: "The links inside the PoPs of this variant have these optics.", noneIn: variant => `None in ${variant}`, noneInTip: "This variant has no optics inside a PoP.",
    checked: (done, total) => `${done.toLocaleString("en-US")} of ${count(total, "variant")}`, checkedTip: "The optics of the other variants are added when NetLab has checked them.",
    inVariant: (variant, names) => `In ${variant}: ${names}`, otherVariants: "Other variants",
  },
  record: {
    deleted: name => `${name} deleted`, undoDeletion: "Undo deletion", alsoChanged: "Also changed: ",
    referenced: n => n ? `Delete, referenced by ${count(n, "record")}` : "Delete",
    unset: "Not set", yes: "Yes", no: "No", standard: value => `Default: ${value}`, default: "Default", add: "+ Add a field", find: "Find a field", reset: "Remove this value", yaml: "Show in YAML", duplicate: "Duplicate", remove: "Delete",
    more: name => `More for ${name}`, actions: "Actions", value: "Value", unit: "Unit", step: n => `Step ${n}`, earlier: "Earlier", later: "Later", choose: "Choose a file", perMega: rate => `${rate} per MW`, mixed: "Different", all: "All", some: (n, all) => `${n} of ${all}`, role: "Role", platform: "Platform", optic: "Optic", designed: names => names.length ? `${names.join?.(", ") ?? names} (design)` : "As designed", noneHere: "None in this run", everyDc: "Power of every data centre", eachDc: "One by one", rule: n => `Rule ${n}`, needNumber: "Enter a number.", needValue: "Enter a value.", needWhole: "Enter a whole number.", needNames: "Write one name on a line without quotes and brackets, or paste the whole list with both.", needCodes: "Write one code on a line, without commas.", units: { W: "W", percent: "%" },
    asks: { placement: "Lost traffic", max_scale: "Traffic growth limit", max_flow: "Maximum flow", loss_over_time: "Lost traffic over time" },
    askTips: {
      placement: "Places the traffic in every case and shows what is lost.", max_scale: "Finds how many times the traffic can grow.", max_flow: "The most traffic that can go between two groups of nodes, whatever the demands are.", loss_over_time: "Simulates failures, detection and recovery in time.",
    },
    choices: { shortest_paths: "Shortest paths", open_r: "Open/R", bgp: "BGP", centralized_te: "Centralized TE", distributed_te: "Distributed TE", wcmp_controller: "WCMP controller", drop: "Drop traffic", random_hose: "Random hose", ecmp: "ECMP", even: "Equally over the PoPs", single_router: "One router", clos_l16_s4: "Clos: 16 leaf, 4 spine", dragonfly_a3_h2_g7: "Dragonfly: 7 groups of 3", dragonfly_custom_g4: "Dragonfly: 4 groups of 4", per_group: "One for each group", group_pairwise: "Each pair of groups" },
  },
  vary: {
    vary: "Vary between runs", stop: "Stop varying", end: "Stop comparing", title: name => `Vary: ${name}`, between: "Between", named: "New named variants", list: "New list of values", options: "Variants, separated by commas", values: "Values, separated by commas", go: "Vary",
    needTwo: "Enter at least two different ones, separated by commas.", seeds: "Random seeds", noSeed: "Nothing in this model takes a random seed.", field: "Vary a field", add: "Add a variant", name: "Name of the variant", like: "Start with the values of",
    baseline: "Baseline", baselineTip: "The other variants are compared with this one.", none: "None", show: "Show this variant", variants: n => count(n, "variant"),
  },
  metricChoice: {
    title: metric => `Choose a question for ${metric}`, question: "Study question", add: "Apply question and add metric", apply: "Apply binding",
    all: "Use suggested metrics", repair: metric => `Repair binding for ${metric}`,
    unavailable: "No matching question: add one, or clear a metric.",
  },
  metrics: {
    bac: ["Available bandwidth", "The part of the cases in which the network delivers at least each share of the traffic."], draw_losses: ["Loss probability and lost traffic", "How often random cases lose traffic, and how much."], alpha_star: ["Traffic growth limit", "How many times the traffic can grow in the network without failures."],
    cost_power: ["Cost and power", "Price and power of the equipment for each unit of delivered traffic."], latency_stretch: ["Path stretch", "Length of the paths compared with the shortest ones."], delivered: ["Delivered traffic", "Traffic that is delivered without failures."], time_metrics: ["Loss over time", "Largest and average lost traffic during convergence."],
    campaigns: ["Software campaigns", "How the campaigns end."], maintenance: ["Planned maintenance", "How long planned maintenance takes and waits."], health: ["Health of groups", "How often groups break their policy."], finish_by: ["Maintenance done in time", "The part of the runs in which the maintenance ends before the deadline."],
  },
  study: {
    bw_levels: ["Availability levels", "For each level, the traffic that is delivered in at least this part of the cases."], reliable_bw_level: ["Level for reliable cost", "Cost and power are also divided by the traffic that is delivered in this part of the cases."],
    placement: ["Question with failures", "The question whose cases the metrics use."], failure_study: ["Failures", "The failures of this question that the metrics use."], max_scale: ["Question on growth", "The question that finds the growth limit."], max_scale_study: ["Failures of the growth question"], loss_over_time: ["Question over time", "The simulated question."], time_study: ["Failures over time"],
    shared_through: ["Same up to step", "NetLab checks that the variants do not differ up to this step."], campaign: ["Campaign"], campaign_field: ["Field of the campaign"], maintenance_plan: ["Maintenance plan"], health_policy: ["Health policy"], claims: ["Claims to test", "Statements to test on the paired runs."], family: ["Claims tested together"], significance: ["Significance level", "The chance of a false claim that you accept."],
  },
  /** The name of a field that NetLab does not describe. */
  words: name => { const said = String(name).replace(/^attrs\./, "").replaceAll("_", " "); return said[0].toUpperCase() + said.slice(1); },
  fail: {
    nothing: "Nothing fails", what: "What fails", which: "Which of them", many: "How many at once", kinds: { links: "Links", nodes: "Nodes", physical: "Cables and places", domains: "Domains" }, all: "Any", named: "Names", condition: "Condition", choose: "Choose a value", chooseTip: now => now ? `It takes the place of \`${now}\`.` : "It adds a condition to the names.", by: name => `By ${text.words(name).toLowerCase()}`,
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
