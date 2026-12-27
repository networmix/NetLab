// The words of the model page.
const count = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
const list = names => new Intl.ListFormat("en").format(names);

export const text = {
  tooLarge: "This file is too large for the editor.", list, more: n => `and ${n} more`,
  cancel: "Cancel", close: "Close", add: "Add", change: "Change", needNumber: "Enter a number above zero.", needName: "Enter a name.",
  taken: name => `${name} already exists.`, moved: "The text has changed, so choose again.", copies: "Copies",
  actions: { undo: "Undo", redo: "Redo", save: "Save" },
  save: { title: "Save the model", copy: "Save a copy", name: "File name", first: "model.yaml", form: "End the name with .yaml.", folder: "Open a project folder to save the model." },
  bar: { source: "YAML", map: "Map", diagram: "Diagram", variant: "Variant" },
  status: { nodes: n => count(n, "node"), links: n => count(n, "link"), check: "Checking", errors: n => count(n, "error"), line: n => `Line ${n}` },
  find: { place: "Find a city, airport or node", node: "Name of a node", show: "Show", nothing: "Nothing found", airport: (code, city, area) => `${code}: ${city}, ${area}`, city: (name, area) => `${name}, ${area}` },
  paste: {
    title: "Paste a list", label: "Links and coordinates, CSV or GML", sample: "BBN RAND 50\nnode BBN 42.36 -71.06", example: "ARPANET, 1971",
    capacity: "Capacity of every link without one", near: "One place for nodes within", create: "Create", replace: "Replace the model",
    count: (n, one) => count(n, one), unplaced: n => `${count(n, "node")} without coordinates`,
    need: "Paste a list of links.", needCapacity: "Enter a capacity above zero.", needNear: "Enter a distance in km.",
  },
  place: { title: "New place", name: "Name", nodes: "Nodes, separated by commas", go: "Add place", open: "Open" },
  node: { place: "Place", none: "No place" },
  link: { title: "New link", from: "From", to: "To", capacity: "Capacity", delay: "Delay", go: "Add link", needNodes: name => `${name} has no nodes.`, to_: "Add a link to", choose: "Choose a node", between: (a, b) => `${a} – ${b}`, total: "Total capacity" },
  cable: {
    link: "Link", cable: "Cable", go: "Add cable", length: "Length", straight: "Length, straight line", route: "Route", none: "No cable", several: "Several cables",
    take: n => `Use for ${count(n, "link")} between these places`, through: names => `Through ${names}`, by: (way, length, unit) => `${way}, ${length} ${unit}`,
    move: (node, place) => `Move ${node} to ${place}`, routes: "New routes", moveGo: "Move",
  },
  copy: {
    scope: "Change", all: n => `All ${n} copies`, only: name => `Only ${name}`, keeps: names => `Not changed: ${names}, set separately`,
    apart: name => `Later changes to the other copies will not reach ${name}.`, separate: "Make separate", every: (name, n) => `every ${name} (${n})`,
    pattern: "Connect", each: n => `Each with each (${count(n, "link")})`, pairs: n => `Same numbers (${count(n, "link")})`,
    title: name => `Copy ${name}`, go: "Copy", where: "To", hint: "City or empty place", template: "Blueprint name", help: "Links to other places are not copied.",
    renamed: (from, to) => `${from} becomes ${to}.`, stars: lines => `A name with * may select other nodes: check line ${lines}.`,
    needPlace: "Choose a city or an empty place.", occupied: name => `${name} already has nodes.`, obstacle: "This place cannot be copied here, but a blueprint in the text can.",
  },
  as: { title: "AS", name: asn => `AS ${asn}`, none: "No AS", several: "Several", add: "New AS", number: "AS number", need: "Enter a whole number from 1 to 4294967295." },
  outline: {
    title: "Outline", recipe: "Steps", network: "Network", domains: "Routing", demands: "Traffic", failures: "Failures", questions: "Questions", components: "Equipment", units: "Units", vars: "Variables", blueprints: "Blueprints",
    rules: "Rules", maintenance: "Planned work", campaigns: "Campaigns", health: "Health policies", more: "More", less: "Less", add: name => `Add to ${name}`, all: "Between every pair of nodes", one: "Between two nodes",
    counted: { places: "Places", nodes: "Nodes", links: "Links", cables: "Cables" },
    tips: {
      recipe: "What makes the network, one step after another.", network: "What the model has now.", domains: "How nodes choose paths and admit traffic.", demands: "Who sends how much to whom.", failures: "What can fail and how often.", questions: "What NetLab computes.",
      components: "Routers and optics with their price and power.", units: "The units of all rates, lengths and times.", vars: "Values that the file uses in several places as `$name`.", blueprints: "Groups of nodes and links that several places share.", rules: "Values for many objects at once.",
      maintenance: "Work that takes parts of the network out of service.", campaigns: "Software changes that reach nodes in stages.", health: "When a group of nodes or links counts as unhealthy.",
    },
  },
  run: {
    one: "Run", many: n => `Run ${n.toLocaleString("en-US")}`, save: "Save and run", tip: "Saves the model and runs it.", ask: "Add a question to run the model.", mend: "Correct the errors to run the model.",
  },
  record: {
    unset: "Not set", yes: "Yes", no: "No", standard: value => `Default: ${value}`, default: "Default", add: "+ Add a field", find: "Find a field", reset: "Remove this value", yaml: "Show in YAML", duplicate: "Duplicate", remove: "Delete",
    more: name => `More for ${name}`, value: "Value", unit: "Unit", step: n => `Step ${n}`, earlier: "Earlier", later: "Later", choose: "Choose a file", perMega: rate => `${rate} per MW`, mixed: "Different", everyDc: "Power of every data centre", eachDc: "One by one", rule: n => `Rule ${n}`, needNumber: "Enter a number.", needWhole: "Enter a whole number.", units: { W: "W", percent: "%" },
    asks: { placement: "Lost traffic", max_scale: "Traffic growth limit", max_flow: "Maximum flow", loss_over_time: "Loss during recovery" },
    askTips: {
      placement: "Places the traffic in every case and shows what is lost.", max_scale: "Finds how many times the traffic can grow.", max_flow: "The most traffic that can go between two groups of nodes, whatever the demands are.", loss_over_time: "Simulates failures, detection and recovery in time.",
    },
    choices: { shortest_paths: "Shortest paths", open_r: "Open/R", bgp: "BGP", centralized_te: "Centralized TE", distributed_te: "Distributed TE", wcmp_controller: "WCMP controller", drop: "Drop traffic", random_hose: "Random hose", by_metric: "By metric", even: "Evenly", single_router: "One router", clos_l16_s4: "Clos: 16 leaf, 4 spine", dragonfly_a3_h2_g7: "Dragonfly: 7 groups of 3", dragonfly_custom_g4: "Dragonfly: 4 groups of 4", per_group: "One for each group", group_pairwise: "Each pair of groups" },
  },
  fail: {
    what: "What fails", which: "Which of them", many: "How many at once", kinds: { links: "Links", nodes: "Nodes", physical: "Cables and places", domains: "Domains" }, all: "Any", named: "Names", condition: "Condition",
    any: { link: "Any one link", node: "Any one node", cable: "Any one cable", place: "Any one place", mix: "Mix of kinds" }, mix: "Mix of kinds", mode: n => `Kind ${n}`, share: "Share", add: "Add a kind of failure", remove: "Delete this kind",
    needMany: "Enter a whole number above zero, or all.", needShare: "Enter zero or more.",
    tips: { what: "One case takes elements from these.", condition: "Only elements with these values can fail, such as `attrs.kind: conduit`.", many: "The number of elements that fail together in one case.", share: "How often this kind happens compared with the others." },
  },
  mixed: (name, lines) => `Line ${lines}: a pattern selects ${name} together with others, so change it first.`,
};
