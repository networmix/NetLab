// The words of the model page.
const count = (n, one) => `${Number(n).toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
const list = names => new Intl.ListFormat("en").format(names);

export const text = {
  tooLarge: "This file is too large for the editor.", list, more: n => `and ${n} more`,
  cancel: "Cancel", close: "Close", add: "Add", change: "Change", needNumber: "Enter a number above zero.", needName: "Enter a name.",
  taken: name => `${name} already exists.`, moved: "The text has changed, so choose again.", copies: "Copies",
  actions: { undo: "Undo", redo: "Redo", save: "Save" },
  save: { title: "Save the model", name: "File name", first: "model.yaml", form: "End the name with .yaml.", folder: "Open a project folder to save the model." },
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
  mixed: (name, lines) => `Line ${lines}: a pattern selects ${name} together with others, so change it first.`,
};
