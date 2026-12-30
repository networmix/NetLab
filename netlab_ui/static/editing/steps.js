// The steps that generate a network, in their usual order, and their parameters. NetLab-TopoGen has no description of
// them for a program, so a test runs every step with the parameters of this list.
const field = (name, label, types, { unit = null, standard = null, needed = false, common = false, about = "", allowed = [], when = null, inner = null, named = null, comma = true } = {}) =>
  ({ name, label, types: [types].flat(), unit, standard, needed, common: common || needed, about, allowed, when, inner, named, comma, fields: new Map() });
const shown = { common: true }, needed = { needed: true };
const near = "Closer pairs get the traffic that they would have at this distance.";

export const steps = [
  { name: "geography", label: "Map from a file", group: "Map", about: "Reads metros, roads and corridors from a map file in this folder.", note: "file",
    fields: [field("file", "File", "file", { ...needed, about: "A map that was saved from another model." })] },
  { name: "geography_from_census", label: "Map from Census data", group: "Map", about: "Makes a map of the largest cities of the United States and the highways between them.",
    fields: [
      field("uac_polygons", "Urban areas", "file", { ...needed, named: /uac.*\.zip$/i, about: "The archive tl_2020_us_uac20.zip of the US Census Bureau." }),
      field("tiger_roads", "Primary roads", "file", { ...needed, named: /roads.*\.zip$/i, about: "The archive tl_2024_us_primaryroads.zip of the US Census Bureau." }),
      field("conus_boundary", "State boundaries", "file", { ...needed, named: /state.*\.zip$/i, about: "The archive cb_2024_us_state_500k.zip of the US Census Bureau." }),
      field("settings", "Settings", "record", { ...shown, inner: [
        field("clustering", "Cities", "record", { ...shown, inner: [
          field("metro_clusters", "Number of cities", "integer", { standard: 30, ...shown, about: "The urban areas with the most land." }), field("override_metro_clusters", "Always these cities", "texts", { ...shown, about: "One name on a line, such as `Jackson, MS`." }),
          field("exclude_metro_clusters", "Never these cities", "texts", { ...shown, about: "One name on a line, such as `McAllen, TX`. Every city that a name fits is left out, and the next largest take their places." }),
          field("max_uac_radius", "Largest radius of a city", "number", { unit: "length" }), field("coordinate_precision", "Coordinate digits", "integer", { standard: 1 }), field("area_precision", "Radius digits", "integer", { standard: 2 })] }),
        field("corridors", "Corridors", "record", { ...shown, inner: [
          field("k_nearest", "Nearest cities to connect", "integer", { standard: 3, ...shown, about: "Each city proposes a corridor to this many of its nearest cities." }), field("k_paths", "Routes for each pair", "integer", { standard: 1, ...shown, about: "The shortest roads between two cities." }),
          field("max_edge", "Longest straight distance", "number", { unit: "length" }), field("max_corridor_distance", "Longest road distance", "number", { unit: "length" }),
          field("max_joined_length", "Join road segments up to", "number", { unit: "length", about: "Joining changes how often a corridor is cut when failures count segments." })] }),
        field("highway_processing", "Roads", "record", { inner: [field("snap_precision", "Grid for road points", "number", { unit: "length", ...shown, about: "Road points at the same point of the grid become one." }), field("highway_classes", "Road classes", "texts", { ...shown, about: "One code of the Census Bureau on a line, such as `S1100`.", comma: false })] }),
        field("validation", "Checks", "record", { inner: [field("max_metro_highway_distance", "Longest way, city to road", "number", { unit: "length", ...shown }), field("max_degree_threshold", "Most roads at one point", "integer", { standard: 1000 }), field("high_degree_warning", "Roads at one point, warning", "integer", { standard: 20, about: "The log of the build warns when a point has more roads." })] }),
        field("projection", "Projection", "record", { inner: [field("target_crs", "Coordinate system", "text", { standard: "EPSG:5070", ...shown, about: "The map projection in which distances are measured." })] })] })] },
  { name: "sites", label: "Sites", group: "Sites", about: "Places PoPs in every metro and a data centre in the chosen ones.", start: { pops: 1, dc_at: [] },
    fields: [field("pops", "PoPs in each metro", "integer", needed), field("dc_at", "Metros with a data centre", "metros", needed)] },
  { name: "site_links", label: "Site links", group: "Sites", about: "Connects sites inside a metro and metros along the corridors.", start: { intra_metro: 800, dc_to_pop: 800, inter_metro_corridor: 800 },
    fields: [field("intra_metro", "PoP to PoP in a metro", "number", { ...needed, unit: "rate" }), field("dc_to_pop", "Data centre to PoP", "number", { ...needed, unit: "rate" }), field("inter_metro_corridor", "Metro to metro", "number", { ...needed, unit: "rate" })] },
  { name: "traffic", label: "Traffic matrix", group: "Traffic", about: "Makes demands between the data centres from their power.", note: "model", start: { model: "random_hose", seed: 1, dc_power: "each: 100000000", rate_per_power: 0.0002 },
    fields: [
      field("file", "Matrix from a file", "file", { about: "Takes the demands of a saved model in place of the other fields." }),
      field("model", "Model", "enum", { ...needed, allowed: ["uniform", "gravity", "random_hose"], about: "How the traffic of a data centre is divided among the others." }),
      field("dc_power", "Power of data centres", "power", { ...needed, about: "The traffic in and out of a data centre grows with its electric power." }),
      field("rate_per_power", "Traffic for each MW", "per_mega", { ...needed, unit: "rate" }), field("seed", "Random seed", "integer", needed),
      field("random_hose", "Random hose", "record", { when: { model: ["random_hose"] }, ...shown, inner: [
        field("tilt_exponent", "Tilt", "number", { standard: 0, ...shown, about: "With 0 the pairs are only random, and larger values give more traffic to close pairs." }),
        field("beta", "Distance exponent", "number", { standard: 1, ...shown, about: "With 1, twice the distance counts twice as much." }),
        field("min_distance", "Shortest distance", "number", { unit: "length", ...shown, about: near }), field("carve_top_k", "Largest pairs to keep", "integer", { ...shown, about: "The other pairs of a data centre get no traffic." }),
        field("exclude_same_metro", "No traffic inside a metro", "flag", { standard: false })] }),
      field("gravity", "Gravity", "record", { when: { model: ["gravity"] }, ...shown, inner: [
        field("alpha", "Power exponent", "number", { standard: 1, ...shown, about: "How strongly traffic grows with the power of the two data centres." }), field("beta", "Distance exponent", "number", { standard: 1, ...shown, about: "How fast traffic falls with distance." }),
        field("min_distance", "Shortest distance", "number", { unit: "length", ...shown, about: near }), field("max_partners_per_dc", "Most partners of a data centre", "integer", shown),
        field("jitter_stddev", "Random variation", "number", { standard: 0, about: "The deviation of a random factor on every pair." }), field("exclude_same_metro", "No traffic inside a metro", "flag", { standard: false })] }),
      field("rounding", "Round rates to", "number", { unit: "rate", ...shown, when: { model: ["gravity", "random_hose"] }, about: "Every rate becomes a multiple of this." }),
      field("rounding_policy", "Rounding", "enum", { allowed: ["nearest", "ceil", "floor"], standard: "nearest", when: { model: ["gravity", "random_hose"] } }),
      field("matrix", "Name of the matrix", "text", { standard: "default", about: "The demands stand in Traffic under this name." }), field("priority_ratios", "Shares by priority", "map", { about: "The part of the traffic in each priority, such as `{'0': 0.3, '1': 0.7}`." }),
      field("samples", "Number of matrices", "integer", { standard: 1, when: { model: ["random_hose"] } }), field("pair_sets", "One set for each pair", "flag", { standard: false }),
      field("target_crs", "Coordinate system", "text", { about: "The map projection in which distances are measured." }), field("coordinate_precision", "Coordinate digits", "integer")] },
  { name: "sizing", label: "Capacity from traffic", group: "Capacity", about: "Sets the capacity of the site links so that they carry the traffic with some headroom.",
    fields: [
      field("matrix", "Traffic matrix", "matrix", { standard: "default", ...shown, about: "The set of demands to size for." }), field("headroom", "Headroom", "number", { standard: 1.3, ...shown, about: "A corridor gets its load times this." }),
      field("quantum", "Round up to", "number", { unit: "rate", ...shown, about: "Every capacity becomes a multiple of this." }),
      field("split_over_pops", "Traffic over PoPs in a metro", "enum", { allowed: ["ecmp", "even"], ...shown, about: "Routers with ECMP divide it over all shortest paths, and a controller can use every PoP." }),
      field("dc_to_pop_factor", "Data centre links, ratio to corridors", "number", { standard: 1.2, ...shown }), field("intra_metro_factor", "PoP links, ratio to corridors", "number", { standard: 0.8, ...shown }),
      field("keep_base", "Never below the starting capacity", "flag", { standard: true, ...shown })] },
  { name: "augment", label: "Raise chosen links", group: "Capacity", about: "Multiplies the capacity of the links that match a condition.", start: { links: [{ match: { "attrs.kind": "inter_metro_corridor" }, factor: 1.2 }] },
    fields: [field("links", "Links", "map", needed)] },
  { name: "wiring", label: "Design inside sites", group: "Site design", about: "Replaces every site by its routers and splits each site link into wires.", note: "pop",
    fields: [
      field("pop", "Design of PoPs", "design", { standard: "single_router", ...shown, about: "One of NetLab's designs or a blueprint of the model." }), field("at", "Only in these metros", "metros", { ...shown, about: "PoPs of other metros keep one router." }),
      field("wire_capacity", "Capacity of one wire", "number", { unit: "rate", ...shown, about: "Gives all designs the same wires." })] },
  { name: "equipment", label: "Platforms and optics", group: "Site design", about: "Assigns equipment with its cost and power to routers and links.",
    fields: [
      field("platforms", "Router platforms", "roles", { ...shown, about: "The platform of each router role." }), field("optics", "Optics between sites", "pairs", { ...shown, about: "By the role of the router at this end and at the other end." }),
      field("fabric_optics", "Optics inside a PoP", "inside", { standard: "as designed", ...shown, about: "Takes the place of the optics that the design of the PoP brings." }), field("unused_names", "Roles missing from a design", "enum", { allowed: ["refuse", "allow"], standard: "refuse", ...shown, about: "Allow lets one table serve several designs." })] },
  { name: "ports", label: "Ports and line cards", group: "Site design", about: "Checks that every router has enough ports and places them on line cards.",
    fields: [field("port_size", "Capacity of one port", "number", { unit: "rate", standard: 800, ...shown }), field("ports_per_card", "Ports on a card", "cards", { ...shown, about: "A failure of a card takes all its ports." }), field("unused_names", "Cards missing from a design", "enum", { allowed: ["refuse", "allow"], standard: "refuse" })] },
  { name: "add", label: "Other parts of the model", group: "Other", about: "Adds demands, failures, questions or other parts from a file.", note: "file", fields: [field("file", "File", "file", needed)] },
];
export const designs = ["single_router", "clos_l16_s4", "dragonfly_a3_h2_g7", "dragonfly_custom_g4"];

/** The name of the step at an entry of a recipe, and its description. A step that is not in the list has no fields. */
export function stepOf(entry) {
  const [name] = Object.keys(entry ?? {});
  return steps.find(one => one.name === name) ?? { name, label: String(name), about: "", fields: [] };
}

/** The entries of a recipe that are steps by themselves: [entry, its number]. The others hold parts of the model that a person added. */
export const stepsOf = recipe => (Array.isArray(recipe) ? recipe : []).map((one, i) => [one, i]).filter(([one]) => one && (!("add" in one) || one.add?.file));

/** The fields that go together with the values that a step has. */
export function fieldsFor(spec, value) {
  if (spec.name === "traffic" && value.file) return spec.fields.filter(one => one.name === "file");
  return spec.fields.filter(({ when }) => !when || Object.entries(when).every(([name, all]) => all.includes(value[name]) || String(value[name]).startsWith("$")));
}

/** What the network has that a step can name: metros, data centres, roles of routers, and pairs of roles inside and between sites. */
export function sitesOf(view) {
  const roles = new Map(view.nodes.map(one => [one.id, one.role])), site = id => id.slice(0, id.lastIndexOf("/")), pairs = new Set();
  for (const { a, b } of view.links) if (site(a) !== site(b) && roles.get(a) && roles.get(b)) {
    pairs.add(`${roles.get(a)}->${roles.get(b)}`);
    pairs.add(`${roles.get(b)}->${roles.get(a)}`);
  }
  return {
    metros: view.places.filter(one => one.kind === "metro").map(one => one.id), dcs: view.nodes.filter(one => one.role === "dc").map(one => one.id),
    roles: [...new Set(roles.values())].filter(one => one && one !== "dc"), pairs: [...pairs], inside: Object.keys(view.fabric.pairs),
  };
}
