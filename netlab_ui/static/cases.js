import { matchesObject, missingReading, scopeName } from "./topology-objects.js";
import { caseFacts } from "./case-facts.js";
import { element, exactText, issueDetails } from "./dom.js";
import { missingSimulation, mountFocus, timeText } from "./focus.js";
import { recordKey } from "./project-evidence.js";
import { createSiteMap } from "./sites.js";
import {
  failedLinks, keyRef, lineName, linkName, mountTopology, objectIndex, objectKey, projectDrawing, refKey, shortLabel,
} from "./topology.js";

export function createCaseLayout(root) {
  root.classList.add("case-view");
  const rail = element("aside", { class: "case-rail", "aria-label": "Questions and cases" });
  const result = element("header", { class: "case-result" });
  const diagrams = element("div", { class: "case-diagrams" });
  const inspector = element("aside", { class: "case-inspector", "aria-label": "Case details" });
  const content = element("div", { class: "case-content" }, result,
    element("div", { class: "case-workbench" }, diagrams, inspector),
  );
  root.append(rail, content);
  return { rail, content, result, diagrams, inspector };
}


const effectLabel = { down: "Down", drop: "Drop", hard_drain: "Hard drain", soft_drain: "Soft drain" };

function neighborhood(payload) {
  return payload?.navigation.mode === "neighborhood";
}

const readingLabel = {
  not_requested: "Not requested",
  unavailable: "Unavailable",
  inapplicable: "Not applicable",
  refused: "Refused",
  unbounded: "Unbounded",
};

function presentReading(reading, observed, empty = "No entries recorded.") {
  if (reading.status === "observed") {
    return observed(reading.value) || element("p", { class: "case-muted" }, empty);
  }
  return element("p", { class: "case-muted" },
    readingLabel[reading.status], reading.reason ? ` · ${reading.reason}` : "",
  );
}

function canonical(value) {
  return JSON.stringify(value, (_key, item) => item && typeof item === "object" && !Array.isArray(item)
    ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]]))
    : item);
}

export function correspondingCase(cases, previous) {
  if (!previous?.ref || previous.causes_omitted) return null;
  const identity = ({ question, study, state, index }) => canonical([question, study, state, index]);
  const scope = identity(previous.ref);
  const candidates = cases.filter(({ ref }) => identity(ref) === scope);
  if (candidates.some(item => item.causes_omitted)) return null;
  const causes = canonical(previous.causes);
  const matches = candidates.filter(item => canonical(item.causes) === causes);
  return matches.length === 1 ? matches[0] : null;
}

function stateName(state) {
  return state.length ? state.map(([task, kind, target]) => {
    const name = typeof target === "object" ? Object.values(target).join(" → ") : target;
    return `${task} · ${kind} ${name}`;
  }).join(" · ") : "No maintenance";
}

const studyName = study => study == null ? "Default study" : `Study ${study}`;

// What failed in a listed case. The names come with the list; only the note on an empty one is written here.
function caseNames({ ref, names, causes_omitted: omitted = 0 }, limit = Infinity) {
  if (!names.length && !omitted) return ref.state.length ? "No additional failure" : "No failure";
  const more = Math.max(names.length - limit, 0) + omitted;
  return [names.slice(0, limit).join(", "), more ? `${more} more` : ""].filter(Boolean).join(" · ");
}

function caseName(item, limit) {
  return `Case ${item.ref.offset} · ${caseNames(item, limit)}`;
}

export function pageRange({ offset, total, items }) {
  return items.length ? `${offset + 1}–${offset + items.length} of ${total}` : `0 of ${total}`;
}

function captions(labels, limit) {
  const shortened = labels.map(label => shortLabel(label, limit));
  const counts = new Map();
  const positions = new Map();
  for (const caption of shortened) counts.set(caption, (counts.get(caption) ?? 0) + 1);
  return shortened.map(caption => {
    if (counts.get(caption) === 1) return caption;
    const position = (positions.get(caption) ?? 0) + 1;
    positions.set(caption, position);
    return `${caption} · ${position}`;
  });
}

function causeDirectionLabel([link, from, to]) {
  return `${linkName(link)} · ${from} → ${to}`;
}


function facts(entries) {
  return element("dl", { class: "case-facts" }, ...entries.flatMap(([label, amount]) =>
    [element("dt", {}, label), element("dd", { class: "value" }, amount)]));
}

function section(title, content) {
  return element("section", { class: "inspector-section" }, element("h3", {}, title), content);
}

function caseError(heading, detail, issues) {
  return element("section", { class: "case-diagnostic" },
    element("h1", { tabindex: "-1" }, heading), element("p", {}, detail), issueDetails(issues));
}

function demandFacts(row) {
  const losses = [["Lost to capacity", row.lost_capacity], ["Lost without a path", row.lost_path]]
    .filter(([, reading]) => reading?.status === "observed")
    .map(([label, reading]) => [label, exactText(reading.value)]);
  return facts([
    ["Offered", exactText(row.offered)],
    ["Delivered", exactText(row.delivered)],
    ["Excused", exactText(row.excused)],
    ...losses,
  ]);
}

export function violationText(item) {
  const { address, ends, from, to } = item.edge ?? {};
  const direction = from != null && to != null ? `${from} → ${to}`
    : from != null ? `from ${from}` : to != null ? `to ${to}` : ends?.join(" ↔ ");
  const scope = item.demands ?? (address == null ? "Aggregate"
    : direction ? `${address} (${direction})` : address);
  const label = {
    max_loss: "Loss",
    max_utilization: "Utilization",
    max_delay: "Offered share outside delay target",
  }[item.bound];
  const limitLabel = item.bound === "max_delay" ? "Allowed share" : "Limit";
  return `${label} · ${scope}: ${exactText(item.value)} · ${limitLabel} ${exactText(item.limit)}`;
}

export function targetFacts(targets) {
  const rows = [];
  for (const [label, limits] of [["Loss limit", targets.max_loss], ["Delay deadline", targets.max_delay]]) {
    if (limits === null) continue;
    if (!limits.length) rows.push([label, "No limits configured"]);
    for (const { demands, limit } of limits) {
      rows.push([`${label} · ${demands ?? "Aggregate"}`, exactText(limit)]);
    }
  }
  if (targets.max_utilization !== null) rows.push(["Utilization limit", exactText(targets.max_utilization)]);
  if (targets.delay_percentile !== null) rows.push(["Required percentile", exactText(targets.delay_percentile)]);
  return rows;
}

export function scaleFacts(scale) {
  const capped = scale.stop_reason === "up_to" || scale.stop_reason === "offer_range";
  const factor = scale.stop_reason === "unbounded" ? "Every multiple fits"
    : scale.factor === null ? "No scale fits"
    : capped ? `At least ${exactText(scale.factor)}` : exactText(scale.factor);
  const rows = [["Factor", factor]];
  if (scale.bound !== null) rows.push(["Search bound", exactText(scale.bound)]);
  rows.push(["Stop reason", scale.stop_reason]);
  return rows;
}

export function recordedSources(provenance) {
  return [
    ...(provenance?.input_files ?? []),
    ...(provenance?.build?.input_files ?? []),
  ];
}

function shareText(share, capacity) {
  if (share.status === "observed") return `${timeText(share.value)} of configured ${exactText(capacity)}`;
  return share.reason === "zero_capacity" ? "Unavailable · zero configured capacity" : readingLabel[share.status];
}

function linkLoadNotes(detail) {
  const { status, reason } = detail.loads;
  const notes = status === "not_requested"
    ? ["Link loads were not recorded for this case. To record them, open Results → Batch settings → " +
      "Recorded readings, select Link loads and run the batch again."]
    : status === "observed" ? [] : [`Link loads · ${readingLabel[status]}${reason ? ` · ${reason}` : ""}`];
  return notes.map(note => element("p", { class: "case-muted" }, note));
}

function directionalEvidence(detail, wire) {
  const { loads } = detail;
  // Every shown direction has a row in the selected scope unless the reply had no room for it.
  const missingLoad = missingReading(loads);
  const next = loads.value === null ? `Scopes: ${loads.scopes?.total}.` : "Continue in More case evidence → Directional loads.";
  const basis = loads.status === "observed"
    ? element("p", { class: "case-muted" }, "Static case · utilization as a share of configured capacity") : "";
  return element("div", { class: "wire-directions" }, basis, ...wire.directions.map(direction => {
    const [, from, to] = direction.identity;
    const status = (direction.effects ?? []).map(kind => effectLabel[kind]).join(" · ");
    const loaded = loads.status !== "observed" || loads.value === null ? [] : loads.value
      .filter(row => canonical(row.direction) === canonical(direction.identity))
      .flatMap(({ amount, utilization: share }) => [[`Load · ${scopeName(share.scope)}`, exactText(amount)],
        [`Utilization · ${scopeName(share.scope)}`, shareText(share, direction.capacity)]]);
    return element("div", { class: "wire-direction" },
      element("h4", {}, `${from} → ${to}`),
      status ? element("p", { class: "wire-effect" }, status) : "",
      facts([["Capacity", exactText(direction.capacity)],
        ["Delay", direction.delay_status === "deferred" ? "Not requested" : exactText(direction.delay)], ...loaded]),
      missingLoad && !loaded.length ? element("p", { class: "case-muted" }, `${missingLoad} ${next}`) : "",
    );
  }), ...linkLoadNotes(detail));
}

// `causes` is the full list read from /facts where the reply shortened its own. `focus` is the focus of the request, which
// keeps its groups open whatever the mode of the reply (С1); the automatic focus of a reply is none.
function caseSceneFrame(payload, index, demandName, causes, focus) {
  const { topology, navigation } = payload;
  const demand = index.objects.get(objectKey("demand", demandName))?.value;
  const graph = projectDrawing(topology, demand?.sources[0], payload.loads, index.wireLabels, payload);
  return { graph, index, mode: navigation.mode, source: payload, effects: true, ...causes,
    focus: focus ?? null,
    sources: demand?.sources ?? [], destinations: demand?.destinations ?? [], physicalCount: navigation.counts.physical };
}

// The causes of a case for the diagram: the drawn objects they name, and each of them in words.
function causeScene(causes, total, error = null) {
  const items = new Map(causes.map(cause => {
    const { ref, direction, element: named, failure } = cause;
    const text = direction ? causeDirectionLabel(direction) : ref?.kind === "wire" ? `${linkName(ref.id[0])} · ${ref.id.slice(1).join(" ↔ ")}`
      : ref?.id ?? [named.kind, Array.isArray(named.address) ? named.address.join(" / ") : named.address].filter(Boolean).join(" ");
    return [canonical([ref ?? named, direction, failure, cause.effect]),
      { id: ref ? refKey(ref) : null, label: text, direction, reason: `${failure} · ${cause.effect}` }];
  }));
  const ids = new Set(causes.flatMap(({ ref }) => ref ? [refKey(ref)] : []));
  const pending = total - causes.length;
  // A pair of failed directions can name the same wire. Keep both facts in the list and count its ref once.
  const count = ids.size + new Set(causes.filter(cause => !cause.ref).map(cause => canonical(cause.element))).size;
  return { causes: [...ids], causeList: { items: [...items.values()], total: count + pending, pending, error } };
}

const effectCounts = [["down", "Links down"], ["partial", "Links down in one direction"],
  ["circuit_loss", "Links with circuit loss"], ["nodes_down", "Nodes down"]];

// The frame boundary of each case effect, as counted over the whole model.
function effectBoundary(effects) {
  return effectCounts.filter(([name]) => effects[name].total).map(([name, label]) => {
    const { total, shown, outside } = effects[name];
    return `${label}: ${total} · ${shown} in frame · ${outside} outside`;
  });
}

const wireStateLabel = { down: "Down", partial: "Down in one direction" };

function objectCaption(item, counts) {
  if (!item) return { full: "Selected object · None" };
  const { kind, label, value } = item;
  if (kind !== "Link") {
    const type = kind === "Demand" ? "Demand object" : kind;
    const segments = kind === "Physical" ? counts?.segments ?? value.segments.length : 0;
    const suffix = segments ? ` · ${segments} ${segments === 1 ? "segment" : "segments"}` : "";
    return { full: `${type} ${label}${suffix}`, short: `${type} ${shortLabel(label, 36)}${suffix}` };
  }
  const [address, from, to] = value.identity;
  const name = linkName(address);
  const count = counts?.carriers ?? value.carriers.length;
  const carrier = count === 1 ? value.carriers[0]?.address : undefined;
  const route = count ? ` · ${count} ${count === 1 ? "carrier" : "carriers"}` : "";
  return {
    full: `Link ${name} · ${from} ↔ ${to}${carrier ? ` · carrier ${carrier}` : route}`,
    short: `Link ${shortLabel(name, 19)} · ${shortLabel(from, 16)} ↔ ${shortLabel(to, 16)}${carrier
      ? ` · carrier ${shortLabel(carrier, 18)}` : route}`,
  };
}

// Repeats a background read that another action overtook, for as long as its result is wanted.
async function whileWanted(wanted, read) {
  while (wanted()) {
    try {
      return await read();
    } catch (error) {
      if (!error.superseded) throw error;
    }
  }
  return undefined;
}

export function mount(root, context) {
  const { rail, content, result, diagrams, inspector } = createCaseLayout(root);
  const focusPanel = element("section", { class: "case-focus", "aria-label": "Case focus", hidden: "" });
  result.after(focusPanel);
  const groupLists = element("div");
  const scene = mountTopology(diagrams, {
    owner: root, groupLists,
    signal: context.signal, planLayers: "responsive",
    onSelect: (ref, trigger) => {
      cancelCasePage();
      selectObject(refKey(ref), trigger);
    },
    onView: sceneIntent,
    onCameraIntent: sceneIntent,
    readObjects: (options, signal) => context.request("/objects", {
      row_id: rowId, question: detail.ref.question, case_index: detail.ref.offset, frame_focus: caseRequest.focus ?? null, ...options,
    }, { signal, opening: row }),
    onOutside: (ref, trigger) => {
      cancelCasePage();
      selectObject(refKey(ref), trigger);
    },
  });
  const siteMap = createSiteMap({
    signal: context.signal,
    read: ({ question, offset }, withMap, signal) => {
      const opening = row;
      return whileWanted(() => !signal.aborted && row === opening, () => context.request("/sites", {
        row_id: rowId, question, case_index: offset, with_map: withMap,
      }, { signal, opening }));
    },
    onSelect: (ref, trigger) => {
      cancelCasePage();
      selectObject(refKey(ref), trigger);
    },
  });
  diagrams.prepend(siteMap.root);
  const legend = element("p", { class: "topology-legend case-muted" });
  diagrams.append(legend);
  let project;
  let rowId;
  let row;
  let outcome;
  let pending;
  // The listed page of cases and its order. Reading a page leaves the open case; moving to another page opens a case.
  let casePage;
  let caseOrder;
  let caseListRequest;
  let casePageRequest;
  let casePageError;
  let selectedCase;
  let objectRequest;
  let objectBrowser;
  let objectScope = "all";
  let detail;
  // The /case fields that produced detail; its focus, null for the automatic frame, is the frame focus.
  let caseRequest;
  // The /case fields of a case request still in flight; a scope change applies on top of them.
  let requested;
  // The load scope last chosen for the open case; never part of a portable focus.
  let scopeChoice = null;
  let factsDetail;
  let factsPane;
  let factsLifetime;
  let objects;
  let chosenDemand;
  let chosenExpansion;
  let verifiedFlow;
  let currentOffset;
  let drawingReady = false;
  let sceneFrame;
  // The causes of the open case and their reading, which ends with the case.
  let causeFacts;
  let causeRequest;
  let focusOrigin;
  let objectPicker;
  let objectDetails;
  let notice;
  let loadingCase;
  let publishing;
  let timeInfo;
  let revoked = false;
  let toLinkLoad = false;

  const flowControls = element("div", { class: "focus-actions" });
  const focusController = mountFocus(focusPanel, context, {
    flowControls,
    current: focusState,
    beforeApply: cancelCasePage,
    compare(reply) {
      setFlow(reply.selection.flow, reply.flow_reading);
      sceneFrame = caseSceneFrame(detail, sceneFrame.index, chosenDemand, causeFacts, caseRequest.focus);
      useFlowEndpoints(sceneFrame, verifiedFlow);
      scene.render(sceneFrame);
      drawCase();
    },
    restore: restoreFocus,
    timeline(confirmed, instantText) {
      const { selection } = confirmed ?? {};
      const caseLink = {
        record: row, confirmed, time: selection?.time, instantText,
        selection: context.selection.case, object: context.selection.object,
        flow: selectedFlow(), reading: verifiedFlow, page: casePage, scope: caseRequest?.scope ?? null,
        view: scene.getView(), camera: scene.getCamera(), line: selectedLine(),
        ...(objectBrowser ? { search: { scope: objectScope, query: objectBrowser.search.value,
          kind: objectBrowser.kind.value, global: objectBrowser.global } } : {}),
      };
      context.navigate("timeline", {
        caseLink, question: selection?.time_question ?? timeInfo.timelineQuestion,
        time: selection?.time ?? null, case: null, object: null,
      });
    },
  });

  // The selected wire by its own recorded identity, with the scope of the static loads shown for it.
  function selectedLine() {
    const selected = objects.get(context.selection.object);
    if (selected?.kind !== "Link" || !selected.value.directions.length) return null;
    return { direction: selected.value.directions[0].identity, scope: detail.loads.scope ?? null, open: toLinkLoad };
  }

  // The focus panel holds the confirmed comparison, so both ways to Timeline go through its button.
  function openLinkLoad() {
    focusController.focusTimeline();
    if (!focusPanel.contains(document.activeElement)) return;
    toLinkLoad = true;
    document.activeElement.click();
    toLinkLoad = false;
  }

  function selectedFlow() {
    return chosenDemand == null ? undefined : { demand: chosenDemand,
      ...(chosenExpansion == null ? {} : { expansion: chosenExpansion }) };
  }

  function setFlow(flow, reading) {
    chosenDemand = flow?.demand ?? null;
    chosenExpansion = flow?.expansion;
    verifiedFlow = reading && { demand: reading.demand, offered: reading.offered,
      delivered: reading.delivered, excused: reading.excused, leaf: reading.leaf };
  }

  function focusState() {
    if (loadingCase || !row?.record_revision || !context.isCaseOpening(row)) return null;
    if (!detail) {
      return row.questions.some(item => item.cases.length || item.case_count > 0) ? { record: row } : null;
    }
    const key = context.selection.object;
    const object = key ? keyRef(key) : null;
    const { question, ...coordinates } = detail.ref;
    return { record: row, base: { row: row.row, content_sha256: row.content_sha256,
      case_question: question, case: coordinates }, flow: selectedFlow(), object, view: scene.getView(),
      objectCaption: objectCaption(objects.get(key), neighborhood(detail) ? detail.navigation.focus_details : null),
      ...timeInfo };
  }

  function timeContext() {
    const timeQuestions = row.questions.filter(item => item.type === "loss_over_time");
    const available = timeQuestions.find(item => item.time_studies.some(study => study.runs.length));
    const run = available?.time_studies.find(study => study.runs.length)?.runs[0];
    const refused = timeQuestions.find(item => item.status === "refused");
    const issue = missingSimulation({ questions: timeQuestions });
    const reason = issue ?? (refused
      ? `${refused.name} was refused${refused.reason ? ` · ${refused.reason}` : "."}`
      : "No time run was recorded.");
    const unavailable = !timeQuestions.length ? { code: "no_time", reason: "This record has no time question." }
      : !run ? { code: issue ? "missing-sim" : refused ? "refused" : "no_observation", reason } : null;
    return { unit: run?.horizon.unit, hasTime: timeQuestions.length > 0,
      timelineQuestion: available?.name ?? timeQuestions[0]?.name, unavailable };
  }

  function useFlowEndpoints(frame, reading) {
    if (reading?.leaf) {
      frame.sources = reading.leaf.sources ?? [];
      frame.destinations = reading.leaf.sources ? reading.leaf.destinations : [];
    }
  }

  // Reads the causes the reply left out, page after page, and hands the diagram the whole list. The pages belong to
  // the case and its opening: another case, frame or run ends them.
  async function readCauses() {
    causeRequest?.abort();
    const payload = detail, total = payload.causes.length + (payload.navigation.omitted.causes ?? 0);
    if (payload.causes.length >= total) return;
    causeRequest = new AbortController();
    const { signal } = causeRequest, found = [];
    let error = null;
    try {
      for (let count = total; found.length < count;) {
        const page = await context.request("/facts", { row_id: rowId, question: payload.ref.question, case_index: payload.ref.offset,
          section: "causes", offset: found.length, limit: 64 }, { signal, opening: row });
        if (!page.items.length) throw new Error("The list of causes ended early.");
        found.push(...page.items);
        count = page.total;
      }
    } catch (reason) {
      if (signal.aborted) return;
      error = reason.message;
    }
    if (signal.aborted || detail !== payload) return;
    causeFacts = causeScene(found.length > payload.causes.length ? found : payload.causes, total, error);
    Object.assign(sceneFrame, causeFacts);
    scene.setCauses(causeFacts.causes, causeFacts.causeList);
    drawAnswer();
  }

  function startCauses(payload) {
    causeFacts = causeScene(payload.causes, payload.causes.length + (payload.navigation.omitted.causes ?? 0));
  }

  function selectObject(id, trigger = document.activeElement) {
    focusController.intent();
    const fromDetails = objectDetails?.contains(trigger);
    if (!fromDetails) focusOrigin = trigger;
    if (neighborhood(detail)) {
      loadCase(context.selection, selectedCase, { focus: keyRef(id) }, true);
      return;
    }
    scene.pin(id);
    context.select({ object: id });
    scene.select(id ? keyRef(id) : null, { reveal: true });
    if (fromDetails) objectDetails.querySelector("h3")?.focus({ preventScroll: true });
  }

  function relationLinks(ids, name = "related objects", labels = new Map()) {
    const known = Array.from(new Set(ids), id => ({
      id, label: objects.get(id)?.label ?? labels.get(id),
    })).filter(item => item.label);
    return objectLinks(known, name);
  }

  function objectLinks(known, name, summary = `${known.length} ${name}`) {
    if (!known.length) return "";
    const visible = captions(known.map(item => item.label), neighborhood(detail) ? 42 : Infinity);
    const buttons = known.map(({ id, label, full }, index) => {
      if (!id) return element("span", { class: "case-muted", title: label }, visible[index]);
      const button = element("button", {
        class: "object-link", type: "button", title: label, "aria-label": label, "data-ref": id,
      }, full ? label : visible[index]);
      button.addEventListener("click", () => selectObject(id, button));
      return button;
    });
    const list = element("div", { class: "link-list" }, ...buttons.map((button, i) => known[i].note
      ? element("span", {}, button, ` · ${known[i].note}`) : button));
    return buttons.length <= 8 ? list
      : element("details", { class: "link-disclosure" },
        element("summary", {}, summary), list);
  }

  function orderedPhysical(entries) {
    return element("ol", { class: "object-results-list" }, ...entries.map(entry => {
      const { address, circuits } = entry;
      const id = objectKey("physical", address);
      const target = objects.has(id)
        ? element("button", { class: "object-link", type: "button", title: address, "aria-label": address },
          shortLabel(address, 42))
        : element("span", { class: "value" }, address);
      if (objects.has(id)) target.addEventListener("click", () => selectObject(id, target));
      return element("li", {}, target, Object.hasOwn(entry, "circuits")
        ? element("p", { class: "value" }, `Configured circuits: ${circuits ?? "Not specified"}`) : "");
    }));
  }

  function collectionDefaults(scope) {
    if (scope === "all") {
      objectBrowser.search.value = objectBrowser.global.query;
      objectBrowser.kind.value = objectBrowser.global.kind;
    } else {
      objectBrowser.search.value = "";
      const focus = detail.navigation.focus?.kind;
      objectBrowser.kind.value = scope === "affected" || scope === "down" || focus === "node" || focus === "physical"
        ? "wire" : focus === "wire" ? "physical" : "all";
    }
  }

  function enterObjectScope(scope) {
    focusController.intent();
    if (scope !== objectScope) {
      if (objectScope === "all") {
        objectBrowser.global = { query: objectBrowser.query, kind: objectBrowser.kindValue };
      }
      objectScope = scope;
      collectionDefaults(scope);
    }
    loadObjects();
  }

  function buildObjectBrowser() {
    const search = element("input", { id: "object-query", type: "search", maxlength: 1024 });
    const kind = element("select", { id: "object-kind", class: "object-picker" },
      ...[["all", "All objects"], ["node", "Nodes"], ["wire", "Links"], ["physical", "Physical"], ["demand", "Demands"]]
        .map(([value, name]) => element("option", { value }, name)));
    const form = element("form", { class: "object-search" },
      element("label", { class: "field-label", for: "object-query" }, "Find topology objects"), search,
      element("label", { class: "field-label", for: "object-kind" }, "Object type"), kind,
      element("button", { class: "action", type: "submit" }, "Find"));
    search.addEventListener("input", () => focusController.intent());
    form.addEventListener("submit", event => { event.preventDefault(); focusController.intent(); loadObjects(0, false, true); });
    kind.addEventListener("change", () => { focusController.intent(); loadObjects(); });
    const scopes = new Map([
      ["all", "All objects"], ["related", "Related objects"], ["affected", "Affected objects"], ["down", "Down links"],
    ].map(([scope, name]) => {
      const button = element("button", { class: "action", type: "button" }, name);
      button.addEventListener("click", () => enterObjectScope(scope));
      return [scope, button];
    }));
    const response = element("div", { class: "object-results" });
    const root = element("div", { class: "object-browser" }, form,
      element("div", { class: "case-page-actions" }, ...scopes.values()));
    return { root, search, kind, scopes, response, global: { query: "", kind: "all" } };
  }

  async function loadObjects(offset = 0, restoreFocus = false, focusResults = false) {
    if (!neighborhood(detail) || !objectBrowser) return;
    objectRequest?.abort();
    objectRequest = new AbortController();
    const { signal } = objectRequest;
    const { search, kind, scopes, response } = objectBrowser;
    if (!restoreFocus) {
      objectBrowser.query = search.value;
      objectBrowser.kindValue = kind.value;
    }
    const trigger = document.activeElement;
    const { actionId } = trigger?.dataset ?? {};
    const focus = detail.navigation.focus;
    const related = objectScope === "related" && focus;
    scopes.get("related").disabled = !focus;
    for (const [mode, button] of scopes) button.setAttribute("aria-pressed", String(mode === objectScope));
    response.setAttribute("aria-busy", "true");
    response.replaceChildren(element("p", { class: "case-muted", role: "status" }, "Finding objects…"));
    try {
      const page = await context.request("/objects", {
        row_id: rowId, question: detail.ref.question, case_index: detail.ref.offset,
        kind: objectBrowser.kindValue, query: objectBrowser.query, offset, limit: 32,
        frame_focus: caseRequest.focus ?? null,
        ...(related ? { focus } : {}),
        ...(objectScope === "affected" ? { affected: true } : {}),
        ...(objectScope === "down" ? { down: true } : {}),
      }, { signal, opening: row });
      const previous = element("button", {
        class: "action", type: "button", "data-action-id": "previous",
      }, "Previous objects");
      const next = element("button", {
        class: "action", type: "button", "data-action-id": "next",
      }, "Next objects");
      previous.disabled = page.offset === 0;
      next.disabled = page.offset + page.items.length >= page.total;
      previous.addEventListener("click", () => { focusController.intent(); loadObjects(Math.max(0, page.offset - 32), true); });
      next.addEventListener("click", () => { focusController.intent(); loadObjects(page.offset + page.items.length, true); });
      const subject = related ? "Related objects" : objectScope === "affected" ? "Affected objects"
        : objectScope === "down" ? "Down links" : "Objects";
      const names = captions(page.items.map(({ label }) => label), 52);
      response.replaceChildren(element("p", { role: "status", class: "case-muted" }, `${subject} ${pageRange(page)}`),
        element("div", { class: "case-page-actions" }, previous, next),
        element("ul", { class: "object-results-list", tabindex: "-1", "aria-label": "Topology search results" }, ...page.items.map(({ ref, label, state, in_frame }, index) => {
          const id = refKey(ref);
          const button = element("button", {
            class: "object-link", type: "button", title: label, "aria-label": label, "data-ref": id,
          }, names[index]);
          button.addEventListener("click", () => selectObject(id, button));
          // in_frame refers to the drawn frame; opening a row outside it draws that object's frame.
          const notes = [wireStateLabel[state], in_frame ? null : "Outside the frame"].filter(Boolean);
          return element("li", {}, button,
            notes.length ? element("span", { class: "case-muted" }, ` ${notes.join(" · ")}`) : "");
        })));
      if (focusResults && page.items.length && document.activeElement === trigger) {
        response.querySelector("ul").focus();
      }
      if (restoreFocus && (document.activeElement === trigger || !trigger?.isConnected && document.activeElement === document.body)) {
        (actionId === "previous" && !previous.disabled ? previous
          : actionId === "next" && !next.disabled ? next : search).focus();
      }
    } catch (error) {
      if (signal.aborted) return;
      response.replaceChildren(caseError("Unable to find objects", error.message, error.issues));
    } finally {
      if (!signal.aborted) response.removeAttribute("aria-busy");
    }
  }

  function chooseScope(scope, control = "load-scope") {
    scopeChoice = scope;
    loadCase(context.selection, selectedCase, { ...(requested ?? caseRequest), scope }, true, control);
  }

  function linkLoads(loads) {
    if (loads.status !== "observed" || !loads.scopes.total) return "";
    const { scope, scopes, coverage } = loads;
    const content = [];
    if (scopes.total === 1) {
      content.push(element("p", { class: "value" }, `Scope ${scopeName(scope)}`));
    } else {
      const same = item => canonical(item) === canonical(scope);
      const listed = scopes.items.map(({ scope: item, nonzero }) => [item,
        `${scopeName(item)} · ${nonzero} ${nonzero === 1 ? "direction" : "directions"} with load in this frame`]);
      if (scope && !listed.some(([item]) => same(item))) listed.push([scope, scopeName(scope)]);
      const picker = element("select", { id: "load-scope", class: "case-picker" },
        ...(scope ? [] : [element("option", { value: "" }, "Choose a scope")]),
        ...listed.map(([, label], index) => element("option", { value: index, title: label }, shortLabel(label, 64))));
      picker.value = scope ? String(listed.findIndex(([item]) => same(item))) : "";
      picker.addEventListener("change", () => {
        const chosen = listed[Number(picker.value)];
        if (picker.value !== "" && chosen) chooseScope(chosen[0], picker.id);
      });
      content.push(element("label", { class: "field-label", for: picker.id }, "Load scope"), picker);
      // Count the options actually listed; a scope chosen from the scope page is listed without its count.
      const remaining = scopes.total - listed.length;
      if (scopes.not_received) {
        content.push(element("p", { class: "case-muted" }, `${listed.length} of ${scopes.total} scopes listed · ` +
          (remaining ? `${remaining} more in More case evidence → Load scopes`
            : `counts for ${scopeName(scope)} in More case evidence → Load scopes`)));
      }
      content.push(element("p", { class: "case-muted" }, "Each scope is read on its own; scopes are not added together."));
    }
    if (coverage) {
      content.push(element("p", { class: "case-muted" },
        `Directions in the frame: ${coverage.shown} · received ${coverage.received}`,
        coverage.not_received ? ` · ${coverage.not_received} more in More case evidence → Directional loads` : ""));
    }
    return section("Link loads", element("div", {}, ...content));
  }

  function drawInspector() {
    const selected = objects.get(context.selection.object);
    scene.select(selected ? keyRef(selected.id) : null);
    if (objectPicker) objectPicker.value = selected?.id ?? "";
    objectDetails.replaceChildren();
    if (!selected) return;

    const { kind, label, value, related } = selected;
    const name = kind === "Link" ? `${linkName(value.identity[0])} · ${value.identity[1]} ↔ ${value.identity[2]}` : label;
    const close = neighborhood(detail)
      ? element("button", { class: "action return-to-case", type: "button" }, "Return to case")
      : element("button", { class: "action detail-close", type: "button", "aria-label": "Clear object selection" }, "×");
    close.addEventListener("click", clearObject);
    objectDetails.append(element("div", { class: "object-heading" },
      element("div", {}, element("span", { class: "case-muted" }, kind), element("h3", { tabindex: "-1" }, name)),
      close));
    const bounded = neighborhood(detail);
    const focusDetails = bounded ? detail.navigation.focus_details : null;
    if (kind === "Physical") {
      if (value.length) objectDetails.append(facts([["Length", exactText(value.length)]]));
      if (focusDetails?.segments > 0) {
        objectDetails.append(section("Route segments", element("p", {},
          `${focusDetails.segments} configured segments. Open More case evidence for the full route in order.`)));
      } else if (!bounded && value.segments.length) {
        objectDetails.append(section("Route segments", orderedPhysical(value.segments.map(address => ({ address })))));
      }
      if (value.wires.length) {
        objectDetails.append(section("Links using this route",
          relationLinks(value.wires.map(identity => objectKey("wire", ...identity)), "links")));
      }
    }
    if (kind === "Link") {
      objectDetails.append(directionalEvidence(detail, value));
      if (timeInfo?.hasTime && value.directions.length) {
        const overTime = element("button", { class: "action", type: "button" }, "Open link load over time");
        overTime.addEventListener("click", openLinkLoad);
        objectDetails.append(overTime, element("p", { class: "case-muted" },
          "The readings above are for the static case. A time run has its own link loads if they were recorded."));
      }
      if (value.directions.some(direction => direction.delay_status === "deferred")) {
        const resolve = element("button", { class: "action", type: "button" }, "Resolve delay");
        resolve.addEventListener("click", () => loadCase(context.selection, selectedCase, {
          focus: keyRef(selected.id), resolve_delay: true,
        }, true), { once: true });
        objectDetails.append(resolve);
      }
      if (focusDetails?.carriers > 0) {
        objectDetails.append(section("Link carriers", element("p", {},
          `${focusDetails.carriers} configured carriers. Open More case evidence for the full list and circuit counts.`)));
      } else if (!bounded && value.carriers.length) {
        objectDetails.append(section("Link carriers", orderedPhysical(value.carriers)));
      } else if (focusDetails?.carriers === 0 || !bounded && !value.carriers.length) {
        objectDetails.append(element("p", { class: "case-muted" }, "No physical route assigned."));
      }
      const lost = value.circuit_loss ?? [];
      if (lost.length) objectDetails.append(section("Circuits down",
        facts(lost.map(entry => [entry.carrier, String(entry.circuits)]))));
    }
    if (kind === "Node" && !value.site) {
      objectDetails.append(element("p", { class: "case-muted" }, "No physical location assigned."));
    }
    if (kind === "Demand" && detail.demands.status === "observed") {
      const measurement = detail.demands.value.find(reading => reading.demand === value.address);
      if (measurement) {
        objectDetails.append(demandFacts(measurement), ...measurement.leaves.map(leaf =>
          element("p", { class: "value" }, `${leaf.sources.join(", ")} → ${leaf.destinations.join(", ")} · ${exactText(leaf.delivered)}`)));
      }
    }
    if (!bounded) {
      const links = relationLinks(related);
      if (links) objectDetails.append(section("Related objects", links));
    }
  }

  function clearObject() {
    focusController.intent();
    if (neighborhood(detail)) {
      objectRequest?.abort();
      if (objectScope !== "all") {
        objectScope = "all";
        collectionDefaults("all");
      }
      loadCase(context.selection, selectedCase, {}, true);
      return;
    }
    context.select({ object: null });
    const target = focusOrigin?.isConnected ? focusOrigin : objectPicker;
    target?.focus({ preventScroll: true });
    focusOrigin = null;
  }

  const answer = element("div", { class: "case-cause-row" });

  function drawAnswer() {
    const { graph: { logical }, sources, destinations, index } = sceneFrame;
    const { items, total, pending, error } = causeFacts.causeList;
    const affected = logical.edges.filter(edge => edge.affected);
    const down = new Set(affected.filter(edge => edge.state === "down").map(edge => edge.id));
    const partial = affected.filter(edge => edge.state === "partial").length;
    const other = affected.length - down.size - partial;
    answer.replaceChildren();
    function show(title, rows) {
      if (rows.length) answer.append(element("div", { class: "case-answer-part" },
        rows.length <= 8 ? element("strong", {}, title) : "", objectLinks(rows, title, title)));
    }
    for (const [title, names] of [["S", sources], ["D", destinations]]) {
      show(title, names.map(label => ({ id: objectKey("node", label), label })));
    }
    show(total > 1 ? `${total} causes` : "Cause", items.map(({ id, label, direction, reason }) => {
      const object = index.objects.get(id);
      const count = ["Physical", "Node"].includes(object?.kind) ? ` · ${failedLinks(object, down)} down in frame` : "";
      const ends = !direction && object?.kind === "Physical" && object.value.ends;
      const path = ends ? `${ends.join(" ↔ ")} · ` : "";
      return { id, label: direction || ends ? label : lineName(object) ?? label, full: true, note: path + reason + count };
    }));
    if (pending) answer.append(element("span", { role: "status" },
      `${pending} cause records ${error ? "could not be read. " + error : "still loading…"}`));
    const counts = [down.size && `${down.size} down`, partial && `${partial} partial`, other && `${other} with other effects`].filter(Boolean);
    show(`Affected links · ${counts.join(", ")}`, affected);
    const peak = logical.peak;
    if (peak) {
      const { id, direction: [link, from, to], percent, ties, available, directions } = peak;
      show("Peak in frame", [{ id, full: true, label: `${percent} · ${linkName(link)} · ${from} → ${to}` }]);
      answer.append(element("span", { class: "case-muted" },
        `${scopeName(detail.loads.scope)} · ${ties} at maximum · ${available} of ${directions} directions measured` +
        (available < directions || neighborhood(detail) ? " · partial coverage" : "")));
    }
    if (neighborhood(detail) && detail.navigation.effects) {
      for (const text of effectBoundary(detail.navigation.effects)) answer.append(element("span", { class: "case-muted" }, text));
    }
  }

  function drawCase() {
    const readings = detail.demands.value ?? [];
    const local = readings.find(demand => demand.demand === chosenDemand);
    const selected = verifiedFlow ?? local;
    const demand = objects.get(objectKey("demand", chosenDemand))?.value;
    const endpoint = demand ? `${demand.sources.join(", ")} → ${demand.destinations.join(", ")}` : outcome.name;
    const bounded = neighborhood(detail);
    const heading = bounded && selected ? `Demand ${selected.demand}` : endpoint;
    const headingText = bounded ? shortLabel(heading, 54) : heading;
    const measure = selected ? element("p", { class: "case-measure" },
      exactText(selected.delivered, false), element("span", {}, ` of ${exactText(selected.offered)} delivered`)) : "";
    const verdict = outcome.verdict ? element("span", { class: `case-verdict${outcome.verdict === "violated" ? " case-tone-danger" : ""}` },
      `Question ${outcome.verdict}`) : "";
    const { study, index, state, offset } = detail.ref;
    const identity = `${row.row} · ${outcome.name} · Case ${index}${offset !== index ? ` · Offset ${offset}` : ""}`;
    const conditions = [study ? studyName(study) : null, state.length ? stateName(state) : null].filter(Boolean).join(" · ");
    result.replaceChildren(element("div", { class: "case-context" },
      element("span", { class: "focus-case-label", title: identity }, identity),
      conditions ? element("span", { class: "focus-case-label", title: conditions }, conditions) : "", verdict),
      element("div", { class: "case-hero-line" },
        element("h1", { title: headingText === heading ? null : heading }, headingText), measure),
    );
    if (notice) result.append(element("p", { class: "case-muted" }, notice));
    if (detail.failure) result.append(element("p", { class: "case-tone-danger" }, detail.failure.message));
    if (detail.violations.length) {
      result.append(element("ul", { class: "case-witnesses", "aria-label": "Selected case violations" }, ...detail.violations.map(item =>
        element("li", {}, violationText(item)))));
    }
    const shownCauses = bounded ? detail.causes.slice(0, 2) : detail.causes;
    const hiddenCauses = detail.causes.length - shownCauses.length;
    const causesOmitted = hiddenCauses + (detail.navigation.omitted.causes ?? 0);
    drawAnswer();
    result.append(answer, groupLists);

    inspector.replaceChildren(element("h2", {}, "Case details"));
    flowControls.replaceChildren();
    if (readings.length || selected) {
      const names = new Set(readings.map(item => item.demand));
      if (selected) names.add(selected.demand);
      const choices = [...names];
      const picker = element("select", { id: "focus-demand", class: "case-picker" },
        element("option", { value: "" }, "No demand"),
        ...choices.map(name => element("option", { value: name, title: name }, shortLabel(name, 44))));
      picker.value = selected?.demand ?? "";
      const leaves = new Map((local?.leaves ?? []).map(leaf => [leaf.expansion, leaf]));
      if (verifiedFlow?.leaf) leaves.set(verifiedFlow.leaf.expansion, verifiedFlow.leaf);
      function choose(flow, control) {
        const leaf = leaves.get(flow?.expansion);
        const reading = flow && (readings.find(item => item.demand === flow.demand) ??
          (flow.demand === chosenDemand ? verifiedFlow : undefined));
        setFlow(flow, reading ? { ...reading, leaf } : undefined);
        const frame = caseSceneFrame(detail, sceneFrame.index, chosenDemand, causeFacts, caseRequest.focus);
        useFlowEndpoints(frame, { leaf });
        sceneFrame = frame;
        scene.render(frame);
        focusController.intent({ clearTime: true });
        drawCase();
        document.getElementById(control)?.focus({ preventScroll: true });
      }
      picker.addEventListener("change", () => choose(
        picker.value === "" ? undefined : { demand: picker.value }, picker.id));
      flowControls.append(element("div", { class: "focus-picker-field" },
        element("label", { for: picker.id }, "Demand"), picker));
      if (leaves.size) {
        const expansion = element("select", { id: "focus-expansion", class: "case-picker" },
          element("option", { value: "" }, "All expansions"),
          ...Array.from(leaves.keys(), index => element("option", { value: index }, String(index))));
        expansion.value = chosenExpansion ?? "";
        expansion.addEventListener("change", () => {
          const index = expansion.value === "" ? undefined : Number(expansion.value);
          choose({ demand: chosenDemand, expansion: index }, expansion.id);
        });
        flowControls.append(element("label", {}, "Expansion", expansion));
      }
    }
    if (selected) {
      inspector.append(section(selected.demand, demandFacts(selected)));
      const leaf = verifiedFlow?.leaf ?? local?.leaves.find(item => item.expansion === chosenExpansion);
      if (leaf) inspector.append(section(`Expansion ${leaf.expansion}`, facts([
        ["Endpoints", leaf.endpoints_omitted ? `${leaf.source_count} sources · ${leaf.destination_count} destinations`
          : `${leaf.sources.join(", ")} → ${leaf.destinations.join(", ")}`],
        ["Delivered", exactText(leaf.delivered)],
      ])));
    } else if (detail.kind === "max_flow") {
      inspector.append(section("Maximum flow", presentReading(detail.pairs, pairs => pairs.length
        ? facts(pairs.map(pair => [`${pair.sources.join(", ")} → ${pair.destinations.join(", ")}`, exactText(pair.flow)])) : null)));
    } else if (detail.kind === "max_scale") {
      inspector.append(section("Scale", presentReading(detail.scale, scale => facts(scaleFacts(scale)))));
    } else {
      const empty = readings.length || detail.navigation?.omitted.demand_readings
        ? "No demand selected." : "No demand readings.";
      inspector.append(section("Delivery", presentReading(detail.demands, () => null, empty)));
    }
    const loads = linkLoads(detail.loads);
    if (loads) inspector.append(loads);
    if (detail.targets) {
      const targets = targetFacts(detail.targets);
      if (targets.length) inspector.append(section("Configured targets", facts(targets)));
    }
    if (detail.delay_within.status !== "inapplicable") inspector.append(section("Delay bound", presentReading(detail.delay_within, groups => groups.length
      ? element("div", {}, ...groups.map(group => element("p", { class: "value" }, group.refusal?.message
        ?? `${group.key ? `${group.key} · ` : ""}${exactText(group.within)} within ${exactText(group.limit)} · ${exactText(group.offered)} offered`)))
      : null)));
    if (bounded) {
      objectPicker = null;
      objectDetails = element("div", { class: "object-details" });
      inspector.append(objectBrowser.root, objectDetails, objectBrowser.response);
    } else {
      const search = element("input", { type: "search", placeholder: "Name or endpoint", "aria-label": "Find topology objects" });
      objectPicker = element("select", { class: "object-picker", id: "case-object" });
      const matches = () => {
        const query = search.value.trim().toLowerCase();
        const groups = new Map();
        for (const item of objects.values()) {
          if (query && !matchesObject(item, query)) continue;
          if (!groups.has(item.kind)) groups.set(item.kind, []);
          groups.get(item.kind).push(element("option", { value: item.id }, query ? lineName(item) ?? item.label : item.label));
        }
        objectPicker.replaceChildren(element("option", { value: "" }, groups.size ? "Select an object" : "No matches"),
          ...Array.from(groups, ([label, options]) => element("optgroup", { label }, ...options)));
      };
      matches();
      search.addEventListener("input", matches);
      search.addEventListener("keydown", event => {
        if (event.key !== "Enter" || objectPicker.options.length < 2) return;
        if (objectPicker.options.length === 2) selectObject(objectPicker.options[1].value, search);
        objectPicker.focus();
      });
      objectPicker.addEventListener("change", () => selectObject(objectPicker.value || null, objectPicker));
      objectDetails = element("div", { class: "object-details" });
      inspector.append(element("label", { class: "field-label", for: "case-object" }, "Topology objects"),
        search, objectPicker, objectDetails);
    }
    if (factsDetail !== detail) {
      factsLifetime?.abort();
      factsLifetime = new AbortController();
      factsDetail = detail;
      const evidence = hiddenCauses ? {
        ...detail, navigation: {
          ...detail.navigation, omitted: { ...detail.navigation.omitted, causes: causesOmitted },
        },
      } : detail;
      factsPane = caseFacts(context, row, evidence, factsLifetime.signal, chooseScope);
    }
    inspector.append(factsPane);
    const metadata = [[detail.weight_kind === "occurrences" ? "Occurrences" : "Chance", exactText(detail.weight)]];
    if (detail.ref.state.length) metadata.push(["Maintenance", stateName(detail.ref.state)]);
    inspector.append(element("details", { class: "case-provenance" },
      element("summary", {}, "Case metadata"), facts(metadata)));
    const provenance = row.provenance;
    if (provenance || row.content_sha256 || row.reuse_refusal) {
      const files = recordedSources(provenance).map(file => element("li", {},
        element("span", {}, `${file.kind} · ${file.path}`),
        element("small", { class: "value" }, file.sha256)));
      inspector.append(element("details", { class: "case-provenance" },
        element("summary", {}, "Recorded sources"),
        files.length ? element("ul", {}, ...files) : "",
        row.content_sha256 ? facts([["Run digest", row.content_sha256]]) : "",
        row.reuse_refusal ? element("p", { class: "case-muted" }, row.reuse_refusal) : "",
      ));
    }
    drawInspector();
    focusController.render();
  }

  function clearCase() {
    objectRequest?.abort();
    causeRequest?.abort();
    factsLifetime?.abort();
    siteMap.clear();
    objectBrowser = null;
    objectScope = "all";
    caseRequest = undefined;
    diagrams.hidden = true;
    inspector.hidden = true;
    inspector.replaceChildren();
    detail = null;
    loadingCase = false;
    focusController.intent({ reset: true });
    sceneFrame = null;
    factsDetail = null;
    factsPane = null;
    objectPicker = null;
    objectDetails = null;
  }

  function invalidateEvidence(heading, error) {
    const moveFocus = root.contains(document.activeElement);
    revoked = true;
    pending?.abort();
    clearCase();
    row = null;
    outcome = null;
    clearCaseList();
    selectedCase = null;
    currentOffset = null;
    drawingReady = false;
    setFlow();
    objects = null;
    focusOrigin = null;
    notice = null;
    rail.replaceChildren();
    context.select({ case: null, time: null, object: null });
    const diagnostic = caseError(heading, error.message, error.issues);
    result.replaceChildren(diagnostic);
    if (moveFocus) diagnostic.querySelector("h1").focus();
    context.status("Run open failed", { error: true });
  }

  function cancelCasePage() {
    const operation = casePageRequest;
    finishCasePage(operation);
    operation?.abort();
  }

  function finishCasePage(operation) {
    if (!operation || operation !== casePageRequest) return;
    casePageRequest = null;
    rail.removeAttribute("aria-busy");
  }

  function clearCaseList() {
    cancelCasePage();
    caseListRequest?.abort();
    casePage = null;
    caseOrder = undefined;
    casePageError = null;
  }

  function sceneIntent() {
    cancelCasePage();
    focusController.intent();
  }

  function onContentAction(event) {
    const target = event.target;
    if (!casePageRequest || !(target instanceof Element) || diagrams.contains(target) ||
        target.closest("[hidden], [data-focus-draft]")) return;

    const editing = event.type === "input" && target.matches("input, textarea") && !target.readOnly;
    const choosing = event.type === "change" && target.matches("select, input[type=radio], input[type=checkbox]");
    if (event.type === "submit" || (editing || choosing) && !target.matches(":disabled")) {
      cancelCasePage();
      return;
    }
    if (event.type !== "click") return;
    const control = target.closest("button, summary, a, label, input, select, textarea");
    if (control?.tagName === "BUTTON" && control.type !== "submit" && !control.matches(":disabled")) {
      cancelCasePage();
    } else if (control?.tagName === "SUMMARY") {
      const owner = control.parentElement;
      if (owner?.tagName === "DETAILS" && !owner.open && owner.querySelector(":scope > summary") === control) {
        cancelCasePage();
      }
    }
  }

  for (const event of ["click", "input", "change", "submit"]) {
    content.addEventListener(event, onContentAction, { capture: true, signal: context.signal });
  }

  function chooseCase(item, child = false) {
    focusController.intent({ reset: true });
    cancelCasePage();
    (child ? context.select : context.choose)({ case: item ? { row: rowId, ...item } : { row: rowId }, time: null, object: null });
  }

  function readCases(opening, question, options, signal) {
    return context.request("/cases", {
      row_id: opening.id, question, ...(caseOrder ? { order: caseOrder } : {}), ...options,
    }, { signal, opening });
  }

  // Lists the first page of an order, or the page that holds a case.
  async function listCases(options = {}) {
    caseListRequest?.abort();
    const operation = new AbortController();
    caseListRequest = operation;
    const question = outcome, opening = row;
    const current = () => !operation.signal.aborted && row === opening && outcome === question;
    try {
      const page = await whileWanted(current, () => readCases(opening, question.name, options, operation.signal));
      if (!current()) return;
      casePage = page;
      casePageError = null;
    } catch (error) {
      if (!current()) return;
      casePageError = error;
    }
    drawRail(question, selectedCase);
  }

  async function loadCasePage(options, child = false) {
    if (!child) context.command();
    focusController.cancel();
    const question = outcome;
    const opening = row;
    cancelCasePage();
    const operation = new AbortController();
    casePageRequest = operation;
    rail.setAttribute("aria-busy", "true");
    casePageError = null;
    const { signal } = operation;
    const current = () => !signal.aborted && casePageRequest === operation && row === opening && outcome === question;
    const read = () => readCases(opening, question.name, options, signal);
    try {
      const page = await (child ? whileWanted(current, read) : read());
      if (!current()) return;
      const chosen = options.case_index == null ? page.items[0]
        : page.items.find(item => item.ref.offset === options.case_index);
      if (!chosen) throw new Error("The requested case was not returned.");
      caseListRequest?.abort();
      casePage = page;
      finishCasePage(operation);
      if (chosen.ref.offset === currentOffset) drawRail(question, chosen);
      chooseCase(chosen, true);
    } catch (error) {
      if (!current()) return;
      casePageError = error;
      drawRail(question, selectedCase);
      if (!selectedCase) result.replaceChildren(caseError(question.name, "Choose a case to open its evidence."));
    } finally {
      finishCasePage(operation);
      // A cancelled move leaves the list that was there; without one the first page is still wanted.
      if (signal.aborted && !casePage && row === opening && outcome === question) listCases();
    }
  }

  const orderNames = { loss: "Greatest loss first", case: "Case number" };

  function orderPicker(page) {
    const picker = element("select", { id: "case-order", class: "case-picker" },
      ...page.orders.map(order => element("option", { value: order }, orderNames[order])));
    picker.value = page.order;
    picker.addEventListener("change", () => {
      context.command();
      cancelCasePage();
      caseOrder = picker.value;
      listCases();
    });
    return element("div", { class: "case-order" },
      element("label", { class: "field-label", for: "case-order" }, "Order"), picker);
  }

  function pageControls(page, selected) {
    const offset = element("input", {
      id: "case-offset", type: "number", min: 0, max: page.total - 1, step: 1, required: "",
    });
    offset.value = selected?.ref.offset ?? "";
    const jump = element("form", { class: "case-jump" },
      element("label", { class: "field-label", for: "case-offset" }, "Case offset"), offset,
      element("button", { id: "case-go", type: "submit", class: "action" }, "Go to case"));
    jump.addEventListener("submit", event => {
      event.preventDefault();
      loadCasePage({ case_index: offset.valueAsNumber });
    });
    const previous = element("button", { id: "case-previous", type: "button", class: "action" }, "Previous cases");
    const next = element("button", { id: "case-next", type: "button", class: "action" }, "Next cases");
    previous.disabled = page.offset === 0;
    next.disabled = page.offset + page.items.length >= page.total;
    previous.addEventListener("click", () => loadCasePage({ offset: Math.max(0, page.offset - 32) }));
    next.addEventListener("click", () => loadCasePage({ offset: page.offset + page.items.length }));
    return [
      element("p", { class: "case-muted case-page-status", role: "status" }, `Cases ${pageRange(page)}`),
      element("div", { class: "case-page-actions" }, previous, next), jump,
    ];
  }

  function drawRail(question, selected) {
    const focused = document.activeElement?.id;
    const previousList = rail.querySelector(".case-list-rows");
    const listKey = casePage && JSON.stringify([question.name, casePage.order, casePage.offset]);
    const scrollTop = previousList?.dataset.page === listKey ? previousList.scrollTop : null;
    const questions = element("select", { id: "case-question", class: "case-picker" },
      ...row.questions.map(item => element("option", { value: item.name }, item.name)));
    questions.value = question.name;
    questions.addEventListener("change", () => context.choose({ question: questions.value, case: null, time: null, object: null }));
    rail.replaceChildren(element("h2", {}, "Evidence"),
      element("label", { class: "field-label", for: "case-question" }, "Question"),
      questions,
    );
    if (casePage) {
      const page = casePage;
      const listed = page.items.find(item => item.ref.offset === selected?.ref.offset);
      const list = element("ul", { class: "case-options" });
      const picker = element("select", { id: "case-selection", class: "case-picker case-narrow-picker" },
        element("option", { value: "" }, "Choose a case"));
      for (const item of page.items) {
        const id = `case-option-${item.ref.offset}`;
        const name = caseName(item);
        const choice = element("input", {
          id, type: "radio", name: "evidence-case", "aria-label": name, class: "visually-hidden",
          "aria-describedby": `${id}-answer`,
        });
        choice.checked = item === listed;
        choice.addEventListener("change", () => chooseCase(item));
        const note = [item.study, item.size].filter(Boolean).join(" · ");
        list.append(element("li", {},
          element("label", { class: "case-option", for: id, title: name }, choice,
            element("span", { class: "case-option-name" }, caseNames(item, 1)),
            element("span", { class: "case-option-index", "aria-hidden": "true" }, `#${item.ref.offset}`),
            element("span", { class: "case-option-answer", id: `${id}-answer` },
              element("span", { class: "value" }, item.text), element("span", { class: "case-muted" }, note)),
          )));
        picker.append(element("option", { value: item.ref.offset, title: `${name} · ${item.text}` }, caseName(item, 1)));
      }
      picker.value = listed?.ref.offset ?? "";
      picker.addEventListener("change", () => {
        const item = page.items.find(item => String(item.ref.offset) === picker.value);
        if (item) chooseCase(item);
      });
      const groups = element("div", { class: "case-list-rows", "data-page": listKey }, list);
      rail.append(
        page.orders.length > 1 && page.total > 1 ? orderPicker(page) : "",
        element("fieldset", { class: "case-list" }, element("legend", { class: "field-label" }, "Case"), groups),
        element("label", { class: "field-label case-narrow-label", for: "case-selection" }, "Case"), picker,
        ...(page.items.length < page.total ? pageControls(page, selected) : []),
      );
      const chosen = list.querySelector("input:checked")?.closest("li");
      groups.scrollTop = scrollTop ?? (chosen ? chosen.offsetTop - groups.offsetTop - groups.clientHeight / 2 : 0);
    } else if (question.cases.length && !casePageError) {
      rail.append(element("p", { class: "case-muted case-page-status", role: "status" }, "Reading cases…"));
    }
    if (casePageError) rail.append(element("div", { class: "case-page-status", role: "alert" },
      element("p", {}, casePageError.message), issueDetails(casePageError.issues)));
    if (focused?.startsWith("case-")) {
      const control = document.getElementById(focused);
      const chosen = [...rail.querySelectorAll("input:checked, #case-selection")].find(item => item.getClientRects().length);
      if (control && rail.contains(control) && !control.disabled) control.focus();
      else if (!control || rail.contains(control)) (chosen ?? questions).focus();
    }
  }

  function stopRequest() {
    pending?.abort();
    pending = new AbortController();
    return pending.signal;
  }

  function drawLegend(payload) {
    const { graph } = sceneFrame;
    legend.replaceChildren(
      ...(payload.topology.effects === null ? [element("span", { class: "legend-unavailable" }, "Case effects unavailable")] : []),
      ...(graph.scope ? [element("span", { class: "legend-load" }, `Observed load · ${graph.scope.kind} / ${graph.scope.address}`)] : []),
      ...([...graph.logical.edges, ...graph.physical.edges].some(edge => edge.cuts.length) ||
          [...graph.logical.nodes, ...graph.physical.nodes].some(node => node.tone === "failed")
        ? [element("span", { class: "legend-cut" }, "Down")] : []),
    );
    const labels = { nodes: "nodes", wires: "wires", physical: "physical objects", demands: "demands" };
    const { omitted } = payload.navigation;
    const counts = Object.entries(omitted).filter(([name, count]) => Object.hasOwn(labels, name) && count > 0)
      .map(([name, count]) => `${count} ${labels[name]} omitted`);
    const factsOmitted = Object.entries(omitted).some(([name, count]) => !Object.hasOwn(labels, name) && count > 0);
    const coverage = [...(neighborhood(payload) ? ["Focused topology", ...counts] : []),
      ...(factsOmitted ? ["More case evidence available"] : [])];
    if (coverage.length) legend.append(element("span", { class: "topology-coverage" }, coverage.join(" · ")));
    legend.hidden = !legend.childElementCount;
  }

  // scopeControl names the control that changed only the load scope of the open case.
  async function loadCase(selection, selected, options = {}, keepBrowser = false, scopeControl = null) {
    const initialActive = document.activeElement;
    focusController.intent({ reset: !keepBrowser });
    const signal = stopRequest();
    const oldFocus = neighborhood(detail) ? detail.navigation.focus : undefined;
    if (!keepBrowser) {
      clearCase();
      scopeChoice = null;
    }
    // A new frame of the open case keeps the chosen scope; a new case starts without one.
    const request = scopeChoice && !Object.hasOwn(options, "scope") ? { ...options, scope: scopeChoice } : options;
    requested = request;
    result.replaceChildren(element("h1", {}, outcome.name),
      element("p", { class: "case-muted", role: "status" }, "Opening case…"));
    loadingCase = true;
    focusController.render();
    const opening = row;
    try {
      const payload = await context.request("/case", {
        row_id: rowId, question: outcome.name, case_index: selected.ref.offset, ...request,
      }, { signal, opening });
      if (canonical(payload.ref) !== canonical(selected.ref)) {
        throw new Error("The returned case has a different identity.");
      }
      if (request.focus && canonical(request.focus) !== canonical(payload.navigation.focus)) {
        throw new Error("The returned object has a different identity.");
      }
      if (request.scope && canonical(request.scope) !== canonical(payload.loads.scope)) {
        throw new Error("The returned loads have a different scope.");
      }
      const activeBeforeDraw = document.activeElement;
      const moveFocus = keepBrowser && (activeBeforeDraw === initialActive ||
        !initialActive?.isConnected && activeBeforeDraw === document.body);
      const frameChanged = canonical(caseRequest?.focus ?? null) !== canonical(request.focus ?? null);
      detail = payload;
      caseRequest = request;
      scopeChoice = request.scope ?? null;
      const bounded = neighborhood(payload);
      const index = objectIndex(payload.topology, bounded);
      objects = index.objects;
      const focus = bounded ? payload.navigation.focus : undefined;
      if (!keepBrowser) {
        const demand = detail.demands.value?.find(item => item.demand === chosenDemand) ?? detail.demands.value?.[0];
        setFlow(demand ? { demand: demand.demand } : undefined, demand);
      }
      startCauses(payload);
      const nextFrame = caseSceneFrame(payload, index, chosenDemand, causeFacts, request.focus);
      useFlowEndpoints(nextFrame, verifiedFlow);
      if (keepBrowser && sceneFrame && !verifiedFlow?.leaf && !objects.has(objectKey("demand", chosenDemand))) {
        ({ sources: nextFrame.sources, destinations: nextFrame.destinations } = sceneFrame);
      }
      sceneFrame = nextFrame;
      drawLegend(payload);
      const focusChanged = canonical(oldFocus) !== canonical(focus);
      const reset = !drawingReady || bounded && focusChanged;
      diagrams.hidden = false;
      inspector.hidden = false;
      scene.render(sceneFrame, { reset });
      siteMap.show({ row: rowId, ...payload.ref }, bounded);
      readCauses();
      drawingReady = true;
      const initializeObjects = bounded && !objectBrowser;
      if (initializeObjects) objectBrowser = buildObjectBrowser();
      const resolved = Object.freeze({ row: rowId, ...selected });
      const initialPhysical = payload.causes.find(cause => cause.element.kind === "physical")?.element.address;
      const initialObject = initialPhysical == null ? null : objectKey("physical", initialPhysical);
      const object = bounded ? focus ? refKey(focus) : null
        : options.focus && !scopeControl ? refKey(options.focus)
        : objects.has(selection.object) ? selection.object : initialObject;
      if (options.focus && object && !scopeControl) {
        scene.pin(object);
        scene.select(keyRef(object), { reveal: true });
      }
      loadingCase = false;
      publishCase({ question: outcome.name, case: resolved, time: null, object });
      drawCase();
      if (objectScope === "related" && focusChanged) collectionDefaults("related");
      // Rows report membership in the frame of caseRequest.focus, so a new frame reads them again.
      if (bounded && (initializeObjects || frameChanged || keepBrowser && !options.focus && !scopeControl)) loadObjects();
      if (moveFocus) {
        const target = scopeControl ? document.getElementById(scopeControl)
          : options.focus ? objectDetails.querySelector("h3") : objectBrowser?.search;
        target?.focus({ preventScroll: true });
        target?.scrollIntoView({ block: "nearest" });
      } else if (keepBrowser && activeBeforeDraw !== document.body && activeBeforeDraw?.isConnected &&
          document.activeElement === document.body) {
        activeBeforeDraw.focus({ preventScroll: true });
      }
      context.status("");
    } catch (error) {
      if (signal.aborted) return;
      loadingCase = false;
      scopeChoice = caseRequest?.scope ?? null;
      if (keepBrowser && detail) drawCase();
      else { clearCase(); result.replaceChildren(element("h1", {}, "Unable to open case")); }
      result.append(element("div", { class: "case-diagnostic", role: "alert" },
        element("p", {}, error.message), issueDetails(error.issues)));
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", () => loadCase(context.selection, selected, request, keepBrowser, scopeControl),
        { once: true });
      result.append(retry);
      context.status("Case open failed", { error: true });
    } finally {
      if (requested === request) requested = undefined;
    }
  }

  function publishCase(patch) {
    publishing = true;
    context.select(patch);
    publishing = false;
  }

  async function restoreFocus(reply, gate, link) {
    const { opening, signal, isCurrent } = gate;
    const { case_question: question, case: coordinates, object, view, flow } = reply.selection;
    const nextOutcome = opening.questions.find(item => item.name === question);
    if (!nextOutcome) throw new Error("case_question · The checked question is unavailable.");
    const matches = item => canonical(item.ref) === canonical({ question, ...coordinates });
    // A list that is already read stays. Another question gets the page that holds the case.
    let page = link?.page ?? (nextOutcome === outcome ? casePage : null);
    let item = [...(page?.items ?? []), ...nextOutcome.cases].find(matches);
    if (!item || !page) {
      page = await context.request("/cases", {
        row_id: opening.id, question, case_index: coordinates.offset,
      }, { signal, opening });
      if (!isCurrent()) return false;
      item = page.items.find(matches);
    }
    if (!item) throw new Error("case · The requested case was not returned.");
    // Only a return from Timeline keeps the scope; a portable focus carries none.
    const scope = link?.scope ?? null;
    const request = { ...(object ? { focus: object } : {}), ...(scope ? { scope } : {}) };
    const payload = await context.request("/case", {
      row_id: opening.id, question, case_index: coordinates.offset, ...request,
    }, { signal, opening });
    if (!isCurrent()) return false;
    if (!matches(payload)) throw new Error("case · The returned case has a different identity.");
    if (object && canonical(payload.navigation.focus) !== canonical(object)) {
      throw new Error("object · The returned topology has a different focus.");
    }
    if (scope && canonical(payload.loads.scope) !== canonical(scope)) {
      throw new Error("scope · The returned loads have a different scope.");
    }
    const index = objectIndex(payload.topology, neighborhood(payload));
    const priorCauses = causeFacts;
    startCauses(payload);
    const frame = caseSceneFrame(payload, index, flow?.demand, causeFacts, request.focus);
    const reading = reply.flow_reading;
    useFlowEndpoints(frame, reading);
    const sceneResult = scene.restore({ frame, view, ref: object, camera: link?.camera });
    if (!["clear", "drawable", "details-only"].includes(sceneResult.status)) {
      causeFacts = priorCauses;
      const field = sceneResult.status === "invalid-view" ? "view" : "object";
      throw new Error(`${field} · The current scene cannot show this selection (${sceneResult.status}).`);
    }
    if (!link) pending?.abort();
    cancelCasePage();
    objectRequest?.abort();
    causeRequest?.abort();
    clearCaseList();
    outcome = nextOutcome;
    selectedCase = item;
    currentOffset = coordinates.offset;
    casePage = page;
    caseOrder = page.order;
    detail = payload;
    caseRequest = request;
    scopeChoice = scope;
    objects = index.objects;
    sceneFrame = frame;
    notice = null;
    drawingReady = true;
    loadingCase = false;
    setFlow(flow, reading);
    const initializeObjects = neighborhood(payload) && !objectBrowser;
    if (initializeObjects) objectBrowser = buildObjectBrowser();
    if (link?.search && objectBrowser) {
      objectScope = link.search.scope;
      objectBrowser.search.value = link.search.query;
      objectBrowser.kind.value = link.search.kind;
      objectBrowser.global = link.search.global;
    }
    diagrams.hidden = inspector.hidden = false;
    siteMap.show({ row: opening.id, ...payload.ref }, neighborhood(payload));
    publishCase({ question, case: { row: opening.id, ...item }, time: null,
      object: object ? refKey(object) : null, caseLink: null });
    readCauses();
    drawLegend(payload);
    drawRail(outcome, item);
    drawCase();
    if (objectBrowser && neighborhood(payload)) loadObjects();
    return true;
  }

  async function returnFromTime(link, signal) {
    const opening = link.record;
    if (row !== opening) throw new Error("The run changed. Reopen it from Project.");
    const { question, ...coordinates } = link.selection.ref;
    const reply = { selection: { case_question: question, case: coordinates, view: link.view,
      object: link.object ? keyRef(link.object) : null, flow: link.flow }, flow_reading: link.reading };
    const isCurrent = () => !signal.aborted && row === opening && context.isCaseOpening(opening);
    if (await restoreFocus(reply, { opening, signal, isCurrent }, link) && isCurrent()) {
      focusController.showTime(link.confirmed, link.instantText);
      if (document.activeElement === root.closest("main")) focusController.focusTimeline();
    }
  }

  function showQuestion(selection) {
    const priorOutcome = outcome;
    outcome = row.questions.find(question => question.name === selection.question) ?? row.questions[0];
    if (!outcome) {
      stopRequest();
      clearCase();
      rail.replaceChildren();
      const missing = missingSimulation(row);
      result.replaceChildren(caseError(row.row ?? "No questions", missing ?? row.reason ?? "No questions were recorded.",
        missing ? row.issues.filter(issue => issue.rule !== "missing-sim") : row.issues));
      return;
    }
    if (priorOutcome !== outcome) clearCaseList();
    let selected;
    const requested = selection.case;
    // The row holds the first cases of a question, and every case of a short one.
    const known = [...(casePage?.items ?? []), ...outcome.cases];
    // Without a choice the first case of the list opens: the greatest loss of a placement.
    const first = !requested && (outcome.case_count ?? outcome.cases.length) > 1;
    let wanted;
    if (requested?.row === rowId && requested.ref?.question === outcome.name) {
      selected = known.find(item => canonical(item.ref) === canonical(requested.ref)) ??
        (outcome.cases_paged ? requested : undefined);
      wanted = selected?.ref.offset;
    } else if (requested?.row === rowId && requested.question === outcome.name) {
      wanted = requested.offset;
      selected = known.find(item => item.ref.offset === wanted);
    } else if (requested?.ref) {
      selected = !outcome.cases_paged && correspondingCase(outcome.cases, requested);
      wanted = selected?.ref?.offset;
      if (!selected) notice = "The selected case has no unique match in this variant. Choose a case.";
    } else if (!requested && !first) {
      selected = outcome.cases[0];
    }
    if (first) {
      loadCasePage({}, true);
    } else if (priorOutcome !== outcome && outcome.cases.length) {
      const held = wanted >= 0 && wanted < (outcome.case_count ?? outcome.cases.length);
      if (held && !selected) loadCasePage({ case_index: wanted }, true);
      else listCases(held ? { case_index: wanted } : {});
    }
    selectedCase = selected;
    if (!selected || priorOutcome !== outcome || currentOffset !== selected.ref.offset) {
      drawRail(outcome, selected);
    }
    if (selected) {
      notice = null;
      if (priorOutcome === outcome && currentOffset === selected.ref.offset) {
        if (detail) { drawInspector(); focusController.render(); }
        return;
      }
      currentOffset = selected.ref.offset;
      loadCase(selection, selected);
      return;
    }
    currentOffset = null;
    stopRequest();
    clearCase();
    const missing = missingSimulation({ questions: [outcome] });
    const text = missing ?? outcome.reason ?? notice ?? (outcome.time_studies.length
      ? "This question records a time study." : first ? "Opening the first case…" : "Choose a case to open its evidence.");
    result.replaceChildren(caseError(outcome.name, text,
      missing ? outcome.issues.filter(issue => issue.rule !== "missing-sim") : outcome.issues));
    const time = outcome.shown_run;
    if (time && context.hasView("timeline")) {
      const timeline = element("button", { class: "action", type: "button" }, "Open timeline");
      timeline.addEventListener("click", () => context.navigate("timeline", {
        question: outcome.name, case: null, time, object: null,
      }));
      result.append(timeline);
    }
  }

  async function update(selection) {
    if (publishing) return;
    if (revoked && rowId === selection.row) return;
    const announced = context.project?.rows.find(item => item.id === selection.row);
    if ((context.project === project || row && recordKey(announced) === recordKey(row)) && selection.row === rowId) {
      project = context.project;
      if (row) showQuestion(selection);
      return;
    }
    project = context.project;
    scene.clearPins();
    revoked = false;
    rowId = selection.row;
    row = null;
    outcome = null;
    clearCaseList();
    selectedCase = null;
    currentOffset = null;
    drawingReady = false;
    setFlow();
    notice = null;
    const signal = stopRequest();
    clearCase();
    rail.replaceChildren();
    if (!rowId) {
      if (project?.job?.status === "running" || project?.job?.status === "cancelling") {
        result.replaceChildren(
          element("h1", {}, "Preparing evidence"),
          element("p", { class: "case-muted" }, "Results appear after publication."),
        );
      } else {
        result.replaceChildren(caseError("No runs open", "Open a published run in Project."));
      }
      context.status("");
      return;
    }
    result.replaceChildren(element("p", { class: "case-muted", role: "status" }, "Opening run…"));
    const link = selection.caseLink;
    try {
      const payload = await context.request(`/rows/${encodeURIComponent(rowId)}`, undefined,
        { signal, opening: link?.record });
      if (payload.id !== rowId || announced?.content_sha256 && announced.content_sha256 !== payload.content_sha256) {
        throw new Error("The returned run is a different checked publication. Reopen the run.");
      }
      row = payload;
      timeInfo = timeContext();
      if (link) {
        await returnFromTime(link, signal);
        return;
      }
      showQuestion(context.selection);
    } catch (error) {
      if (signal.aborted) return;
      if (error.openingLost) {
        invalidateEvidence("Unable to open run", error);
        return;
      }
      result.replaceChildren(caseError("Unable to open run", error.message, error.issues));
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", () => { rowId = undefined; update(context.selection); }, { once: true });
      result.append(retry);
      context.status("Run open failed", { error: true });
    }
  }

  root.addEventListener("keydown", event => {
    if (event.key === "Escape" && context.selection.object) {
      cancelCasePage();
      clearObject();
      event.preventDefault();
    }
  }, { signal: context.signal });
  // A replaced project opens its selection afresh, even when the row id is the same.
  context.on("project", () => { rowId = undefined; });
  context.onSelectionChange(update);
  context.onRecordLost(error => invalidateEvidence("Run no longer available", error));
  update(context.selection);
  return () => {
    pending?.abort();
    clearCaseList();
    objectRequest?.abort();
  };
}
