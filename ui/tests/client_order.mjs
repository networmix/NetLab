// Plays orders of actions and replies against the client modules of the folder given first; prints what was shown.
import { readFileSync } from "node:fs";
import { heldTransport, settle } from "./client_page.mjs";

const [modules, recorded] = process.argv.slice(2);
const { createWorkspace } = await import(`${modules}/app.js`);
const { mount } = await import(`${modules}/cases.js`);
const { project, row, cases, opened, views } = JSON.parse(readFileSync(recorded, "utf8"));
const main = document.querySelector("#workspace-main");
const quiet = { id: "project", label: "Project", mount() {} };
const change = control => control.dispatchEvent(new Event("change"));

function open(views, transport) {
  const workspace = createWorkspace(document, [quiet, ...views], transport);
  workspace.setProject(project);
  return workspace;
}

function explorer() {
  const transport = heldTransport(path => path.startsWith("/rows/") ? row
    : { "/cases": cases, "/case": opened, "/sites": views[opened.ref.offset], "/project": project }[path]);
  let context;
  open([{ id: "cases", label: "Case", mount: (root, given) => mount(root, context = given) }], transport).navigate("cases");
  return { transport, context };
}

// Whether the site map stands before the drawing of a case, which is the one with a legend at its end.
const mapLeads = () => {
  const parts = main.querySelector(".case-diagrams").children;
  return parts.indexOf(main.querySelector(".site-map")) < parts.indexOf(main.querySelector(".topology-legend"));
};
const shown = () => main.querySelector(".case-result").textContent;
const picker = () => document.getElementById("case-selection");
const atCase = ({ path }) => path === "/case";

// A person picks the case that the page is already opening.
async function pickedAgain() {
  const { transport } = explorer();
  await transport.release(atCase);
  picker().value = String(opened.ref.offset);
  change(picker());
  await transport.release();
  return { shown: shown(), leads: mapLeads(), reads: transport.sent.filter(path => path === "/case").length };
}

// A person picks the run that the page is already opening.
async function runPickedAgain() {
  const { transport, context } = explorer();
  context.choose({ row: row.id });
  await transport.release();
  return { shown: shown(), reads: transport.sent.filter(path => path === "/case").length };
}

// A read is sent, a person does something else, and then the reply arrives.
async function overtaken(path, body, act) {
  const transport = heldTransport(asked => path === asked ? { path } : project);
  let context;
  open([{ id: "reader", label: "Reader", mount: (_, given) => { context = given; } }], transport).navigate("reader");
  const operation = new AbortController();
  const reply = context.request(path, body, { signal: operation.signal })
    .then(({ path: read }) => `reply ${read}`, error => error.superseded ? "superseded" : error.name);
  act(context, operation);
  await transport.release();
  await settle();
  return reply;
}

const command = context => context.command();
const leave = (context, operation) => { context.command(); operation.abort(); };
const orders = {};
for (const [name, act] of Object.entries({ command, leave })) {
  orders[name] = {};
  for (const [path, body] of JSON.parse(process.argv[4])) orders[name][JSON.stringify([path, body])] = await overtaken(path, body, act);
}
console.log(JSON.stringify({ case: await pickedAgain(), run: await runPickedAgain(), orders }));
process.exit(0);
