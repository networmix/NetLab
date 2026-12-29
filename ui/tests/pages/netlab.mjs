// NetLab's answer about a text, for the tests of the editing modules. NETLAB_PYTHON names a Python that has NetLab.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { after } from "node:test";
import { fileURLToPath } from "node:url";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";

const script = fileURLToPath(new URL("network_view.py", import.meta.url));
let reader = null;
const waiting = [];

function start() {
  reader = spawn(process.env.NETLAB_PYTHON ?? "python3", [script], { stdio: ["pipe", "pipe", "inherit"] });
  createInterface({ input: reader.stdout }).on("line", line => waiting.shift().resolve(JSON.parse(line)));
  reader.on("exit", code => {
    reader = null;
    for (const one of waiting.splice(0)) one.reject(new Error(`The reader ended with ${code}`));
  });
}
after(() => reader?.stdin.end());

function ask(question) {
  if (!reader) start();
  return new Promise((resolve, reject) => {
    waiting.push({ resolve, reject });
    reader.stdin.write(`${JSON.stringify(question)}\n`);
  });
}

/** What the workspace answers about a text for drawing it, or { refused } with NetLab's reasons. */
export const drawing = text => ask(text);

/** The network of a text as the edits read it, or { refused }. */
export async function check(text) {
  const answer = await drawing(text);
  return answer.refused ? answer : modelView(answer, new Draft(text));
}

/** The fields of the model language, as the page gets them. */
export const languageFields = () => ask({ fields: true });

/** The parameters of the Census step: { files, options, settings }, the last as a JSON schema. */
export const censusStep = () => ask({ census: true });

/** The network that the steps of a recipe make, as NetLab-TopoGen runs them, or { refused }. */
export async function generated(text) {
  const answer = await ask({ recipe: text });
  return answer.refused ? answer : modelView(answer, new Draft(text));
}

/** The network of a recipe or a study that adds other files, { name: text }, or { refused }. */
export async function joined(text, files) {
  const answer = await ask({ text, files });
  return answer.refused ? answer : modelView(answer, new Draft(text));
}

/** The rows of a study file as { rows }, or { refused }. */
export const studied = text => ask({ study: text });
/** What the first question of a study delivers in each of its rows, or { refused }. */
export const delivered = text => ask({ delivered: text });
export const reportChoices = text => ask({ reportChoices: text });

/** What differs between the models of two texts, as netlab_model.changes tells it, or { refused }. */
export const compare = (before, after) => ask([before, after]);
/** Cable sequences from the public SDK for the accepted draft. */
export const cableRoutes = (text, source, destination) => ask({ text, source, destination });
/** The network of a text that NetLab has to accept. */
export async function accepted(text) {
  const seen = await check(text);
  assert.equal(seen.refused, undefined, `${seen.refused}\n${text}`);
  return seen;
}
export const model = name => readFileSync(new URL(`models/${name}.yaml`, import.meta.url), "utf8");
