// NetLab's answer about a text, for the tests of the editing modules. NETLAB_PYTHON names a Python that has NetLab.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { after } from "node:test";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("network_view.py", import.meta.url));
let reader = null;
const waiting = [];

function start() {
  reader = spawn(process.env.NETLAB_PYTHON ?? "python3", [script], { stdio: ["pipe", "pipe", "inherit"] });
  createInterface({ input: reader.stdout }).on("line", line => waiting.shift().resolve(JSON.parse(line)));
  reader.on("exit", code => { for (const one of waiting) one.reject(new Error(`The reader ended with ${code}`)); });
}
after(() => reader?.stdin.end());

/** The network of a text, or { refused } with NetLab's reasons. */
export function check(text) {
  if (!reader) start();
  return new Promise((resolve, reject) => {
    waiting.push({ resolve, reject });
    reader.stdin.write(`${JSON.stringify(text)}\n`);
  });
}
/** The network of a text that NetLab has to accept. */
export async function accepted(text) {
  const seen = await check(text);
  assert.equal(seen.refused, undefined, `${seen.refused}\n${text}`);
  return seen;
}
export const model = name => readFileSync(new URL(`models/${name}.yaml`, import.meta.url), "utf8");
