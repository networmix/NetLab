// Plays orders of actions and replies against the client modules of the folder given first; prints what arrived.
import { heldTransport, settle } from "./client_page.mjs";
import { readFileSync, writeFileSync } from "node:fs";

const [modules] = process.argv.slice(2);
const given = readFileSync(0, "utf8");
const { project, reads } = JSON.parse(given);
// A reader in place of the project page takes the same context.
writeFileSync(`${modules}/reader.js`, "export const mount = (_, context) => { globalThis.context = context; };");
const app = readFileSync(`${modules}/app.js`, "utf8");
writeFileSync(`${modules}/app-reader.js`, app.replace('"./project.js"', '"./reader.js"'));
const { createWorkspace } = await import(`${modules}/app-reader.js`);

// A read is sent, a person does something else, and then the reply arrives.
async function overtaken(path, body, act) {
  const transport = heldTransport(asked => path === asked ? { path } : project);
  createWorkspace(document, transport).open(project);
  const { context } = globalThis;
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
  for (const [path, body] of reads) orders[name][JSON.stringify([path, body])] = await overtaken(path, body, act);
}
console.log(JSON.stringify({ orders }));
process.exit(0);
