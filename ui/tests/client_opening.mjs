// Opens files of a project with the modules of the folder given first; prints what the status line says meanwhile.
import { readFileSync } from "node:fs";
import { heldTransport, settle } from "./client_page.mjs";

const [modules, recorded] = process.argv.slice(2);
const { createWorkspace } = await import(`${modules}/app.js`);
const { mount } = await import(`${modules}/project.js`);
const { project, row } = JSON.parse(readFileSync(recorded, "utf8"));
const files = ["model", "run"].map(kind => ({ id: kind, kind, name: `late.${kind}` }));
const transport = heldTransport(path => path === "/open" ? project : row);
const workspace = createWorkspace(document, [{ id: "project", label: "Project", mount }], transport);
workspace.setProject({ ...project, files });
workspace.navigate("project");
await transport.release();

const line = document.querySelector("#workspace-status");
const status = () => line.hidden ? "" : line.textContent;
const page = document.documentElement;
const button = name => (name.startsWith("late") ? page.querySelector(".project-sidebar") : page).querySelectorAll("button").find(item => item.textContent === name);
const click = name => button(name).dispatchEvent(new Event("click"));
const shown = {};
for (const { name, kind } of files) {
  click(name);
  await settle();
  const waiting = status();
  await new Promise(resolve => setTimeout(resolve, 1100));
  const later = status();
  click("Cancel opening");
  transport.waiting.shift().reject(Object.assign(new Error("Cancelled"), { name: "AbortError" }));
  await settle();
  shown[kind] = [waiting, later, status()];
}
click("late.run");
await settle();
await transport.release();
shown.opened = status();
console.log(JSON.stringify(shown));
process.exit(0);
