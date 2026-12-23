// Moves the site map of the modules in the folder given first from case to case; prints what each step shows.
import { readFileSync } from "node:fs";
import { heldTransport, settle } from "./client_page.mjs";

const [modules, recorded] = process.argv.slice(2);
const { createSiteMap } = await import(`${modules}/sites.js`);
const { views } = JSON.parse(readFileSync(recorded, "utf8"));
const life = new AbortController();

async function played(steps) {
  const asked = [], opened = [];
  const transport = heldTransport((_, { offset, withMap }) => {
    const { map, ...view } = views[offset];
    return withMap ? { ...view, map } : view;
  });
  const sites = createSiteMap({
    signal: life.signal,
    read: (target, withMap) => { asked.push([target.row, target.offset, withMap]); return transport.request("/sites", { ...target, withMap }); },
    onSelect: ref => opened.push(ref),
    stand() {},
  });
  const part = name => sites.root.querySelector(name);
  const seen = () => ({
    facts: part(".site-facts").textContent,
    buttons: part(".site-facts").querySelectorAll("button").length,
    choices: part(".object-picker").options.length,
    label: part(".site-canvas").getAttribute("aria-label"),
    drawn: part(".site-canvas").childNodes.length,
    waiting: !part("[role=\"status\"]").hidden,
  });
  const shown = [];
  for (const step of steps) {
    if (step === "reply") await transport.release();
    else if (step === "fail") { transport.waiting.shift().reject(new Error("No reply")); await settle(); }
    else if (step === "clear") sites.clear();
    else if (step === "click") part(".site-canvas").dispatchEvent(new Event("click"));
    else sites.show({ row: step[0], offset: step[1] }, true);
    shown.push(seen());
  }
  return { shown, asked, opened };
}

const result = {};
for (const [name, steps] of Object.entries(JSON.parse(process.argv[4]))) result[name] = await played(steps);
console.log(JSON.stringify(result));
process.exit(0);
