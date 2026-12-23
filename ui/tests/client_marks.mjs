// Selects a route on the site map of the modules in the folder given first, then edits the network; prints each view.
import "./client_page.mjs";

const [modules, given] = process.argv.slice(2);
const { createSiteMap } = await import(`${modules}/sites.js`);
const [before, after] = JSON.parse(given);
const sites = createSiteMap({ signal: new AbortController().signal, onSelect() {}, stand() {} });
const canvas = sites.root.querySelector(".site-canvas");
Object.assign(canvas, { clientWidth: 900, clientHeight: 420 });
const shown = () => ({
  facts: sites.root.querySelector(".site-facts").textContent,
  picked: canvas.querySelectorAll("[data-selected]").map(item => item.dataset.key),
});

sites.present(before, true);
const steps = [shown()];
const event = new Event("click");
Object.defineProperty(event, "target", { value: canvas.querySelectorAll("[data-key]").find(item => item.dataset.key === "route:0") });
canvas.dispatchEvent(event);
steps.push(shown());
sites.present(after, true);
steps.push(shown());
console.log(JSON.stringify(steps));
process.exit(0);
