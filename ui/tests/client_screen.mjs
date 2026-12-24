// Opens a screen with recorded answers and the modules of the folder given first. It prints what the asked parts of the
// screen say before and after a press, where their links lead, and what the screen requested.
import { settle } from "./client_page.mjs";

const [modules, given] = process.argv.slice(2);
const { screen, state, answers, parts, press } = JSON.parse(given);
const { openScreens } = await import(`${modules}/screens.js`);
const { readLink, writeLink } = await import(`${modules}/link.js`);
const { mount } = await import(`${modules}/${screen}.js`);

const header = document.createElement("header");
header.classList.add("workspace-header");
const brand = document.createElement("div");
brand.classList.add("workspace-brand");
header.append(brand);
document.body.append(header);
Object.assign(window, { setTimeout, clearTimeout, history: { replaceState: (_, __, hash) => { window.location.hash = hash; } } });
window.location = { origin: "http://127.0.0.1", hash: writeLink(screen, state) };

const requests = [];
const transport = { async request(_, body) {
  requests.push(body);
  return structuredClone(answers[body.map ? "map" : "first"]);
} };
openScreens(document, transport, [{ id: screen, mount }]);
const main = document.querySelector("#workspace-main");
const settled = async () => { for (let i = 0; i < 10; i += 1) await settle(); };
const shown = () => Object.fromEntries(Object.entries(parts).map(([name, selector]) => [name, main.querySelectorAll(selector).map(item => item.textContent)]));
await settled();
const before = shown();
if (press) main.querySelectorAll("button").find(item => item.getAttribute("aria-label") === press).dispatchEvent(new Event("click"));
await settled();
const cases = main.querySelectorAll("a").filter(item => item.textContent === "Case with no failure").map(item => readLink(item.getAttribute("href")).state);
console.log(JSON.stringify({ before, after: shown(), requests, cases }));
process.exit(0);
