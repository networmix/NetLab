// Opens a screen with recorded answers and the modules of the folder given first. It prints what the asked parts of the
// screen say before and after a press, where their links lead, and what the screen requested.
import { settle } from "./client_page.mjs";

const [modules, given] = process.argv.slice(2);
const { screen, state, answers, parts, press, nextState, followPrepared } = JSON.parse(given);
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
const preparations = [];
let opened;
let answer = answers.first;
const transport = { async request(path, body, { signal } = {}) {
  if (path === "/screens/prepare-case") {
    preparations.push({ body, signal });
    return new Promise(() => {});
  }
  requests.push(body);
  return structuredClone(body.map ? answers.map : answer);
} };
const screens = [{ id: screen, mount }];
if (followPrepared) screens.push({ id: "case", mount: () => ({ update(state) { opened = state; } }) });
openScreens(document, transport, screens);
const main = document.querySelector("#workspace-main");
const settled = async () => { for (let i = 0; i < 10; i += 1) await settle(); };
const shown = () => Object.fromEntries(Object.entries(parts).map(([name, selector]) => [name, main.querySelectorAll(selector).map(item => item.textContent)]));
await settled();
const before = shown();
if (press) main.querySelectorAll("button").find(item => item.getAttribute("aria-label") === press).dispatchEvent(new Event("click"));
if (nextState) {
  answer = answers.next;
  window.location.hash = writeLink(screen, nextState);
  window.dispatchEvent(new Event("hashchange"));
}
await settled();
const after = shown();
const cases = main.querySelectorAll("a").filter(item => item.textContent === "Case with no failure").map(item => readLink(item.getAttribute("href")).state);
if (followPrepared) {
  const { body } = preparations.at(-1);
  const href = main.querySelectorAll("a").map(item => item.getAttribute("href")).find(href => {
    const target = readLink(href);
    return target?.screen === "case" && JSON.stringify(target.state.ref) === JSON.stringify(body.ref);
  });
  if (!href) throw new Error("The prepared case link is missing");
  window.location.hash = href;
  window.dispatchEvent(new Event("hashchange"));
  await settled();
}
const prepared = preparations.map(({ body, signal }) => ({ body, replaced: signal.aborted }));
window.dispatchEvent(new Event("pagehide"));
prepared.forEach((item, index) => { item.closed = preparations[index].signal.aborted; });
console.log(JSON.stringify({ before, after, requests, cases, prepared, opened }));
process.exit(0);
