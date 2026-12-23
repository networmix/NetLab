// Selects parts of the site map of the modules in the folder given first, moves it on; prints what is marked.
import { heldTransport } from "./client_page.mjs";

const [modules, , plays] = process.argv.slice(2);
const { createSiteMap } = await import(`${modules}/sites.js`);

async function played({ views, steps }) {
  const transport = heldTransport((_, { offset }) => views[offset]);
  const life = new AbortController();
  const sites = createSiteMap({
    signal: life.signal, onSelect() {}, stand() {},
    read: (target, withMap) => transport.request("/sites", { ...target, withMap }),
  });
  const canvas = sites.root.querySelector(".site-canvas"), picker = sites.root.querySelector(".object-picker");
  Object.assign(canvas, { clientWidth: 900, clientHeight: 420 });
  const click = key => {
    const event = new Event("click");
    Object.defineProperty(event, "target", { value: canvas.querySelectorAll("[data-key]").find(item => item.dataset.key === key) });
    canvas.dispatchEvent(event);
  };
  const shown = [];
  for (const [act, value, name] of steps) {
    if (act === "show") { sites.show({ row: name, offset: value }, true); await transport.release(); }
    else if (act === "present") sites.present(views[value], true);
    else if (act === "click") click(value);
    else if (act === "choose") { picker.value = picker.options.find(item => item.textContent.startsWith(value)).value; picker.dispatchEvent(new Event("change")); }
    else if (act === "demand") sites.root.querySelector(".site-losses").querySelectorAll("button")[value].dispatchEvent(new Event("click"));
    else if (act === "width") { canvas.clientWidth = value; sites.present(views[0], true); }
    shown.push({
      facts: sites.root.querySelector(".site-facts").textContent,
      picked: canvas.querySelectorAll("[data-selected]").map(item => item.querySelector("title").textContent.split("\n")[0]),
      waiting: !sites.root.querySelector("[role=\"status\"]").hidden,
      demands: canvas.querySelectorAll(".site-loss").map(item => item.getAttribute("d")),
      lost: canvas.querySelectorAll(".site-lost").map(item => ({ radius: Number(item.getAttribute("r")),
        at: [item.getAttribute("cx"), item.getAttribute("cy")].join(" "),
        name: item.querySelector("title")?.textContent ?? null })),
    });
  }
  return shown;
}

const result = [];
for (const play of JSON.parse(plays)) result.push(await played(play));
console.log(JSON.stringify(result));
process.exit(0);
