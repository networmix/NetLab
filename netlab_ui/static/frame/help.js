// The Help panel. Its guides are help.txt of the frame and of each page, and the metrics have the texts of their tooltips.
import { metrics } from "../metrics/text.js";
import { button, element, focusOn, input } from "./controls.js";
import { hideTip, onHelp, rich } from "./tips.js";
import { text } from "./text.js";

const words = text.help;

/** The topics of a help.txt: "# Title {id}" and what follows it. */
export function readTopics(said) {
  return said.split(/^# /m).slice(1).map(part => {
    const [first, ...lines] = part.split("\n"), [, title, id] = /^(.*?) \{(\S+)\}$/.exec(first);
    return { id, title, group: "guides", words: part, lines };
  });
}

/** The parts of a topic: headings, paragraphs, lists and code. A paragraph and an item stand on one line each. */
export function readParts(lines) {
  const parts = [];
  let code = null;
  for (const line of lines) {
    if (line === "```") { if (code) code = null; else parts.push(code = { is: "code", lines: [] }); continue; }
    if (code) { code.lines.push(line); continue; }
    const item = /^(-|\d+\.) (.*)/.exec(line), kind = item && (item[1] === "-" ? "ul" : "ol");
    if (item && parts.at(-1)?.is === kind) parts.at(-1).lines.push(item[2]);
    else if (item) parts.push({ is: kind, lines: [item[2]] });
    else if (line.startsWith("## ")) parts.push({ is: "h3", lines: [line.slice(3)] });
    else if (line.trim()) parts.push({ is: "p", lines: [line] });
  }
  return parts;
}

function drawn({ is, lines }) {
  if (is === "code") return element("pre", {}, lines.join("\n"));
  if (is === "ul" || is === "ol") return element(is, {}, ...lines.map(line => element("li", {}, ...rich(line))));
  return element(is, {}, ...rich(lines[0]));
}

function body(topic) {
  if (topic.lines) return readParts(topic.lines).map(drawn);
  return [element("dl", {}, ...metrics().flatMap(one => [element("dt", {}, one.name),
    element("dd", {}, element("p", {}, one.shows), element("p", { class: "note" }, one.computed))]))];
}

/** Help over the given files with topics. */
export function createHelp(files, { changed, fallback }) {
  let topics = null, panel = null, opener = null;
  async function load() {
    if (topics) return;
    const said = await Promise.all(files.map(async file => (await fetch(file)).text()));
    topics = said.flatMap(readTopics);
    topics.push({ id: "metrics", title: words.metrics, group: "metrics", words: JSON.stringify(metrics()) });
  }

  function remove() {
    panel?.remove();
    panel = null;
  }
  /** The focus goes back to the control that opened Help. */
  function close() {
    if (!panel) return;
    remove();
    changed();
    if (!opener || focusOn(opener) !== document.activeElement) fallback();
  }

  /** Opens a topic, or the list of them. `from` is the control that asks for it. */
  async function open(id, from = document.activeElement) {
    await load();
    if (!panel?.contains(from)) opener = from;
    remove();
    const box = input({ type: "search", placeholder: words.find, "aria-label": words.find });
    const page = element("div", { class: "help-body" });
    const head = element("div", { class: "help-head" }, element("h2", {}, words.title), box,
      button("×", close, { class: "close", "aria-label": text.close }));
    panel = element("aside", { class: "help", "aria-label": words.title, tabindex: "-1" }, head, page);
    const list = query => {
      const found = topics.filter(one => one.words.toLowerCase().includes(query));
      const groups = ["guides", "metrics"].map(group => [group, found.filter(one => one.group === group)]);
      page.replaceChildren(...groups.filter(([, all]) => all.length).map(([group, all]) => element("section", {},
        element("h3", {}, words[group]), ...all.map(one => button(one.title, () => show(one, query), { class: "help-link" })))),
      found.length ? "" : element("p", { class: "note" }, words.nothing));
    };
    const show = (topic, query = "") => {
      page.replaceChildren(button(`‹ ${words.back}`, () => list(query), { class: "quiet" }),
        element("article", {}, element("h2", {}, topic.title), ...body(topic)));
      page.scrollTop = 0;
      const found = query && [...page.querySelectorAll("dt, p, li")].find(node => node.textContent.toLowerCase().includes(query));
      if (!found) return;
      found.classList.add("found-text");
      found.scrollIntoView({ block: "center" });
    };
    box.addEventListener("input", () => list(box.value.trim().toLowerCase()));
    document.body.append(panel);
    hideTip();
    changed();
    const topic = topics.find(one => one.id === id);
    if (topic) { show(topic); panel.focus(); } else { list(""); box.focus(); }
  }

  document.addEventListener("keydown", event => {
    if (!panel || event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    close();
  }, true);
  onHelp(open);
  return { open, close, get shown() { return panel !== null; }, toggle: (id, from) => panel ? close() : open(id, from) };
}
