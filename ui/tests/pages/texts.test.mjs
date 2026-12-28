// The words of the pages. A page shows names, values and questions. Explanations are in tooltips and in Help.
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import { readParts, readTopics } from "../../../netlab_ui/static/frame/help.js";
import { metrics, metricText } from "../../../netlab_ui/static/metrics/text.js";
import { pages } from "../../../netlab_ui/static/pages/index.js";

const root = new URL("../../../netlab_ui/static/", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const under = folder => readdirSync(new URL(folder, root), { recursive: true }).map(name => `${folder}${name}`);
const code = under("").filter(name => name.endsWith(".js"));

/** Every text of a module with its path. A text that takes values is called with some. */
function said(group, path = []) {
  return Object.entries(group).flatMap(([key, value]) => typeof value === "string" ? [[[...path, key].join("."), value]]
    : typeof value === "function" ? [[[...path, key].join("."), String(value("x"))]] : said(value, [...path, key]));
}
const modules = await Promise.all(code.filter(name => /^(frame|map|pages\/\w+)\/text\.js$/.test(name)).map(async name => [name, (await import(new URL(name, root))).text]));

test("a text on a page is one name, value or sentence", () => {
  assert.equal(modules.length, 2 + pages.length);
  const long = modules.flatMap(([name, text]) => said(text).filter(([key, value]) => /[.?!]\s+\S/.test(value) && !key.startsWith("start.")).map(([key]) => `${name}: ${key}`));
  assert.deepEqual(long, []);
});

test("every text is used beside its module or in the pages that share it", () => {
  const unused = modules.flatMap(([name, text]) => {
    const folder = name.replace("text.js", ""), near = code.filter(one => one !== name && (one.startsWith(folder) || folder === "frame/")).map(read).join("\n");
    return Object.entries(text).flatMap(([key, value]) => {
      const inner = typeof value === "object" && !Array.isArray(value) && !new RegExp(`(text|words|shared)\\.${key}\\[|\\(text\\.${key}\\)|= text\\.${key}[,;]`).test(near) ? Object.keys(value).map(one => `${key}\\.${one}`) : [key];
      return inner.filter(one => !new RegExp(`\\.${one}\\b`).test(near) && !(key === "help" && new RegExp(`words\\.${one.split(".").at(-1)}\\b`).test(near)));
    }).map(key => `${name}: ${key}`);
  });
  assert.deepEqual(unused, []);
});

/** A sentence, or more words than a label has. The page itself is read by short-labels in ui/tests/browser_smoke.py. */
const long = said => /\p{L}{2,}[.!](\s|$)/u.test(said) || said.split(/\s+/).filter(word => /\p{L}/u.test(word)).length > 6;

test("CSS and the attribute title hold no explanation, because it belongs in a tooltip", () => {
  // Titles that the code puts together from values are not read here.
  const css = under("").filter(name => name.endsWith(".css")).flatMap(name => [...read(name).matchAll(/content:\s*(["'])(.*?)\1/g)].filter(one => /\p{L}{2}/u.test(one[2])).map(one => `${name}: ${one[2]}`));
  assert.deepEqual(css, []);
  const titles = modules.flatMap(([name, text]) => code.filter(one => one !== name && one.startsWith(name.replace("text.js", ""))).flatMap(file => {
    const source = read(file), roots = new Map([["text", text]]);
    for (const [, short, path] of source.matchAll(/(\w+) = text\.([\w.]+)[,;]/g)) roots.set(short, path.split(".").reduce((group, key) => group?.[key], text));
    return [...source.matchAll(/\btitle: (?:"([^"]*)"|(\w+)\.([\w.]+))/g)].flatMap(([, plain, root, path]) => {
      const found = plain ?? path.split(".").reduce((group, key) => group?.[key], roots.get(root)), one = typeof found === "function" ? found("x") : found;
      return typeof one === "string" && long(one) ? [`${file}: ${one}`] : [];
    });
  }));
  assert.deepEqual(titles, []);
  assert.ok(long("The path starts here.") && long("one two three four five six seven") && !long("Median · 3 of 5 runs"));
});

test("a text about a share takes the share that the report has chosen", () => {
  const { name, shows } = metricText("bw_at", 0.999);
  assert.equal(name, "Bandwidth at 99.9% (BW@99.9%)");
  assert.match(shows, /^At least 99\.9% of cases/);
  assert.equal(metricText("stretch", 0.95).name, "Path stretch (p95)");
  assert.throws(() => metricText("cost_reliable"), /needs its share/);
  assert.throws(() => metricText("unknown"), /No text/);
  const numbers = metrics().map(one => one.id).filter(id => {
    try { return /\d/.test(Object.values(metricText(id)).join(" ").replace(id, "").replaceAll("100%", "")); } catch { return false; }
  });
  assert.deepEqual(numbers, []);
});

test("each page has its files, and Help has a topic for each page", () => {
  const topics = ["frame", ...pages.map(one => `pages/${one.id}`)].flatMap(folder => readTopics(read(`${folder}/help.txt`)));
  const ids = topics.map(one => one.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const { id } of pages) {
    for (const file of ["page.js", "page.css", "text.js", "help.txt"]) assert.ok(existsSync(new URL(`pages/${id}/${file}`, root)), `${id}/${file}`);
    assert.ok(ids.includes(id), id);
  }
  for (const topic of topics) assert.ok(topic.title && readParts(topic.lines).length, topic.id);
  const asked = code.flatMap(name => [...read(name).matchAll(/topic: "(\w+)"/g)].map(one => one[1]));
  for (const id of asked) assert.ok([...ids, "metrics"].includes(id), id);
});

test("Help reads headings, lists and code", () => {
  const parts = readParts(["One.", "- a", "- b", "1. c", "```", "x: 1", "```", "", "## Two", "- d"]);
  assert.deepEqual(parts.map(one => [one.is, one.lines.length]), [["p", 1], ["ul", 2], ["ol", 1], ["code", 1], ["h3", 1], ["ul", 1]]);
});
