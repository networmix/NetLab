// The style sheets keep to one scale: a size or a color without a name in style/base.css does not pass.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

const root = new URL("../../../netlab_ui/static/", import.meta.url);
const bare = text => text.replace(/\/\*[\s\S]*?\*\//g, "");
// The source editor uses its own stylesheet.
const sheets = readdirSync(root, { recursive: true }).filter(name => name.endsWith(".css") && name !== "editor.css").map(name => [name, bare(readFileSync(new URL(name, root), "utf8"))]);
const names = /:root \{[^}]*\}/.exec(sheets.find(([name]) => name === "style/base.css")[1])[0];
const rules = sheets.map(([name, text]) => [name, text.replace(/:root[^{]*\{[^}]*\}/g, "")]);

const wrong = (pattern, fits) => rules.flatMap(([name, text]) =>
  [...text.matchAll(new RegExp(`[{;]\\s*(${pattern}):\\s*([^;}]+)`, "g"))].filter(([, , value]) => !fits(value.trim())).map(([, key, value]) => `${name} ${key}: ${value}`));

test("spacing takes its steps from one scale", () =>
  assert.deepEqual(wrong("(?:padding|margin|gap|row-gap|column-gap)(?:-[a-z]+)*", value => !/\d(px|em|rem)/.test(value.replace(/\bvar\([^)]*\)/g, "")) || value === "430px"), []));
test("type has one scale and three weights", () => {
  assert.deepEqual(wrong("font-size", value => /^var\(--text-\w+\)$/.test(value) || value === "16px !important"), []);
  assert.deepEqual(wrong("font-weight", value => ["400", "500", "600"].includes(value)), []);
});
test("corners have one scale", () =>
  assert.deepEqual(wrong("border-radius", value => /^(0|50%|999px|(var\(--round[\w-]*\)|0| )+)$/.test(value)), []));
test("every color has a name, for light and for dark", () => {
  assert.deepEqual(rules.flatMap(([name, text]) => [...text.matchAll(/#[0-9a-f]{3,8}\b|\brgba?\(/gi)].map(one => `${name} ${one[0]}`)), []);
  assert.deepEqual([...names.matchAll(/(--[\w-]+):\s*([^;]*#[^;]*)/g)].filter(([, , value]) => !value.includes("light-dark(")).map(one => one[1]), []);
});
test("pages change at the same widths", () => {
  const widths = rules.flatMap(([, text]) => [...text.matchAll(/@media \((?:max|min)-width: (\d+)px\)/g)].map(one => one[1]));
  assert.deepEqual(widths.filter(one => !["599", "839", "1199", "1200"].includes(one)), []);
});
test("every name in use is set", () => {
  const known = new Set([...names.matchAll(/(--[\w-]+):/g)].map(one => one[1]));
  assert.deepEqual(sheets.flatMap(([name, text]) => [...text.matchAll(/var\((--[\w-]+)/g)].map(one => one[1]).filter(one => !known.has(one) && !new RegExp(`[{;]\\s*${one}:`).test(text)).map(one => `${name} ${one}`)), []);
});
test("a page has no class that the map gives a look of its own", () => {
  const map = rules.find(([name]) => name === "map/map.css")[1].replace(/\([^)]*\)/g, ""), own = new Set([...map.matchAll(/(?:^|[},])\s*\.([\w-]+)\s*(?=[,{])/g)].map(one => one[1]));
  const pages = rules.filter(([name]) => name.startsWith("pages/")).flatMap(([name, text]) => [...text.matchAll(/\.([a-z][\w-]*)(?=[^{}]*\{)/g)].map(one => `${name} ${one[1]}`));
  assert.deepEqual([...new Set(pages)].filter(one => own.has(one.split(" ")[1])), []);
});
