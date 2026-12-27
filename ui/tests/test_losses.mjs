// How often and how much each variant loses, on the study screen: node --test ui/tests/test_losses.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import "./client_page.mjs";
import { lossesBlock } from "../../netlab_ui/static/losses.js";

const cell = (text, note = null) => ({ text, note, value: null });
const row = (variant, all, gold) => ({ variant, label: String(variant), draws: 1000, limits: { limit: cell("3.1%", "2.1% to 4.4%") },
  classes: [{ priority: null, cells: { losing: cell(all, "6.0% to 9.4%"), volume: cell("2.5%") } },
    { priority: 0, cells: { losing: cell(gold), volume: cell("0.02%"), area: cell("0.963") } }] });
const answer = { label: "How often and how much does the network lose?", notes: ["Uncertain demand: matrix lognormal, sigma 0.3", "1000 draws"],
  priorities: [null, 0, 1], limits: [{ key: "limit", text: "max_loss_ratio 1%", priorities: [null, 0] }], rows: [row(0.1, "7.6%", "0.3%"), { variant: 0.3, label: "0.3", reason: "choose one value of headroom" }],
  columns: [["losing", "Draws losing traffic"], ["volume", "Volume lost"], ["area", "BAC"]].map(([key, label]) => ({ key, label, note: "" })) };
const texts = (node, selector) => selector.split(" ").reduce((found, part) => found.flatMap(item => item.querySelectorAll(part)), [node]).map(item => item.textContent);
const block = (priority, onChoose = () => assert.fail("nothing was chosen")) => lossesBlock({ draw_losses: answer, axis_label: "Sigma" }, priority, { onChoose });

test("each variant has its shares with their intervals, and a reason stands where there are none", () => {
  const shown = block();
  assert.deepEqual(texts(shown, "thead th"), ["Sigma", "Draws losing traffic", "Volume lost", "max_loss_ratio 1%draws past this limit"]);
  assert.deepEqual(texts(shown, "tbody tr"), ["0.17.6%6.0% to 9.4%2.5%3.1%2.1% to 4.4%", "0.3choose one value of headroom–––"]);
});

test("a priority shows its own shares and its availability", () => {
  assert.deepEqual(texts(block(0), "thead th"), ["Sigma", "Draws losing traffic", "Volume lost", "BAC", "max_loss_ratio 1%draws past this limit"]);
  assert.equal(texts(block(0), "tbody tr")[0], "0.10.3%0.02%0.9633.1%2.1% to 4.4%");
  assert.deepEqual(texts(block(1), "thead th"), ["Sigma"], "a limit of other traffic is left out");
  const chosen = [];
  const [select] = block(undefined, priority => chosen.push(priority)).querySelectorAll("select");
  select.value = "1";
  select.dispatchEvent(new Event("change"));
  assert.deepEqual(chosen, [0]);
});

test("an answer without draws has no block", () => {
  assert.equal(lossesBlock({ draw_losses: null }, undefined, {}), "");
});
