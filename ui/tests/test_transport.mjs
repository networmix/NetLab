import assert from "node:assert/strict";
import { test } from "node:test";
import { createTransport } from "../../netlab_ui/static/transport.js";

test("the transport keeps an unexpected response body with its status and reason", async t => {
  const body = '{"error":{"code":"invalid","message":"The preview request has no text"},"detail":"extra"}';
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", () => new Response(body, { status: 400 }));
  const transport = createTransport("test-token");
  await assert.rejects(transport.request("/preview/drawing", {}), {
    status: 400, message: "The preview request has no text", code: "invalid", body,
  });
  t.mock.method(globalThis, "fetch", () => new Response("<html>", { status: 502 }));
  await assert.rejects(transport.request("/preview/drawing", {}), { status: 502, message: "NetLab could not do this (502)." });
});

test("the job stream applies changed rows in the original order and starts fresh on reconnect", async t => {
  const a = { id: "a", state: "pending" }, b = { id: "b", state: "pending" };
  const queued = { ...a, state: "queued" };
  const frames = [
    { id: "job", revision: 0, rows: [a, b] },
    { id: "job", revision: 1, changed_rows: [queued] },
    { id: "job", revision: 2, changed_rows: [], status: "cancelled" },
  ];
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", () => new Response(frames.map(frame => `data: ${JSON.stringify(frame)}\n\n`).join("")));
  const transport = createTransport("test-token");
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const snapshots = [];
    for await (const job of transport.stream("/jobs/job/events")) snapshots.push(job);
    assert.deepEqual(snapshots, [
      { id: "job", revision: 0, rows: [a, b] },
      { id: "job", revision: 1, rows: [queued, b] },
      { id: "job", revision: 2, rows: [queued, b], status: "cancelled" },
    ]);
  }
});

test("a save without a check does not wait for the reader", async (t) => {
  const reading = Promise.withResolvers(), paths = [];
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", url => {
    paths.push(url.pathname);
    return url.pathname === "/api/v1/preview/drawing" ? reading.promise : Response.json({ revision: "2" });
  });
  const transport = createTransport("test-token"), drawn = transport.request("/preview/drawing", { text: "a" });
  assert.deepEqual(await transport.request("/save", { text: "a", check: false }), { revision: "2" });
  assert.deepEqual(paths, ["/api/v1/preview/drawing", "/api/v1/save"]);
  reading.resolve(Response.json({ nodes: [] }));
  await drawn;
});

test("switching sources waits for cancellation, even with an outstanding Preview response", async (t) => {
  const previewReply = Promise.withResolvers();
  const cancellationReply = Promise.withResolvers();
  const sourceReply = Promise.withResolvers();
  const sourceStarted = Promise.withResolvers();
  const requests = [];
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", (url, options) => {
    const request = { path: url.pathname, body: JSON.parse(options.body), headers: options.headers };
    requests.push(request);
    if (request.path === "/api/v1/inspection/cancel") return cancellationReply.promise;
    if (request.path === "/api/v1/source") {
      sourceStarted.resolve();
      return sourceReply.promise;
    }
    return request.body.text === "old" ? previewReply.promise : Response.json({ preview: "new" });
  });

  const transport = createTransport("test-token");
  const controller = new AbortController();
  const preview = transport.request("/preview/drawing", { text: "old" }, { signal: controller.signal });
  controller.abort();
  await assert.rejects(preview, { name: "AbortError" });

  const source = transport.request("/source", { id: "new" });
  assert.deepEqual(requests.map(({ path }) => path), ["/api/v1/preview/drawing", "/api/v1/inspection/cancel"]);
  assert.deepEqual(requests[0].body, { text: "old" });
  assert.ok(requests[0].headers["X-NetLab-Inspection"]);
  assert.deepEqual(requests[1].body, { id: requests[0].headers["X-NetLab-Inspection"], running_only: true });
  cancellationReply.resolve(Response.json({}));
  await sourceStarted.promise;
  sourceReply.resolve(Response.json({ id: "new" }));
  assert.deepEqual(await source, { id: "new" });

  const next = transport.request("/preview/drawing", { text: "new" });
  assert.equal(requests.length, 3);
  previewReply.resolve(Response.json({ error: { code: "invalid" } }, { status: 400 }));
  assert.deepEqual(await next, { preview: "new" });
});

test("switching sources cancels a late-arriving Preview that took the reader", async (t) => {
  const previewReply = Promise.withResolvers();
  const cancellations = [];
  let attempts = 0;
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url.pathname === "/api/v1/preview/drawing") return previewReply.promise;
    if (url.pathname === "/api/v1/inspection/cancel") {
      cancellations.push(JSON.parse(options.body));
      return Response.json({});
    }
    assert.equal(url.pathname, "/api/v1/source");
    if (++attempts === 1) return Response.json({ error: { code: "busy" } }, { status: 409 });
    return Response.json({ id: "new" });
  });

  const transport = createTransport("test-token");
  const controller = new AbortController();
  const preview = transport.request("/preview/drawing", { text: "old" }, { signal: controller.signal });
  controller.abort();
  await assert.rejects(preview, { name: "AbortError" });
  assert.deepEqual(await transport.request("/source", { id: "new" }), { id: "new" });
  assert.equal(attempts, 2);
  assert.equal(cancellations.length, 2);
  assert.deepEqual(cancellations[0], cancellations[1]);
  previewReply.resolve(Response.json({}));
});

test("switching records aborts the old Case fetch and sends the new one immediately", async t => {
  const held = Promise.withResolvers();
  const sent = [];
  globalThis.window = { location: { origin: "http://127.0.0.1" } };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, "fetch", (url, options) => {
    const { id, view } = JSON.parse(options.body);
    sent.push(id ?? url.pathname);
    if (!id) return Response.json({ error: { code: "busy" } }, { status: 409 });
    if (view === "failure_moment") {
      options.signal.addEventListener("abort", () => held.reject(options.signal.reason), { once: true });
      return held.promise;
    }
    return Response.json({ id });
  });
  const transport = createTransport("test-token");
  const read = (id, view, signal) =>
    transport.request("/screens/record", { id, view }, { signal });
  const visit = new AbortController();
  const first = read("old", "failure_moment", visit.signal);
  visit.abort();
  const next = read("new", "failure");
  assert.deepEqual(sent, ["old", "new"]);
  await assert.rejects(first, { name: "AbortError" });
  await assert.rejects(transport.request("/jobs", {}), { status: 409, code: "busy" });
  assert.deepEqual(await next, { id: "new" });
  assert.deepEqual(sent, ["old", "new", "/api/v1/jobs"]);
});
