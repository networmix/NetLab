// Requests to the workspace server, and the key of the session that they carry.

export function createTransport(token) {
  const inspections = new Set(["/preview/drawing", "/preview/variants", "/preview/metrics", "/preview/over-time", "/preview/over-time/check", "/preview/file"]);
  const readerSlotPaths = new Set([...inspections, "/open", "/related", "/source", "/save"]);
  const cancellablePaths = new Set(["/open", "/source"]);
  const pendingOperations = [];
  let reading;

  async function send(path, { body, signal, accept, inspection, keepalive }) {
    const url = new URL(`/api/v1${path}`, window.location.origin);
    if (!path.startsWith("/") || !url.pathname.startsWith("/api/v1/")) {
      throw new TypeError("Expected a workspace API path");
    }
    const writes = body !== undefined;
    const headers = { Accept: accept, Authorization: `Bearer ${token}` };
    if (writes) headers["Content-Type"] = "application/json";
    if (inspection) headers["X-NetLab-Inspection"] = inspection;
    try {
      return await fetch(url, {
        method: writes ? "POST" : "GET",
        mode: "same-origin",
        redirect: "error",
        cache: "no-store",
        headers,
        body,
        ...(writes ? { referrerPolicy: "same-origin" } : {}),
        signal,
        keepalive,
      });
    } catch (error) {
      throw Object.assign(error, { unanswered: error.name !== "AbortError" });
    }
  }

  async function responseError(response) {
    const body = await response.text().catch(() => "");
    let payload;
    try { payload = JSON.parse(body); } catch { /* The raw body stays on the error. */ }
    return Object.assign(
      new Error(payload?.error?.message ?? `Request failed (${response.status}).`),
      { code: payload?.error?.code, issues: payload?.error?.issues ?? [], status: response.status, body },
    );
  }

  // A file of the answer's own type, named by the server.
  async function download(path, body, { signal } = {}) {
    const response = await send(path, { body: JSON.stringify(body), signal, accept: "text/csv" });
    if (!response.ok) throw await responseError(response);
    const name = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") ?? "")?.[1];
    return { name, content: await response.blob() };
  }

  async function requestNow(path, body, signal, inspection, keepalive) {
    const response = await send(path, { body, signal, inspection, keepalive, accept: "application/json" });
    if (!response.ok) throw await responseError(response);
    return response.json();
  }

  function cancelPreview(id) {
    return requestNow("/inspection/cancel", JSON.stringify({ id, running_only: true }));
  }

  async function dispatch(operation, previousPreview) {
    try {
      operation.signal?.throwIfAborted();
      operation.dispatched = true;
      operation.onDispatch?.();
      const read = () => requestNow(operation.path, operation.payload, undefined, operation.inspection);
      const result = await read().catch(async error => {
        // A request still on its way to the host may enter the reader after cancellation.
        if (!previousPreview || error.code !== "busy") throw error;
        await cancelPreview(previousPreview);
        operation.signal?.throwIfAborted();
        return read();
      });
      operation.resolve(result);
    } catch (error) {
      operation.reject(error);
    } finally {
      operation.dispatched = false;
      operation.detach();
    }
  }

  async function drainReaderSlot() {
    if (reading) return;
    while (pendingOperations.length) {
      reading = pendingOperations.shift();
      reading.reply = dispatch(reading);
      await reading.reply;
      while (reading.opening) {
        const opening = reading.opening;
        await opening;
        if (reading.opening === opening) break;
      }
      reading = undefined;
    }
  }

  async function request(path, body, { signal, onDispatch, keepalive } = {}) {
    signal?.throwIfAborted();
    const preview = inspections.has(path);
    const id = signal && (preview || cancellablePaths.has(path)) && !body?.example ? crypto.randomUUID() : null;
    const payload = JSON.stringify(id && !preview ? { ...body, operation: id } : body);
    // A text that is only written needs no reader, so it does not wait for a check.
    if (!readerSlotPaths.has(path) || path === "/save" && body.check === false) {
      onDispatch?.();
      return requestNow(path, payload, signal, undefined, keepalive);
    }
    return new Promise((resolve, reject) => {
      const operation = { path, payload, onDispatch, inspection: preview ? id : null };
      Object.assign(operation, { signal, resolve, reject, detach: () => signal?.removeEventListener("abort", abort) });
      function abort() {
        const index = pendingOperations.indexOf(operation);
        if (index !== -1) pendingOperations.splice(index, 1);
        if (operation.dispatched && id) {
          if (preview) operation.cancellation = cancelPreview(id).catch(() => operation.reply);
          else requestNow("/inspection/cancel", JSON.stringify({ id })).catch(() => {});
        }
        reject(signal.reason);
      }
      signal?.addEventListener("abort", abort, { once: true });
      if ((path === "/open" || path === "/source") && reading?.cancellation) {
        // Opening a different file can proceed as soon as the server releases the reader.
        // Keep later inspections ordered with both in-flight requests.
        const { inspection, opening, cancellation } = reading;
        reading.opening = (opening ?? cancellation).then(() => dispatch(operation, inspection));
      } else {
        pendingOperations.push(operation);
        drainReaderSlot();
      }
    });
  }

  async function* stream(path, { signal } = {}) {
    const response = await send(path, { signal, accept: "text/event-stream" });
    if (!response.ok) throw await responseError(response);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let data = [];
    let rows = new Map();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) return;
        buffer += value;
        let end;
        while ((end = buffer.indexOf("\n")) !== -1) {
          const line = buffer.slice(0, end).replace(/\r$/, "");
          buffer = buffer.slice(end + 1);
          if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
          if (line === "" && data.length) {
            const { rows: full, changed_rows: changed, ...snapshot } = JSON.parse(data.join("\n"));
            data = [];
            if (full) rows = new Map(full.map(row => [row.id, row]));
            for (const row of changed ?? []) rows.set(row.id, row);
            yield { ...snapshot, rows: [...rows.values()] };
          }
        }
      }
    } finally {
      // The reader can already be in the aborted state when a view leaves.
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  return { request, download, stream };
}

// The key belongs to the origin, port included, so a copied link opens in a new tab of the same session.
export function launchToken() {
  const fragment = window.location.hash.slice(1);
  // A launch bearer is the URL-safe encoding of the host's 32 random bytes.
  if (/^[A-Za-z0-9_-]{43}$/.test(fragment)) {
    window.history.replaceState(null, "", window.location.pathname + window.location.search);
    window.localStorage.setItem("netlab-ui-token", fragment);
    return fragment;
  }
  return window.localStorage.getItem("netlab-ui-token");
}
