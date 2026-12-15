import { parseDocument } from "./editor-deps.js";

const largeSource = 64 * 1024;
const syntaxDelay = 160;
const syntaxTimeout = 12_000;

export function parseTree(text, uniqueKeys = true) {
  // YAML uses LF for bare CR line breaks. The substitution preserves source offsets.
  return parseDocument(text.replace(/\r(?!\n)/g, "\n"), {
    intAsBigInt: true, logLevel: "silent", prettyErrors: false, uniqueKeys,
  });
}

export function syntax(text, format, keepTree = true) {
  if (format === "yaml") {
    const tree = parseTree(text);
    const error = tree.errors[0];
    const problem = error ? { at: error.pos[0], message: error.message } : null;
    return { tree: keepTree ? tree : null, problem };
  }
  let problem = null;
  try {
    JSON.parse(text);
  } catch (error) {
    const position = error.message.match(/\bposition (\d+)/);
    problem = { at: position ? Number(position[1]) : null, message: error.message };
  }
  return { tree: keepTree ? parseTree(text, false) : null, problem };
}

export function createSyntaxCheck(report) {
  let timer;
  let deadline;
  let worker;

  function cancel() {
    clearTimeout(timer);
    clearTimeout(deadline);
    worker?.terminate();
    worker = undefined;
  }

  function check(text, format, version) {
    cancel();
    if (text.length < largeSource) {
      let result;
      try {
        result = syntax(text, format);
      } catch {
        result = null;
      }
      report(result, false);
      return;
    }

    timer = setTimeout(() => {
      let active;
      try {
        active = new Worker(new URL(import.meta.url), { type: "module" });
      } catch {
        report(null, true);
        return;
      }
      worker = active;
      const done = result => {
        if (worker !== active) return;
        cancel();
        report(result, true);
      };
      active.onmessage = ({ data }) => {
        if (data.version === version) done(data);
      };
      active.onerror = () => done(null);
      deadline = setTimeout(() => done(null), syntaxTimeout);
      active.postMessage({ version, text, format });
    }, syntaxDelay);
  }

  return { check, cancel };
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  globalThis.addEventListener("message", ({ data: { version, text, format } }) => {
    const { problem } = syntax(text, format, false);
    globalThis.postMessage({ version, problem });
  });
}
