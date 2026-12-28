import { isRecordChange } from "./record.js";

// One opening of an address. The person can go on before an answer comes, and what comes then belongs to a page that
// is no longer asked for. So whatever a page waits for goes through its visit, and after its end nothing goes on.

/** The refusals of a server that answers later: it reads something else first, or records that this answer needs. */
const later = ["busy", "record-reading"];

/** These failures belong to the visit or to the frame, so the page must not report them as a final refusal. */
const isFinalRefusal = error => error.name !== "AbortError" && !isRecordChange(error) && !later.includes(error.code);

/** A place reporting that a read is in progress. On refusal it has the reason where the waiting used to be. */
export function readingEnds(node, reason) {
  if (reason) node.setAttribute("role", "alert");
  else node.setAttribute("hidden", "");
  node.replaceChildren(...reason ? [reason] : []);
}

/** Read an answer, possibly in several requests. A final refusal ends the wait and gives null in place of an answer.
 * `finish(reason, refusal)` owns only this wait. It runs once, even if a newer visit ends this one while a request is pending.
 */
export async function whileReading(visit, work, finish) {
  const { signal } = visit;
  const leave = () => finish(null);
  if (signal.aborted) { leave(); signal.throwIfAborted(); }
  signal.addEventListener("abort", leave, { once: true });
  let refusal = null;
  try {
    return await visit(work());
  } catch (error) {
    if (signal.aborted || !isFinalRefusal(error)) throw error;
    refusal = error;
    visit.refused = true;
    return null;
  } finally {
    signal.removeEventListener("abort", leave);
    if (!signal.aborted) finish(refusal?.message ?? null, refusal);
  }
}

/**
 * Asks again for as long as the server refuses with one of the reasons above, which can take minutes. The end of the
 * visit ends the waiting, and so does a server that does not answer. `onWait(reason)` is called when a request has
 * waited for `moment` milliseconds, and the function that it gives when it waits no more or for another reason.
 * `allow()` is asked before each sending, also of the same request again, and throws when it must not go out any more. A
 * request that writes has it, see `send.js`.
 */
export const patient = (request, { pause = 400, moment = 1500, onWait = () => () => {} } = {}) => async (path, body, options) => {
  const began = performance.now();
  let told = null, end = () => {};
  try {
    while (true) {
      options?.allow?.();
      try { return await request(path, body, options); } catch (error) {
        if (!later.includes(error.code) || options?.signal?.aborted) throw error;
        if (told !== error.code && performance.now() - began >= moment) {
          end();
          end = onWait(told = error.code);
        }
      }
      await new Promise(done => { setTimeout(done, pause); });
    }
  } finally { end(); }
};

/**
 * `await visit(work)` gives the result of some work, or stops the caller with an AbortError when the visit is over.
 * `visit.request` asks the server in the same way, and the server drops a question that nobody waits for.
 * `visit.opened()` says that the file of the address has been read, so that its name can stand over the page.
 * `visit.answered()` says that the page has drawn an answer, so that Results can come back to this address.
 * `visit.waits()` says that everything there is has been drawn, and that the page now waits for more of a run.
 */
export function createVisit(request, opened = () => {}) {
  const leave = new AbortController(), { signal } = leave;
  async function visit(work) {
    try {
      const result = await work;
      signal.throwIfAborted();
      return result;
    } catch (error) {
      signal.throwIfAborted();
      throw error;
    }
  }
  return Object.assign(visit, { signal, opened, answered() {}, request: (path, body) => visit(request(path, body, { signal })), end: () => leave.abort() });
}
