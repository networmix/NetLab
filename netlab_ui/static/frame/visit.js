// One opening of an address. The person can go on before an answer comes, and what comes then belongs to a page that
// is no longer asked for. So whatever a page waits for goes through its visit, and after its end nothing goes on.

/**
 * Asks again for some seconds while the server is busy. It reads one record or model at a time, and may still read for
 * a page that was closed or loaded again. `allow()` is asked before each sending, also of the same request again, and
 * throws when it must not go out any more. A request that writes has it, see `send.js`.
 */
export const patient = (request, { tries = 20, pause = 400 } = {}) => async (path, body, options) => {
  for (let left = tries; ; left -= 1) {
    options?.allow?.();
    try { return await request(path, body, options); } catch (error) {
      if (error.code !== "busy" || !left || options?.signal?.aborted) throw error;
      await new Promise(done => { setTimeout(done, pause); });
    }
  }
};

/**
 * Asks for an answer that the server gives after it has read the records of a study, which can take minutes. Goes on
 * until the answer comes or the visit ends. `waits()` is told before each pause.
 */
export async function whenRead(visit, path, body, { pause = 700, waits = () => {} } = {}) {
  while (true) {
    try { return await visit.request(path, body); } catch (error) {
      if (error.code !== "record-reading" && error.code !== "busy") throw error;
      waits();
      await visit(new Promise(done => { setTimeout(done, pause); }));
    }
  }
}

/**
 * `await visit(work)` gives the result of some work, or stops the caller with an AbortError when the visit is over.
 * `visit.request` asks the server in the same way, and the server drops a question that nobody waits for.
 * `visit.opened()` says that the file of the address has been read, so that its name can stand over the page.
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
  return Object.assign(visit, { signal, opened, request: (path, body) => visit(request(path, body, { signal })), end: () => leave.abort() });
}
