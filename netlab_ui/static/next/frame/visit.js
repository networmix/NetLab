// One opening of an address. The person can go on before an answer comes, and what comes then belongs to a page that
// is no longer asked for. So whatever a page waits for goes through its visit, and after its end nothing goes on.

/**
 * `await visit(work)` gives the result of some work, or stops the caller with an AbortError when the visit is over.
 * `visit.request` asks the server in the same way, and the server drops a question that nobody waits for.
 */
export function createVisit(request) {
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
  return Object.assign(visit, { signal, request: (path, body) => visit(request(path, body, { signal })), end: () => leave.abort() });
}
