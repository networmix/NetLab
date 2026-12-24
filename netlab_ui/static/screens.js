// The shell of the study, tables and case screens: one header, one link per state, one place for failures.
//
// A screen is { id, mount(outlet, context) } and mount returns { update(state, signal), actions? }.
// The shell calls update with the state of the link, first after mounting and then after every change, so a
// screen draws what the link says and changes the link instead of keeping a selection of its own:
//   context.change(patch, { replace })  the same screen with a changed state; replace keeps one history entry
//   context.link(screen, state)         the href of any screen, for an ordinary <a>
//   context.go(screen, state)           opens it
//   context.request(path, body, signal) a POST under /api/v1/screens
//   context.download(path, body)        the same as a file for the person
//   context.more(path, body, signal)    a request outside update; a failure is shown and gives undefined. The next
//                                       update ends it, unless it has a signal of its own
//   context.signal                      aborted when the person leaves the screen, which may not draw after that
//   context.crumbs(...parts)            the path in the header: text, or { text, href }
// While the rows of an answer are still being computed, the shell repeats update with the same state. A screen
// then keeps what the person has done to it.
// The link of a finished answer names its snapshot, so it keeps its meaning when the study runs again.
// Every answer names its file in source: { id, name, sha256 }, or null for records without one. The shell offers
// to edit that file. A page of a part of an answer has no source. An update that throws leaves the screen as it was and shows the reason with a way to go on.
import { element, issueDetails } from "./dom.js";
import { readLink, writeLink } from "./link.js";

const pollEvery = 2000;
export const sessionEnded = "This page belongs to a session that has ended. Open the URL printed by netlab ui.";

// What went wrong and one way to go on: the same state again, or the current records. A state that points into
// a record that is gone leads to the current study instead. open takes the state and, if it changes, the screen.
function failure(error, state, open) {
  // Another server now has this address, or its key was replaced: asking again cannot help.
  if (error.status === 403) return [element("p", {}, sessionEnded)];
  const stale = error.code === "conflict";
  const current = () => state.ref || state.load_ref ? open({}, "study") : open({ ...state, snapshot: undefined });
  const next = element("button", { class: "action", type: "button" }, stale ? "Show current records" : "Try again");
  next.addEventListener("click", () => stale ? current() : open(state));
  return [
    element("p", {}, stale ? "The records changed after this link was made."
      : error.unanswered ? "NetLab does not answer. Check that netlab ui is still running."
        : error.status ? error.message : `This screen could not show the answer: ${error.message}`),
    issueDetails(error.issues), next];
}

// Links lead to the records of the answer that they are in. While rows are still being added every answer has a new
// snapshot, so a link made from it would soon be refused. Such links name no snapshot and open the current records.
function linker() {
  let growing = false;
  let snapshot;
  return {
    growing: () => growing,
    link: (screen, state) => writeLink(screen, { ...state, snapshot: growing ? undefined : state?.snapshot ?? snapshot }),
    seen(answer) {
      growing = answer.progress.running;
      snapshot = answer.snapshot;
    },
  };
}

// While rows are being added, the records may change between an answer and a request for a part of it. The next
// update brings the current ones.
const moved = (error, links) => error.code === "conflict" && links.growing();

// A screen inside another page. It keeps its own state, stays on the records it first showed, and opens its links
// in a new tab, because following them here would leave the page.
export function embedScreen(root, transport, screen, onAnswer) {
  const notice = element("div", { class: "screen-notice", role: "alert" });
  const outlet = element("div");
  const links = linker();
  const visit = new AbortController();
  let state = {};
  let lifetime;
  let timer;
  root.replaceChildren(notice, outlet);
  root.addEventListener("click", event => {
    const link = event.target.closest("a[href]");
    if (link) link.target = "_blank";
  }, { capture: true });

  async function render() {
    window.clearTimeout(timer);
    lifetime?.abort();
    const { signal } = lifetime = new AbortController();
    try {
      await shown.update(state, signal);
      if (signal.aborted) return;
      notice.replaceChildren();
      if (links.growing()) timer = window.setTimeout(render, pollEvery);
    } catch (error) {
      if (!signal.aborted) notice.replaceChildren(...failure(error, state, open));
    }
  }

  function open(next) {
    state = next;
    render();
  }

  const shown = screen.mount(outlet, {
    link: links.link,
    go(id, target) {
      outlet.replaceChildren(element("a", { href: writeLink(id, target) }, "Open the answer"));
    },
    change(patch) { open({ ...state, ...patch }); },
    async request(path, body, signal) {
      const answer = await transport.request(`/screens/${path}`, body, { signal });
      if (!signal.aborted) {
        links.seen(answer);
        if (!answer.progress.running) state = { ...state, snapshot: answer.snapshot };
        if (answer.source !== undefined) onAnswer(answer);
      }
      return answer;
    },
    prepareCase: (body, signal) => prepareCase(transport, body, signal),
    signal: visit.signal,
    async more(path, body, signal = lifetime.signal) {
      try {
        return await transport.request(`/screens/${path}`, body, { signal });
      } catch (error) {
        if (!signal.aborted && !moved(error, links)) notice.replaceChildren(...failure(error, state, open));
        return undefined;
      }
    },
    crumbs() {},
  });
  render();
  window.addEventListener("pagehide", () => lifetime?.abort(), { signal: visit.signal });
  return {
    close() {
      window.clearTimeout(timer);
      lifetime.abort();
      visit.abort();
    },
  };
}

function prepareCase(transport, body, signal) {
  return transport.request("/screens/prepare-case", body, { signal }).catch(() => {});
}

export function openScreens(root, transport, screens) {
  const header = root.querySelector(".workspace-header");
  const main = root.querySelector("#workspace-main");
  const status = root.querySelector("#workspace-status");
  const crumbs = element("ol");
  const actions = element("div", { class: "screen-actions" });
  const notice = element("div", { class: "screen-notice", role: "alert" });
  const heading = element("h1", { class: "visually-hidden" });
  const links = linker();
  const outlet = element("div", { class: "screen" });
  const edit = element("a", { class: "action", href: `${window.location.pathname}#edit` }, "Files");
  const copy = element("button", { class: "action", type: "button" }, "Copy link");
  let shown;
  let visit;
  let lifetime;
  let timer;
  let preparation;

  header.replaceChildren(header.querySelector(".workspace-brand"),
    element("nav", { class: "screen-crumbs", "aria-label": "Path" }, crumbs), actions);
  main.replaceChildren(notice, heading, outlet);
  main.classList.add("screen-main");

  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      say("Link copied");
    } catch {
      say("The browser did not allow copying. Copy the address instead.");
    }
  });

  function say(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function open(screen, state, { replace = false } = {}) {
    const target = writeLink(screen, state);
    if (replace) window.history.replaceState(null, "", target);
    else if (target !== window.location.hash) {
      // The browser reports the new fragment itself, as it does for a followed link or Back.
      window.location.hash = target;
      return;
    }
    render();
  }

  function abortPreparation() {
    preparation?.controller.abort();
    preparation = undefined;
  }

  function context(id) {
    return {
      signal: visit.signal,
      prepareCase(body) {
        abortPreparation();
        const controller = new AbortController();
        preparation = { body, controller };
        prepareCase(transport, body, controller.signal).finally(() => {
          if (preparation?.controller === controller) preparation = undefined;
        });
      },
      link: links.link,
      go: open,
      change(patch, options) { open(id, { ...readLink(window.location.hash)?.state, ...patch }, options); },
      async request(path, body, signal) {
        const answer = await transport.request(`/screens/${path}`, body, { signal });
        if (!signal.aborted) {
          links.seen(answer);
          const target = readLink(window.location.hash);
          if (!answer.progress.running && target?.screen === id && target.state.snapshot === undefined) {
            window.history.replaceState(null, "", writeLink(id, { ...target.state, snapshot: answer.snapshot }));
          }
          if (answer.source !== undefined) {
            const file = answer.source?.id;
            edit.textContent = file ? "Edit study" : "Files";
            edit.href = `${window.location.pathname}#edit${file ? `=${file}` : ""}`;
          }
        }
        return answer;
      },
      async more(path, body, signal = lifetime.signal) {
        try {
          return await transport.request(`/screens/${path}`, body, { signal });
        } catch (error) {
          if (!signal.aborted && !moved(error, links)) explain(error, readLink(window.location.hash));
          return undefined;
        }
      },
      async download(path, body) {
        try {
          const { name, content } = await transport.download(`/screens/${path}`, body);
          const file = element("a", { href: URL.createObjectURL(content), download: name ?? "" });
          file.click();
          // The browser reads the content after the click returns.
          window.setTimeout(() => URL.revokeObjectURL(file.href), 60_000);
        } catch (error) {
          explain(error, readLink(window.location.hash));
        }
      },
      crumbs(...parts) {
        crumbs.replaceChildren(...parts.map((part, index) => {
          const last = index === parts.length - 1;
          const text = part.text ?? part;
          return element("li", {}, part.href && !last
            ? element("a", { href: part.href }, text)
            : element("span", { "aria-current": last ? "page" : null }, text));
        }));
        const names = parts.map(part => part.text ?? part);
        heading.textContent = names.join(", ");
        root.title = [...names].reverse().concat("NetLab").join(" · ");
      },
    };
  }

  function explain(error, { screen, state }) {
    notice.replaceChildren(...failure(error, state, (next, other = screen) => {
      main.focus({ preventScroll: true });
      open(other, next, { replace: true });
    }));
  }

  async function render() {
    window.clearTimeout(timer);
    lifetime?.abort();
    const { signal } = lifetime = new AbortController();
    const target = readLink(window.location.hash);
    // A Case link can take over preparation of its record from Study.
    if (preparation && (target?.screen !== "case" || target.state.snapshot !== preparation.body.snapshot ||
      target.state.ref?.record_revision !== preparation.body.ref.record_revision)) abortPreparation();
    const screen = target && screens.find(item => item.id === target.screen);
    if (shown?.id !== screen?.id) {
      visit?.abort();
      visit = new AbortController();
    }
    if (!screen) {
      shown = undefined;
      actions.replaceChildren(edit);
      notice.replaceChildren();
      context().crumbs("Unknown link");
      outlet.replaceChildren(element("p", {}, "This link does not name a NetLab screen. "),
        element("a", { href: writeLink(screens[0].id) }, "Open the study"));
      return;
    }
    if (shown?.id !== screen.id) {
      const another = shown !== undefined;
      outlet.replaceChildren();
      notice.replaceChildren();
      shown = { id: screen.id, ...screen.mount(outlet, context(screen.id)) };
      actions.replaceChildren(...shown.actions ?? [], copy, edit);
      if (another) main.focus({ preventScroll: true });
      main.scrollTo(0, 0);
    }
    main.setAttribute("aria-busy", "true");
    const waiting = window.setTimeout(say, 400, "Loading…");
    signal.addEventListener("abort", () => window.clearTimeout(waiting));
    try {
      await shown.update(target.state, signal);
      if (signal.aborted) return;
      notice.replaceChildren();
      if (links.growing()) timer = window.setTimeout(render, pollEvery);
    } catch (error) {
      if (signal.aborted) return;
      explain(error, target);
    }
    window.clearTimeout(waiting);
    main.setAttribute("aria-busy", "false");
    say("");
  }

  window.addEventListener("hashchange", () => {
    if (window.location.hash.startsWith("#/")) render();
    else abortPreparation();
  });
  window.addEventListener("pagehide", () => {
    window.clearTimeout(timer);
    lifetime?.abort();
    abortPreparation();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) render();
  });
  render();
}
