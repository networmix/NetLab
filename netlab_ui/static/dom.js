import { unitText } from "./quantity.js";

const svgNamespace = "http://www.w3.org/2000/svg";

function populate(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes)) {
    if (value !== null && value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

export function element(tag, attributes = {}, ...children) {
  return populate(document.createElement(tag), attributes, children);
}

export function svgElement(tag, attributes = {}, ...children) {
  return populate(document.createElementNS(svgNamespace, tag), attributes, children);
}

export function exactText(quantity, showUnit = true) {
  if (quantity == null) return "Unavailable";
  const { exact, unit } = quantity;
  const amount = exact.endsWith("/1") ? exact.slice(0, -2) : exact;
  const units = unitText(unit);
  return showUnit && units ? `${amount} ${units}` : amount;
}

export function issueDetails(issues) {
  if (!issues?.length) return "";
  return element("ul", { class: "issue-list" }, ...issues.map(issue => element("li", {},
    element("p", {}, issue.message),
    issue.rule ? element("small", { class: "value" }, issue.rule) : "",
    ...(issue.places ?? []).map(place => {
      const file = place.file ?? place.source;
      const location = [file, place.line, place.column].filter(part => part != null).join(":");
      const key = (place.key_path ?? []).map(step => {
        if (typeof step !== "object" || step === null) return String(step);
        if (Object.hasOwn(step, "position")) return `[${step.position}]`;
        return String(step.value);
      }).join(" / ");
      return element("small", { class: "value issue-place" }, [location, key].filter(Boolean).join(" · "));
    }),
  )));
}

// A labelled list of [value, text] options.
export function chooser(label, focus, options, chosen, onChoose) {
  const select = element("select", { "data-focus": focus },
    ...options.map(([value, text]) => element("option", { value, selected: value === chosen ? "" : null }, text)));
  select.addEventListener("change", () => onChoose(select.value));
  return element("label", {}, `${label} `, select);
}

// Replaces the content and leaves the person where they were: the control with the same data-focus key
// keeps the focus, a table keeps its scroll position, and a field keeps the text being typed unless its change was already handled (data-sent).
export function redraw(node, ...children) {
  const before = node.ownerDocument.activeElement;
  const key = node.contains(before) ? before.dataset.focus : undefined;
  // Text nobody has sent yet moves to the new field; the browser reports a change of the field that goes away.
  const typed = key !== undefined && before.matches("input[type=text]") && before.value !== before.defaultValue
    && before.dataset.sent !== before.value;
  if (typed) {
    before.dataset.sent = before.value;
    before.addEventListener("change", event => event.stopImmediatePropagation(), { capture: true });
  }
  const regions = () => [...node.querySelectorAll("[role=region][aria-label]")];
  const folds = () => [...node.querySelectorAll("details > summary[data-focus]")];
  const unfolded = new Map(folds().map(item => [item.dataset.focus, item.parentNode.open]));
  const scrolled = new Map(regions().map(item => [item.getAttribute("aria-label"), [item.scrollLeft, item.scrollTop]]));
  node.replaceChildren(...children);
  for (const item of regions()) item.scrollTo(...scrolled.get(item.getAttribute("aria-label")) ?? [0, 0]);
  for (const item of folds()) item.parentNode.open = unfolded.get(item.dataset.focus) ?? item.parentNode.open;
  if (key === undefined) return;
  const after = [...node.querySelectorAll("[data-focus]")].find(item => item.dataset.focus === key);
  if (!after) return;
  if (typed) {
    after.value = before.value;
    after.setSelectionRange(before.selectionStart, before.selectionEnd);
    // The browser reports no change of a value that a script has set.
    const send = event => {
      if ((event.type === "blur" || event.key === "Enter") && after.dataset.sent !== after.value) {
        after.dispatchEvent(new Event("change"));
      }
    };
    after.addEventListener("keyup", send);
    after.addEventListener("blur", send);
  }
  after.focus({ preventScroll: true });
}
