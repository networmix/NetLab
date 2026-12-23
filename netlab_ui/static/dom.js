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
  const units = Array.isArray(unit) ? unit.join(" × ") : unit;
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

// Replaces the content and leaves the person where they were: the control with the same data-focus key
// keeps the focus, and a field keeps the text being typed.
export function redraw(node, ...children) {
  const before = node.ownerDocument.activeElement;
  const key = node.contains(before) ? before.dataset.focus : undefined;
  node.replaceChildren(...children);
  if (key === undefined) return;
  const after = [...node.querySelectorAll("[data-focus]")].find(item => item.dataset.focus === key);
  if (!after) return;
  if (before.matches("input:not([type]), input[type=text]")) {
    after.value = before.value;
    after.setSelectionRange(before.selectionStart, before.selectionEnd);
  }
  after.focus({ preventScroll: true });
}
