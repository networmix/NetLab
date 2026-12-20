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
