// The little of a document that a page draws with.
export class Node {
  constructor(tag) { Object.assign(this, { tag, attributes: {}, children: [], dataset: {}, listeners: {}, style: {} }); }
  get ownerDocument() { return globalThis.document; }
  contains(node) { return this.children.includes(node); }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  replaceChildren(...nodes) { this.children = nodes; }
  get childNodes() { return this.children.map(one => typeof one === "string" ? { textContent: one } : one); }
  removeChild(node) { this.children = this.children.filter(one => one !== node); }
  insertBefore(node, next) { this.removeChild(node); this.children.splice(next ? this.children.indexOf(next) : this.children.length, 0, node); }
  cloneNode() { const node = new this.constructor(this.tag); Object.assign(node.attributes, this.attributes); return node; }
  get outerHTML() {
    const attributes = Object.entries(this.attributes).map(([name, value]) => ` ${name}="${value}"`).join("");
    return `<${this.tag}${attributes}>${this.children.map(one => one.outerHTML ?? String(one)).join("")}</${this.tag}>`;
  }
  addEventListener(name, run) { this.listeners[name] = run; }
  matches(selector) { return !selector?.startsWith(".") || selector.split(",").some(one => this.attributes.class?.split(" ").includes(one.trim().slice(1))); }
  closest() { return null; }
  hasAttribute(name) { return name in this.attributes; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  toggleAttribute(name, on) { if (on) this.setAttribute(name, ""); else this.removeAttribute(name); }
  setCustomValidity() {}
  dispatchEvent() { return true; }
  set textContent(text) { this.replaceChildren(text); }
  get textContent() { return this.children.map(one => one.textContent ?? String(one)).join(""); }
}
globalThis.window ??= new EventTarget();
globalThis.document = {
  createElement: tag => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
};
