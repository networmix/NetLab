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
  addEventListener(name, run) { this.listeners[name] = run; }
  matches() { return true; }
  closest() { return null; }
  hasAttribute(name) { return name in this.attributes; }
  getAttribute(name) { return this.attributes[name] ?? null; }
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
