// The little of a document that a page draws with.
export class Node {
  constructor(tag) { Object.assign(this, { tag, attributes: {}, children: [], dataset: {}, listeners: {} }); }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  addEventListener(name, run) { this.listeners[name] = run; }
  matches() { return true; }
  contains() { return false; }
  get textContent() { return this.children.map(one => one.textContent ?? String(one)).join(""); }
}
globalThis.document = { createElement: tag => new Node(tag) };
