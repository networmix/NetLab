// The little of a document that a dialog with a form needs. An event goes to the listeners of a node and of those above it.
class Node {
  constructor(tag) { Object.assign(this, { tagName: tag, attributes: {}, children: [], dataset: {}, listeners: {}, parent: null, value: "", checked: false, disabled: false, hidden: false }); }
  get ownerDocument() { return globalThis.document; }
  get isConnected() { return this === globalThis.document.body || Boolean(this.parent?.isConnected); }
  get classList() { return { add() {}, remove() {}, toggle() {} }; }
  get textContent() { return this.children.map(one => one.textContent ?? String(one)).join(""); }
  set textContent(text) { this.replaceChildren(text); }
  setAttribute(name, value) { this.attributes[name] = value; if (name === "disabled" || name === "hidden") this[name] = true; if (name === "value") this.value = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  removeAttribute(name) { delete this.attributes[name]; if (name === "disabled" || name === "hidden") this[name] = false; }
  append(...nodes) { for (const one of nodes) { if (one instanceof Node) one.parent = this; this.children.push(one); } }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  remove() { const { children } = this.parent; children.splice(children.indexOf(this), 1); this.parent = null; }
  matches(selector) { return selector.split(", ").includes(this.tagName); }
  contains(node) { return node === this || this.children.some(one => one instanceof Node && one.contains(node)); }
  querySelectorAll(selector) {
    const [, tag, name, value] = /^(\w+)(?:\[(\w+)=(\w+)\])?$/.exec(selector);
    return this.children.filter(one => one instanceof Node).flatMap(one => [...one.tagName === tag && (!name || one.attributes[name] === value) ? [one] : [], ...one.querySelectorAll(selector)]);
  }
  matches(selector) { return selector.split(",").some(tag => tag.trim() === this.tagName); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  addEventListener(name, run) { (this.listeners[name] ??= []).push(run); }
  /** Every listener runs at the event itself, as in a browser. Resolves when all of them have finished. */
  send(type) {
    const all = [];
    for (let node = this; node; node = node.parent) all.push(...(node.listeners[type] ?? []).map(run => run({ type, target: this, preventDefault() {} })));
    return Promise.all(all);
  }
  matches() { return false; }
  focus() {}
  showModal() {}
  show() {}
  close() { if (this.parent) this.send("close"); }
}
globalThis.document = { createElement: tag => new Node(tag), activeElement: null, addEventListener() {} };
globalThis.document.body = new Node("body");
