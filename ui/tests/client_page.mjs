import { setMaxListeners } from "node:events";

// The part of a browser page that the workspace modules use without layout: elements, attributes and direct events.
class Text {
  constructor(text) { this.data = text; }
  get textContent() { return this.data; }
  remove() { detach(this); }
}

function detach(node) {
  const siblings = node.parentNode?.childNodes;
  if (siblings) siblings.splice(siblings.indexOf(node), 1);
  node.parentNode = null;
}

const simple = /^([a-z][\w-]*)?((?:[#.][\w-]+|\[[\w-]+(?:=(?:"[^"]*"|[\w-]+))?\]|:checked)*)$/i;

class PageElement extends EventTarget {
  constructor(tag) {
    super();
    this.localName = tag.toLowerCase();
    this.tagName = tag.toUpperCase();
    this.childNodes = [];
    this.parentNode = null;
    this.attributes = new Map();
    this.style = { setProperty() {} };
    this.scrollTop = 0;
    const node = this;
    const name = key => `data-${String(key).replace(/[A-Z]/g, letter => `-${letter.toLowerCase()}`)}`;
    this.dataset = new Proxy({}, {
      get: (_, key) => node.attributes.get(name(key)),
      set: (_, key, value) => { node.setAttribute(name(key), value); return true; },
      deleteProperty: (_, key) => { node.removeAttribute(name(key)); return true; },
    });
    const classes = () => new Set((node.getAttribute("class") ?? "").split(/\s+/).filter(Boolean));
    const write = set => node.setAttribute("class", [...set].join(" "));
    this.classList = {
      add: (...names) => write(new Set([...classes(), ...names])),
      remove: (...names) => write(new Set([...classes()].filter(item => !names.includes(item)))),
      contains: item => classes().has(item),
      toggle(item, on = !classes().has(item)) { this[on ? "add" : "remove"](item); return on; },
    };
  }

  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  toggleAttribute(name, on = !this.hasAttribute(name)) { if (on) this.setAttribute(name, ""); else this.removeAttribute(name); }
  get id() { return this.getAttribute("id") ?? ""; }
  get value() { return this.current ?? this.getAttribute("value") ?? (this.localName === "option" ? this.textContent : ""); }
  set value(value) { this.current = String(value); }
  get options() { return this.querySelectorAll("option"); }
  get selectedOptions() { return this.options.filter(item => item.value === this.value); }

  get children() { return this.childNodes.filter(node => node instanceof PageElement); }
  get childElementCount() { return this.children.length; }
  get firstElementChild() { return this.children[0] ?? null; }
  get lastElementChild() { return this.children.at(-1) ?? null; }
  get firstChild() { return this.childNodes[0] ?? null; }
  get parentElement() { return this.parentNode; }
  get isConnected() { return this === document.documentElement || Boolean(this.parentNode?.isConnected); }
  get textContent() { return this.childNodes.map(node => node.textContent).join(""); }
  set textContent(text) { this.replaceChildren(String(text)); }

  insert(at, nodes) {
    const added = nodes.map(node => typeof node === "object" && node !== null ? node : new Text(String(node)))
      .flatMap(node => node.localName === "#fragment" ? [...node.childNodes] : [node]);
    added.forEach(detach);
    this.childNodes.splice(at, 0, ...added);
    for (const node of added) node.parentNode = this;
  }
  append(...nodes) { this.insert(this.childNodes.length, nodes); }
  prepend(...nodes) { this.insert(0, nodes); }
  before(...nodes) { this.parentNode.insert(this.parentNode.childNodes.indexOf(this), nodes); }
  after(...nodes) { this.parentNode.insert(this.parentNode.childNodes.indexOf(this) + 1, nodes); }
  replaceChildren(...nodes) { [...this.childNodes].forEach(detach); this.append(...nodes); }
  remove() { detach(this); }
  contains(node) { return node === this || Boolean(node?.parentNode && this.contains(node.parentNode)); }

  matches(selector) {
    return selector.split(",").some(part => {
      const above = part.lastIndexOf(" > ");
      if (above >= 0 && !this.parentNode?.matches(part.slice(0, above))) return false;
      const [, tag, rest] = part.slice(above >= 0 ? above + 3 : 0).trim().match(simple) ?? [];
      if (rest === undefined) throw new Error(`This page does not read the selector ${selector}`);
      return (!tag || tag === this.localName) && (rest.match(/[#.:][\w-]+|\[[^\]]+\]/g) ?? []).every(item => {
        if (item[0] === "#") return this.id === item.slice(1);
        if (item === ":checked") return this.checked;
        if (item[0] === ".") return this.classList.contains(item.slice(1));
        const [name, value] = item.slice(1, -1).split("=");
        return value === undefined ? this.hasAttribute(name) : this.getAttribute(name) === value.replace(/^"|"$/g, "");
      });
    });
  }
  closest(selector) { return this.matches(selector) ? this : this.parentNode?.closest(selector) ?? null; }
  querySelectorAll(selector) {
    return this.children.flatMap(node => [...(node.matches(selector) ? [node] : []), ...node.querySelectorAll(selector)]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }

  focus() { document.activeElement = this; }
  get ownerDocument() { return document; }
  scrollTo(left, top) { this.scrollLeft = left; this.scrollTop = top; }
  scrollIntoView() {}
}

for (const name of ["hidden", "disabled", "checked", "open"]) {
  Object.defineProperty(PageElement.prototype, name, {
    get() { return this.hasAttribute(name); },
    set(value) { this.toggleAttribute(name, Boolean(value)); },
  });
}

const page = new PageElement("html");
const body = new PageElement("body");
page.append(body);
// Every workspace of a run adds its own listener to the one window.
setMaxListeners(0);
globalThis.Element = PageElement;
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.window = Object.assign(new EventTarget(), {
  location: { hash: "" }, sessionStorage: { getItem: () => null }, matchMedia: () => ({ matches: false, addEventListener() {} }),
});
globalThis.document = {
  documentElement: page, body, activeElement: body,
  createElement: tag => new PageElement(tag),
  createElementNS: (_, tag) => new PageElement(tag),
  createDocumentFragment: () => new PageElement("#fragment"),
  getElementById: id => page.querySelector(`#${id}`),
  querySelector: selector => page.querySelector(selector),
};
for (const id of ["project", "nav", "example", "main", "footer", "status"]) {
  const part = new PageElement("div");
  part.setAttribute("id", `workspace-${id}`);
  body.append(part);
}

export const settle = () => new Promise(resolve => setTimeout(resolve, 0));

// A transport whose replies wait: release() answers every request sent so far and those that follow from them.
export function heldTransport(replies) {
  const sent = [];
  const waiting = [];
  return {
    sent, waiting,
    request(path, body) {
      sent.push(path);
      return new Promise((resolve, reject) => waiting.push({ path, resolve, reject, reply: replies(path, body) }));
    },
    async release(until = () => false) {
      while (waiting.length && !until(waiting[0])) {
        const { resolve, reply } = waiting.shift();
        resolve(structuredClone(reply));
        await settle();
      }
    },
  };
}
