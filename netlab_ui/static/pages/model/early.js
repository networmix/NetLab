// The choices of a person that need what NetLab says about the text on the page. A choice can come before the answer, and
// it can take time itself, when NetLab has to accept it. So they are made one after another, each for the text that the
// one before has left, and none is lost without a word.

/**
 * `answered()` tells whether NetLab has answered about the present text, `text()` is that text, and `opening()` tells one
 * opening of a file from the next. `ask()` asks NetLab again when its answer has not come, `stop()` ends the choice that
 * NetLab is looking at, and `changed()` is called when a choice begins or ends to wait.
 */
export function createChoices({ answered, text, opening, ask, stop, changed }) {
  const waiting = [];
  let making = null;

  function end(one, said) { one.done = true; one.said = said; one.resolve(said); }
  function drop(one) {
    const at = waiting.indexOf(one);
    if (at < 0) return;
    waiting.splice(at, 1);
    end(one, false);
    changed();
  }

  function take() {
    while (!making && waiting.length) {
      const [one] = waiting;
      if (one.opening !== opening()) { waiting.shift(); end(one, false); continue; }
      if (!answered()) return;
      waiting.shift();
      const before = text();
      let said;
      try { said = one.make(); } catch (error) { one.reject(error); continue; }
      if (!said?.then) { end(one, said); continue; }
      making = one;
      said.then(result => {
        making = null;
        if (one.done) return;
        // Something else has changed the text or stopped the choice while NetLab looked at it, so it is made once more.
        if (result === false || typeof result === "string" && text() !== before) waiting.unshift(one); else end(one, result);
      }, error => { making = null; one.reject(error); }).then(() => { take(); changed(); });
    }
  }
  const open = () => [...making && !making.done ? [making] : [], ...waiting];

  return {
    get waiting() { return open().length > 0; },
    /** Makes the choices that waited for an answer. */
    take,
    /**
     * Makes a choice now or when it can be made. `key` names its field, where a new choice takes the place of one that
     * still waits. The answer is what `make` says, or false for a choice that was taken back. A promise of it has
     * `drop()`, which takes the choice back while it waits.
     */
    choose(key, make) {
      this.leave(key);
      const one = { key, make, opening: opening(), done: false };
      one.promise = Object.assign(new Promise((resolve, reject) => Object.assign(one, { resolve, reject })), { drop: () => drop(one) });
      waiting.push(one);
      take();
      if (one.done) return one.said;
      if (!making) ask();
      changed();
      return one.promise;
    },
    /** The promise of the choice for a field that is not in the text yet, or null. */
    early: key => open().findLast(one => one.key === key)?.promise ?? null,
    /** Takes back the choice for a field that still waits. */
    leave(key) { for (const one of waiting.filter(each => each.key === key)) drop(one); },
    /** Takes back the last choice. Tells whether there was one. */
    undo() {
      const last = open().at(-1);
      if (!last) return false;
      if (last === making) { end(last, false); stop(); changed(); } else drop(last);
      return true;
    },
  };
}
