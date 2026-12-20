import {
  ChangeSet, EditorState, MapMode, RangeSet, RangeValue, StateEffect, StateField, Transaction, invertedEffects,
} from "./editor-deps.js";

class LineEnding extends RangeValue {
  point = true;
  startSide = 1;
  endSide = 1;
  mapMode = MapMode.TrackAfter;

  constructor(text) {
    super();
    this.text = text;
  }
}

const ending = new Map(["\n", "\r\n", "\r"].map(text => [text, new LineEnding(text)]));
const lineCommands = new Set(["input", "input.copyline", "move.line", "delete.line"]);

function mapMarks(marks, changes) {
  const mapped = [];
  for (const mark of marks) {
    const position = changes.mapPos(mark.from, 1, MapMode.TrackAfter);
    if (position != null) mapped.push(mark.value.range(position));
  }
  return mapped;
}

const addMarks = StateEffect.define({ map: mapMarks });
const endings = StateField.define({
  create: () => ({ standard: "\n", marks: RangeSet.empty }),
  update(value, transaction) {
    let marks = value.marks.map(transaction.changes);
    for (const effect of transaction.effects) {
      if (effect.is(addMarks)) marks = marks.update({ add: effect.value, sort: true });
    }
    return marks === value.marks ? value : { standard: value.standard, marks };
  },
});

const undoMarks = invertedEffects.of(transaction => {
  const { marks } = transaction.startState.field(endings);
  if (!transaction.docChanged || !marks.size) return [];
  const deleted = [];
  transaction.changes.iterChangedRanges((from, to) => {
    marks.between(from, to, (position, _end, item) => {
      if (position >= from && position < to) deleted.push(item.range(position));
    });
  });
  return deleted.length ? [addMarks.of(deleted)] : [];
});

function separatorAt(marks, standard, position) {
  const next = marks.iter(position);
  return next.value && next.from === position ? next.value.text : standard;
}

function adjacentSeparator(state, document, position) {
  const row = state.doc.lineAt(position);
  const boundary = row.number < state.doc.lines ? row.to : row.from - 1;
  return boundary < 0 ? document.standard : separatorAt(document.marks, document.standard, boundary);
}

function normalizeEdit(transaction) {
  if (!transaction.docChanged || transaction.isUserEvent("undo") || transaction.isUserEvent("redo")) return transaction;

  const state = transaction.startState;
  const document = state.field(endings);
  const { standard } = document;
  // Line commands generate logical LF boundaries. Text input carries source bytes.
  const generated = lineCommands.has(transaction.annotation(Transaction.userEvent)) ? new Set() : null;
  const fixes = [];
  const inserted = [];
  const boundaries = [];
  let removed = 0;
  transaction.changes.iterChanges((from, _to, start, end, text) => {
    boundaries.push(start - removed - 1);
    const raw = text.toString();
    if (/[\r\n]/.test(raw)) {
      const preferred = generated ? adjacentSeparator(state, document, from) : "\n";
      for (const match of raw.matchAll(/\r\n|\r|\n/g)) {
        const offset = start + match.index;
        const logical = offset - removed;
        const separator = match[0] === "\n" ? preferred : match[0];
        if (match[0] === "\n") generated?.add(logical);
        if (match[0] !== "\n") fixes.push({ from: offset, to: offset + match[0].length, insert: "\n" });
        if (separator !== standard) inserted.push(ending.get(separator).range(logical));
        removed += match[0].length - 1;
      }
    }
    boundaries.push(end - removed - 1);
  });
  if (!document.marks.size && !inserted.length && !fixes.length) return transaction;

  const normalization = ChangeSet.of(fixes, transaction.newDoc.length, "\n");
  const normalized = fixes.length ? normalization.apply(transaction.newDoc) : transaction.newDoc;
  let added = inserted;
  const possibleSeams = new Set(boundaries);
  const pairs = [...possibleSeams].filter(position =>
    position >= 0 && normalized.sliceString(position, position + 2) === "\n\n");

  let corrections = normalization;
  if (pairs.length) {
    const marks = document.marks.map(transaction.changes.compose(normalization)).update({ add: added, sort: true });
    const compatible = new Set();
    const retagged = [];
    const merged = [];
    for (const position of pairs) {
      if (separatorAt(marks, standard, position) !== "\r"
          || separatorAt(marks, standard, position + 1) !== "\n") continue;
      if (generated) {
        const boundary = generated.has(position) && !generated.has(position + 1) ? position : position + 1;
        compatible.add(boundary);
        if (!generated.has(boundary)) retagged.push({ from: boundary, to: boundary + 1, insert: "\n" });
      } else {
        merged.push(position);
      }
    }
    if (compatible.size) {
      // Prefer changing an inserted break, otherwise retain the preceding break.
      added = added.filter(mark => !compatible.has(mark.from));
      if (standard !== "\r\n") {
        for (const position of compatible) added.push(ending.get("\r\n").range(position));
      }
      if (retagged.length) {
        // Record the old separator in history by replacing its normalized LF in place.
        corrections = normalization.compose(ChangeSet.of(retagged, normalized.length, "\n"));
      }
    }
    if (merged.length) {
      // Adjacent literal CR and LF together spell a single physical break.
      const fusion = ChangeSet.of(
        merged.map(from => ({ from, to: from + 2, insert: "\n" })), normalized.length, "\n");
      added = mapMarks(added, fusion);
      if (standard !== "\r\n") {
        for (const position of merged) added.push(ending.get("\r\n").range(fusion.mapPos(position, -1)));
      }
      corrections = normalization.compose(fusion);
    }
  }

  if (corrections.empty && !added.length) return transaction;
  return [transaction, {
    changes: corrections,
    selection: transaction.newSelection.map(generated ? normalization : corrections, 1),
    effects: added.length ? addMarks.of(added) : undefined,
    sequential: true,
  }];
}

export function lineDocument(text) {
  let standard = "\n";
  const exceptions = [];
  if (text.includes("\r")) {
    const counts = { "\n": 0, "\r\n": 0, "\r": 0 };
    for (const match of text.matchAll(/\r\n|\r|\n/g)) counts[match[0]] += 1;
    for (const style of ending.keys()) {
      if (counts[style] > counts[standard]) standard = style;
    }
    let removed = 0;
    text = text.replace(/\r\n|\r|\n/g, (separator, at) => {
      if (separator !== standard) exceptions.push(ending.get(separator).range(at - removed));
      removed += separator.length - 1;
      return "\n";
    });
  }
  return {
    text,
    extension: [endings.init(() => ({ standard, marks: RangeSet.of(exceptions) })),
      undoMarks, EditorState.transactionFilter.of(normalizeEdit)],
  };
}

export function sourceText(state, text) {
  const { standard, marks } = state.field(endings);
  const regular = standard === "\n" ? slice => slice : slice => slice.replaceAll("\n", standard);
  if (!marks.size) return regular(text);
  let from = 0;
  const pieces = [];
  for (let cursor = marks.iter(); cursor.value; cursor.next()) {
    pieces.push(regular(text.slice(from, cursor.from)), cursor.value.text);
    from = cursor.from + 1;
  }
  pieces.push(regular(text.slice(from)));
  return pieces.join("");
}
