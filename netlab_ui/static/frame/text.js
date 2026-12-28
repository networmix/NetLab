// The words of the frame. A text is a name, a value or a question. Explanations are in tooltips and in Help.
export const text = {
  sections: { model: "Model", outline: "Outline", results: "Results" },
  file: { none: "Untitled model", unknownModel: "Unknown model", menu: "Files", fresh: "New model", empty: "No files", browse: "Browse files and folders", models: "Models and results", truncated: "Some results are listed only in Browse files and folders.", examples: "Examples", refresh: "Read the folder again", changedElsewhere: "Another tab opened a different project, where you can keep editing your text as a new model." },
  missing: { page: page => `There is no page “${page}”.`, file: path => `There is no file ${path} in this project.` },
  theme: { title: "Theme", system: "System", light: "Light", dark: "Dark" },
  leave: { title: "Your last changes are not saved.", stay: "Keep editing", go: "Discard them", meanwhile: "The open model changed while the other file was read." },
  changed: "Not done, because the model has changed since it was checked.",
  leftUnsaved: "Nothing was saved, because the page or window was closed.",
  left: "The run has not started, because its page or window was closed.",
  close: "Close", saved: "Saved", unsaved: "Not saved", loading: "Loading",
  waits: { busy: "Waiting for NetLab to finish an earlier reading", "record-reading": "Reading the saved results" },
  start: {
    noKey: "Open the address that netlab ui printed.", ended: "This session has ended. Run netlab ui again.",
    storage: "Allow this page to store data, and open the address again.", failed: "The project did not open.", again: "Try again",
  },
  run: {
    start: n => n > 1 ? `Run ${n.toLocaleString("en-US")}` : "Run", checking: "Checking the model", good: "✓ No errors", checkFailed: "Model check failed", sourceUnavailable: "The source or its inputs are unavailable.", chooseRun: "Choose a run of the study.",
    progress: "Progress", preparing: "Preparing", running: "Running", ready: (done, total) => `${done} of ${total} ${total === 1 ? "run" : "runs"} finished`, seconds: n => `${n} s`, stop: "Stop", stopping: "Stopping",
    stopFile: name => `Stop ${name}`, forFile: name => `${name} · `,
    done: "The run has finished.",
    status: { completed: "finished", refused: "refused", timeout: "timed out", failed: "failed", not_answered: "not answered" }, open: "Open the results", none: "The run gave no results.", without: name => `The run gave no result for ${name}.`, lost: "NetLab does not answer.",
  },
  record: {
    modelChanged: "The model has changed since this run.", sameModel: "Open the run of this model", again: "Run again",
    restore: "Use the model of this run", versions: "Input versions", versionsUnavailable: "Input versions unavailable", ways: "What to do",
    hasChanged: other => ` has changed since ${other ? "the other" : "this"} run`, isUnavailable: " is unavailable",
    inputsChanged: (n, more = "") => `${n} ${more}${n === 1 ? "input" : "inputs"} changed or unavailable`,
    changed: "The results have changed since this link was made.", current: "Show new results",
    status: { refused: "Run refused", timeout: "Run timed out", failed: "Run failed", not_answered: "Run not answered" },
    noQuestions: "The model has no questions.", addQuestion: "Add a question", whereToAdd: "To add a question, open the model and use + in Questions.", model: "Open the model",
    historicalLine: " (line at the time of the run)", fullReason: "Show full reason", missingInputs: "Missing inputs",
    line: (file, line) => `${file}, line ${line}`, more: (shown, total) => `${shown} of ${total} runs shown`,
  },
  skip: "Skip to the map",
  help: {
    title: "Help", more: "More", find: "Search Help", nothing: "Nothing found", back: "All topics", guides: "Guides", metrics: "Metrics",
  },
};
