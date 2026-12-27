// The open project. An address names a file by its path in the project, because an id lasts for one session.

/** The screen that opens a named file. */
export function fileAddress(kind, name) {
  if (kind === "run" || kind === "plan") return { page: "results", state: { record: name } };
  return { page: kind === "input" ? "input" : "model", state: { file: name } };
}

export function createFiles(transport, project) {
  let record = null;  // The record that the server has read last.
  const known = path => project.inventory.find(one => one.name === path);
  const open = async (body, visit) => project = await visit.request("/open", body);
  const named = (name, kind) => project.files.find(one => one.name === name && (one.kind === "folder") === kind);

  return {
    get project() { return project; },
    /** The path in the project of a file of the shown folder. */
    pathOf: file => project.inventory.find(one => one.id === file.id)?.name ?? file.name,
    /** The files in the folder of a file, or those of the shown folder for a model that has no file yet. */
    beside(path) {
      if (!path) return project.files;
      if (project.launch_file?.name === path) return project.inventory.filter(one => one.declared);
      const folder = path.slice(0, path.lastIndexOf("/") + 1);
      return project.inventory.filter(one => one.name.startsWith(folder) && !one.name.slice(folder.length).includes("/")).map(one => ({ ...one, name: one.name.slice(folder.length) }));
    },
    /** Reads the shown folder again. */
    async refresh(visit) {
      project = await visit.request("/files", {});
      record = null;
    },
    /** Shows a folder. */
    open: (id, visit) => open({ id }, visit),
    /** The checked record or plan at this path, with the revision of the answer. */
    async openRecord(path, visit, { expected, again } = {}) {
      try {
        const found = await visit(this.find(path, visit, { again }));
        if (!found || !["run", "plan"].includes(found.kind)) return null;
        if (again || found.id !== record?.id || expected && expected !== record.revision) {
          const answer = await visit(open({ id: found.id }, visit));
          record = { ...found, revision: answer.record_revision };
        }
        return record;
      } catch (error) {
        if (error.code !== "not_found") throw error;
        if (record?.name === path) record = null;
        return null;
      }
    },
    /** Opens an example. The server then has another project, so its answer counts even when the person has gone on. */
    async openExample(id) {
      project = await transport.request("/open", { example: id });
      record = null;
      return project;
    },
    /** Shows the folder of a file, where a copy of it belongs. Gives false when there is none. */
    async openFolder(path, visit) {
      while (named("..", true)) await open({ id: named("..", true).id }, visit);
      for (const step of path.split("/").slice(0, -1)) {
        const folder = named(step, true);
        if (!folder || step === "..") return false;
        await open({ id: folder.id }, visit);
      }
      return true;
    },
    /** The file at a path, or null. A folder that nobody has opened yet is opened on the way. */
    async find(path, visit, { again } = {}) {
      const file = known(path), launch = project.launch_file;
      const related = ["plan", "run"].includes(launch?.kind) && path !== launch.name;
      if (file && !(again && related)) return file;
      if (path.startsWith("results-") && path.endsWith(".run.json")) {
        const { files } = await visit.request("/results", { path });
        if (files.length) return files[0];
      }
      if (related) {
        const opened = await visit.request("/related", { name: path });
        if (!opened) return null;
        project = opened;
        return known(path) ?? null;
      }
      if (path === "plan.json" || path.endsWith("/plan.json") || path.endsWith(".plan.json")) {
        const { files } = await visit.request("/results", {});
        const plan = files.find(file => file.kind === "plan" && file.name === path);
        if (plan) return plan;
      }
      return await this.openFolder(path, visit) && named(path.split("/").at(-1), false) ? known(path) : null;
    },
  };
}
