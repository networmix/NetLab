import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const editor = dirname(fileURLToPath(import.meta.url));
const output = resolve(editor, "../../netlab_ui/static/editor-deps.js");
const licenses = join(editor, "licenses", "THIRD-PARTY.txt");
const result = await build({
  absWorkingDir: editor,
  entryPoints: ["deps.js"],
  outfile: output,
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  minify: true,
  legalComments: "inline",
  banner: { js: "/* Generated from ui/editor/deps.js. See the accompanying third-party licenses. */" },
  metafile: true,
  write: false,
});

const packages = new Set();
for (const entry of Object.values(result.metafile.outputs)) {
  for (const [input, { bytesInOutput }] of Object.entries(entry.inputs)) {
    if (!bytesInOutput || input === "deps.js") continue;
    const parts = input.split("/");
    const start = parts.lastIndexOf("node_modules") + 1;
    if (!start) throw new Error(`Unexpected bundle input: ${input}`);
    const count = parts[start].startsWith("@") ? 2 : 1;
    packages.add(parts.slice(0, start + count).join("/"));
  }
}

const notices = [];
for (const path of [...packages].sort()) {
  const { name, version } = JSON.parse(await readFile(join(editor, path, "package.json"), "utf8"));
  const license = await readFile(join(editor, path, "LICENSE"), "utf8");
  if (!license.trim()) throw new Error(`Empty license for ${name}`);
  notices.push(`${name} ${version}\n\n${license.trimEnd()}\n`);
}

await mkdir(dirname(output), { recursive: true });
await mkdir(dirname(licenses), { recursive: true });
await writeFile(output, result.outputFiles[0].contents);
await writeFile(licenses, notices.join("\n"));
console.log(`${relative(editor, output)} and license text for ${packages.size} bundled packages.`);
