# Model editor dependencies

The text editor of the [local workspace](../README.md) is built from CodeMirror
and a YAML parser. This directory pins these packages and bundles the parts
listed in `deps.js` into one browser module, which NetLab ships and serves
locally, so an installed workspace needs no Node.

To change the bundle, edit `deps.js` or the versions in `package.json`, then
run these commands here. The first installs the locked packages from an npm
cache that already contains them; without such a cache, leave out `--offline`.

```sh
npm ci --offline --ignore-scripts --no-audit --no-fund
npm run build
```

The build writes `../../netlab_ui/static/editor-deps.js` and
`licenses/THIRD-PARTY.txt`, which has the license of every package that
contributes code to the module. Commit both files. The build is meant to be
reproducible: to check it, build in two clean copies with the same versions of
Node and npm and compare both outputs byte for byte.
