# Model editor dependencies

From this directory, install the locked packages from a populated npm cache and
build the browser module.

```sh
npm ci --offline --ignore-scripts --no-audit --no-fund
npm run build
```

The build produces `../../netlab_ui/static/editor-deps.js` and
`licenses/THIRD-PARTY.txt`. The latter contains the license for every package
that contributes code to the module. To verify reproducibility, build in two
clean copies with the same Node/npm versions and compare both outputs byte for
byte. The installed UI serves the bundled module locally and needs no Node
runtime.
