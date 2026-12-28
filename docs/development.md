# Develop NetLab

NetLab needs Python 3.11 or later, and CI tests 3.11, 3.12 and 3.13. To set up a
checkout with the same dependencies as CI, you also need Git, which fetches the pinned
sources of the sibling projects, and a C++20 toolchain to build NetGraph-Core. Rendering
a network as PNG and the tests of it need the native Cairo library (`libcairo2` on
Ubuntu). Run these commands from the root of a clean checkout:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dev/requirements-ci.txt '.[dev]'
make check-ci
```

`make check-ci` checks formatting, lint and types and runs the tests. On macOS,
`cairocffi` may not find the Cairo that Homebrew has installed. This command gives the
library path to the Python processes of the check only:

```bash
make PYTHON="env DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix cairo)/lib venv/bin/python" check-ci
```

The [CI requirements](../dev/requirements-ci.txt) pin a commit of each sibling project,
while [pyproject.toml](../pyproject.toml) defines the versions that a user can install.
The `dev` extra includes the extras `visualization` and `geography`.

This installs a copy of NetLab, so repeat the install after you edit code that a command
runs, or the tests that start a subprocess will use the old copy. To avoid that, install
the checkout itself, with `-e '.[dev]'` in the last pip command. `make dev` also
does an editable install, but it takes the sibling projects from the package index, so
it works only if compatible versions are published. The script
[workspace.sh](../.superset/workspace.sh) in `.superset` does the same for a new
worktree: `setup` creates `venv` and installs NetLab in it, and `check` runs `make
check-ci`.

To install the pre-commit hooks, run `python -m pre_commit install --install-hooks`.

The [fixture inventory](../tests/data/README.md) lists the networks that the tests use,
and the [metric verification guide](../dev/METRICS_VERIFICATION.md) explains how the
metrics are checked.

## What CI runs

[CI](../.github/workflows/python-test.yml) builds the packages once per tested Python
version on Ubuntu and once for Python 3.12 on macOS. The following jobs install their
platform's packages and run independently:

- lint and types;
- three parts of the tests, with coverage;
- the archives, live metrics and UI tests against the installed wheel;
- ten parts of the Chromium smoke test and the Node.js suite against the installed UI
  on Ubuntu and macOS, with Python 3.12.

The last job, "All checks", passes only if every other job succeeded. For each Python
version it also compares the results with the list of all collected tests: each test
must have passed in exactly one job. A skipped test or an expected failure does not
count as passed. The job also prints the coverage of the three parts together.

### Repeat the checks of the wheel

`make check-installed` does here what CI does with the wheel. It builds the packages,
installs them in clean environments under `build/installed/` and runs the archive
checks, the live metrics, the UI tests in Python and Node.js, and all Chromium sections. CI calls the same
script, [check_installed.sh](../dev/check_installed.sh), one stage at a time. The UI
tests need Node.js 22.12 or later, because the client imports JSON modules with `with {
type: "json" }`. As in CI, a skipped test fails the stage.

If the packages cannot be built, the target stops, because the other stages have nothing
to check. After a failure in another stage the rest still run, and the target fails at
the end. Run `bash dev/check_installed.sh build/installed browser` to repeat all
Chromium sections. To run one of the ten parts, prepare the environment once and
choose a part with `--part K/N`, for example:

```sh
bash dev/check_installed.sh build/installed browser-environment
bash dev/check_installed.sh build/installed browser --part 2/10
```

If one part takes much longer than the others, update `LONG_SECTION_SECONDS` in
`ui/tests/browser_smoke.py` from the `DONE` lines of the logs.

The stages test the wheel that is already built, so repeat the whole target after a
change to the code. If Chromium does not start on Linux because system libraries are
missing, install them with
`build/installed/netlab-browser/bin/python -m playwright install-deps chromium` and
repeat the `browser` stage.

### The parts of the tests

`make test PART=2/3` runs the second of the three parts. A part consists of whole test
files. [suite_parts.py](../dev/suite_parts.py) goes through the files from the longest
to the shortest and gives each one to the part that is shortest so far, using the times
in [suite_times.json](../dev/suite_times.json). A file without a time counts as an
average one, so a new file needs no entry. When the parts of CI begin to differ in
length, download the `results-3.13-part-*` artifacts of a run and update the times from
them:

```bash
python dev/suite_parts.py times results-3.13-part-*/junit.xml
```

## Check a commit before merging

`dev/accept.py` runs the CI matrix on your machine. It exports the commit at `HEAD` and
tests the export, so uncommitted changes are not included. The command needs
`python3.11`, `python3.12`, `python3.13`, Git, Make, Node.js 22.12 or later and a C++20
toolchain on PATH and native Cairo. It downloads packages and Chromium and binds a loopback port.
Give it a work directory outside the source trees:

```bash
python3.13 -I dev/accept.py /tmp/netlab-check
```

In this form it is the **release check**: pip takes the sibling projects from the
package index, within the versions that NetLab allows. A passing run ends with `PASSED |
release check with published dependencies`. Require it before every release.

To test a commit of a sibling project instead of a published version, name its checkout
and a revision, for example the current Model and TopoGen:

```bash
python3.13 -I dev/accept.py /tmp/netlab-check \
  --model ../NetLab-Model HEAD --topogen ../NetLab-TopoGen HEAD
```

`--netgraph`, `--sim` and `--core` take the same two arguments. The result applies only
to this combination. The version number does not show the difference, because a wheel
built from a commit can have the same version as a published one. The last line
therefore names each local commit and says whether it matches the one that the [CI
requirements](../dev/requirements-ci.txt) pin. To check exactly what CI will use, pass
the pinned revisions of all five projects.

The Python versions run one after another, and within a version up to five jobs run at
the same time. They are those of CI, including `twine check --strict` for both archives
and the installed Node.js and Chromium checks on 3.12. The command runs on the
local operating system. CI runs its own checks on Ubuntu and macOS.

The table at the end lists the commit of every source with the number of uncommitted
paths that were ignored, and the status and time of each check. `INDEX` marks a project
that came from the package index. A failed check, a skipped test, a missing result and
an interruption all make the command fail. Logs, sources, wheels and environments stay
in a new directory under the work directory, whose name is printed first. Look there at
`VERSION/STAGE.log` for a failed check, and at `VERSION/each-test-once.log` for tests
that are missing, skipped or run twice.

## Check local engine and generator changes

To run the lint, the type check and the tests of NetLab with your own changes to
NetGraph, NetGraph-Core and NetLab-TopoGen, including uncommitted ones, pass the three
checkouts to the integration script:

```bash
bash dev/check_ngraph_integration.sh /path/to/NetGraph /path/to/NetGraph-Core /path/to/NetLab-TopoGen
```

It needs an existing `venv` in the NetLab checkout. The script builds Core, installs
everything in a temporary environment and takes NetLab-Sim and the other dependencies
from the package index. The state of the sources, the versions and the results are kept
in a new directory under `build/ngraph-integration/`. If a checkout changes while the
tests run, the script fails.

## Search random networks

`tests/test_nets.py` asks questions about small random networks and compares the answers
with a count made from the document alone. It covers what fails and what is lost,
`netlab diff`, the price of capacity, the largest scale with the boundary that holds it,
and the largest flow. After a change to how failures are read or compared, or to the
search for a boundary, search longer than the suite does:

```bash
python -m tests.nets failures --first 100000 --cases 5000
python -m tests.nets limits --first 100000 --cases 5000
```

A search ends at the first wrong answer and saves a small network that shows it in
`build/nets`. It also ends after ten minutes, or after the time that you set with
`--seconds`. It tests the installed packages, so you can use it on another checkout of
NetLab-Model, NetGraph or NetLab-Sim by installing that first.

The [module](../tests/nets/__init__.py) says what the search cannot find, and
`NOT_WRITTEN` in [fields.py](../tests/nets/fields.py) lists the fields that no network
uses. After a new field is added to the language, the suite fails until a network uses
the field or the list says why none does.

## Release NetLab

The workflow [publish.yml](../.github/workflows/publish.yml) uploads to PyPI the files
that are attached to a GitHub release. It starts when the release is published, and
pushing a tag does not start it. The release needs a tag such as `v0.12.0` and exactly
three files: the wheel, the source archive and `SHA256SUMS` with the checksums of both.
The workflow stops if a file is missing, extra or changed.

1. Release the sibling packages that NetLab needs first, in the order NetGraph-Core,
   NetLab-Model, NetLab-Sim, NetGraph, NetLab-TopoGen. NetGraph needs the three before it.
   Wait after each until this command finds the new version, for example:

   ```bash
   python -m pip download --no-cache-dir --no-deps netlab-model==0.5.0
   ```

   Then wait a few more minutes before you start the CI of a package that needs it. The
   servers of PyPI and the HTML and JSON forms of its index are updated separately, so
   CI can still get the old list of versions. If an install in CI does not find the
   version, run the failed jobs again with `gh run rerun RUN --failed`, where `RUN` is
   the ID of the CI run.
2. In one commit, set the version and the dependency ranges in `pyproject.toml`, the
   pins in `dev/requirements-ci.txt`, the version and date in `CHANGELOG.md` and the
   version in the `blob/v…` links of the documentation.
3. From a clean checkout of that commit, run `make check-installed`. Push the commit,
   wait until CI passes on `main`, then push the tag.
4. Take the archives that passed the check, add their checksums and attach the three
   files to a draft, so that the release is complete when it is published:

   ```bash
   cd build/installed/packages/dist
   shasum -a 256 netlab-* > SHA256SUMS
   python -m twine check --strict netlab-*
   gh release create v0.12.0 --verify-tag --draft --title "NetLab 0.12.0" \
     --notes-file /path/to/notes.md netlab-* SHA256SUMS
   ```

5. Publish the draft with `gh release edit v0.12.0 --draft=false`. When the workflow has
   finished, check the index as in step 1, with `netlab==0.12.0`.
