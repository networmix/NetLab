# Develop NetLab

From the root of a clean checkout, use Python 3.11–3.13 to install the same
dependencies as CI. This requires Git to fetch the pinned sources and a
C++20 toolchain to build NetGraph-Core. Optional PNG rendering and its
tests need native Cairo (`libcairo2` on Ubuntu).

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dev/requirements-ci.txt '.[dev,sim]'
make check-ci
```

On macOS, if `cairocffi` cannot find an installed Homebrew Cairo, use the
following command. The library path applies only to Python processes
launched by this check.

```bash
make PYTHON="env DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix cairo)/lib venv/bin/python" check-ci
```

The [CI requirements file](../dev/requirements-ci.txt) pins the sibling
projects for source-checkout verification. [pyproject.toml](../pyproject.toml)
defines the supported versions. The `dev` extra includes visualization and
TopoGen's geography dependencies. The `sim` extra supplies NetLab-Sim for
time tests and type checking.

`make check-ci` checks formatting, lint, types, model runs and metrics from
published records. After editing a core command or the code it calls,
repeat the install before running the suite so subprocess tests use your
changes. For an editable verification install, replace the last pip
command with `python -m pip install -r dev/requirements-ci.txt -e '.[dev,sim]'`.
`make dev` assumes that pip can already resolve compatible sibling packages.

See also the [fixture inventory](../tests/data/README.md)
and [metric verification guide](../dev/METRICS_VERIFICATION.md).

To set up pre-commit hooks, run `python -m pre_commit install --install-hooks`.
In Superset, the Run button executes `make check-ci`.

## Check a commit before merging

Run the CI matrix locally from a checkout of the NetLab commit to check.
Put `python3.11`, `python3.12`, `python3.13`, Git, Make, Node.js and a C++20
toolchain on PATH. Install native Cairo. The run needs network access to the
package index and Chromium downloads and permission to bind a loopback port.

```bash
python3.13 -I dev/accept.py /tmp/netlab-check
```

Run without switches for the **release check**. Pip resolves published
dependencies within the package requirements. A passing run ends with
`PASSED | release check with published dependencies`.

To try local commits, give each project its checkout and a revision.
For example, to check the current Model and TopoGen, run

```bash
python3.13 -I dev/accept.py /tmp/netlab-check \
  --model ../NetLab-Model HEAD --topogen ../NetLab-TopoGen HEAD
```

The other switches are `--netgraph`, `--sim` and `--core`, each with the same
two arguments. Each switch replaces a published dependency for this run.
The last line gives `PASSED` or `FAILED`, the failed checks, and each local
commit alongside the revision pinned in the exported NetLab commit's
[CI requirements](../dev/requirements-ci.txt). A local wheel can have the
same version as a published wheel and contain different code. A pass with
local commits applies only to that combination. To verify the CI dependency
choices before merging, pass all five pinned revisions using the switches
above. A different or unknown pin leaves that combination unverified.
Before releasing, run without switches and require a passing release check.

Use a work directory outside the source trees. The command exports NetLab
HEAD and the requested commits once. Each exported source row counts the uncommitted
paths it ignored, including untracked files visible to Git.
The command prints a new directory under the work directory for the logs,
sources, wheels and environments. Keep it to investigate failures.

Python versions run in sequence. Within one version up to five jobs run
together. The three test parts include Cairo rendering and CLI interrupts.
The UI tests use real ports. Each test process has a private terminal, even
when the command runs in the background. After the installs without and with
Sim, the wheel job runs `twine check --strict` on both archives.
Chromium runs the repository smoke scenario on 3.12 as in CI. The command
does not run the Linux CI environment.
The final table gives source commits, installed versions, elapsed seconds
and the result of each check. `INDEX` describes the source of a dependency.
A skipped test, a missing result, a failed check or an interruption makes
the command fail. See `VERSION/STAGE.log` in the printed directory and
`VERSION/each-test-once.log` for missing, skipped or duplicate cases.

## Search random networks

`tests/test_nets.py` compares Model, the solvers, `netlab diff` and the price of
capacity with a count made from the document alone, on small random networks. It also
compares the largest scale, the boundary that holds it and the largest flow with every
cut. After a change to how failures are read or compared, or to the search for a
boundary, search longer than the suite does:

```bash
python -m tests.nets failures --first 100000 --cases 5000
python -m tests.nets limits --first 100000 --cases 5000
```

The search stops at the first wrong answer and saves a small network that shows it
in `build/nets`. It checks the packages that are installed, so it also tests another
checkout of NetLab-Model, NetGraph or NetLab-Sim. The [module](../tests/nets/__init__.py)
says what it cannot find, and `NOT_WRITTEN` in
[fields.py](../tests/nets/fields.py) lists the fields that no network uses. A new
field of the language fails the suite until a network writes it or the list says why not.

## What CI runs

[CI](../.github/workflows/python-test.yml) builds the packages once for each
Python version. These jobs then install them and run at the same time, and a
failed job does not stop the others:

- lint and types;
- three parts of the tests, with coverage;
- the archives, live metrics and UI tests against the installed wheel;
- the UI in Chromium, on Python 3.12 only.

The last job, "All checks", passes only if every other job succeeded. For each
Python version it also compares the results with the list of all collected
tests: each test must have passed in exactly one job, on that version. A
skipped test or an expected failure does not count. The job prints the
coverage of the three parts together.

`make check-installed` repeats here what CI does with the wheel: it builds the
packages, installs them in clean environments under `build/installed/` and runs
the archive checks, the live metrics, the UI tests and the Chromium scenario.
CI calls the same script, [check_installed.sh](../dev/check_installed.sh), one
stage at a time. Use Node.js 22.12 or later for the UI tests so that the client
can import JSON modules with `with { type: "json" }`. As in CI, each test must
run and pass, and a skipped test fails the stage.

If the packages cannot be built, the target stops, because the other stages have
nothing to check. After a failure in any other stage the rest still run, and the
target fails at the end. To repeat one stage, name it, for example
`bash dev/check_installed.sh build/installed browser`. After a change to the
code, repeat the whole target, because the stages test the wheel that is already
built. If Chromium does not start on Linux because system libraries are missing,
install them with
`build/installed/netlab-browser/bin/python -m playwright install-deps chromium`
and repeat the `browser` stage.

`make test PART=2/3` runs the second part. The parts are made of whole test
files: [suite_parts.py](../dev/suite_parts.py) takes the files from the longest
to the shortest and gives each to the part that is shortest so far. The times
are in [suite_times.json](../dev/suite_times.json). A file that is not there
counts as an average one, so a new file needs no entry. When the parts drift
apart, download the `results-3.13-part-*` artifacts of a CI run and update the
times from them:

```bash
python dev/suite_parts.py times results-3.13-part-*/junit.xml
```

## Check local engine and generator changes

Pass the paths of your NetGraph, NetGraph-Core and NetLab-TopoGen checkouts
to the integration script.

```bash
bash dev/check_ngraph_integration.sh /path/to/NetGraph /path/to/NetGraph-Core /path/to/NetLab-TopoGen
```

The script builds Core and installs
`.[dev,sim]` with the selected NetGraph checkout. The temporary environment
installs the selected TopoGen checkout with its `geography` extra and
installs NetLab-Sim for type checking and time questions. The script saves
source revisions, dependency versions and results under `build/ngraph-integration/`.

## Release NetLab

[publish.yml](../.github/workflows/publish.yml) uploads to PyPI the files that
are attached to a GitHub release. It starts when the release is published; a tag
alone publishes nothing. The release must have a tag such as `v0.11.0` and
exactly three files: the wheel, the source archive and `SHA256SUMS` with the
checksums of both. The workflow stops if a file is missing, extra or changed.

1. Release the sibling packages that NetLab needs first. Wait until this command
   finds the new version, for example:

   ```bash
   python -m pip download --no-cache-dir --no-deps netlab-model==0.4.1
   ```

   Then wait a few more minutes before you start the CI of a package that needs
   it. The servers of PyPI and the HTML and JSON forms of its index are updated
   separately, so CI can still get the old list of versions. If an install in CI
   does not find the version, run the failed jobs again with
   `gh run rerun RUN --failed`, where `RUN` is the ID of the CI run.
2. In one commit, set the version and the dependency ranges in `pyproject.toml`,
   the pins in `dev/requirements-ci.txt`, the version and date in `CHANGELOG.md`
   and the version in the `blob/v…` links of the documentation.
3. From a clean checkout of that commit, run `make check-installed`. Push the
   commit, wait until CI passes on `main`, then push the tag.
4. Take the archives that passed the check, add their checksums and attach the
   three files to a draft, so that the release is complete when it is published:

   ```bash
   cd build/installed/packages/dist
   shasum -a 256 netlab-* > SHA256SUMS
   python -m twine check --strict netlab-*
   gh release create v0.11.0 --verify-tag --draft --title "NetLab 0.11.0" \
     --notes-file /path/to/notes.md netlab-* SHA256SUMS
   ```

5. Publish the draft with `gh release edit v0.11.0 --draft=false`. When the
   workflow has finished, check the index as in step 1, with `netlab==0.11.0`.
