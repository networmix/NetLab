#!/usr/bin/env bash
# Check the NetLab wheel installed in clean environments, outside the checkout.
#
#   bash dev/check_installed.sh WORK          run every stage in the directory WORK
#   bash dev/check_installed.sh WORK STAGE    run one stage; CI gives each its own step
#   bash dev/check_installed.sh WORK browser --part K/N [--single-process]
#                                           run one prepared browser part
#
# Stages:
#   packages     build and check the NetLab archives, and wheel every dependency
#   environment  install all of them for the metrics and ui stages
#   wheel        check the installed wheel, without and with the sim extra
#   metrics      verify live metrics and reopen their records
#   ui           run the UI tests; a skipped test is a failure
#   node         test the JavaScript from the installed wheel
#   browser-environment   install the browser environment and Chromium once
#   browser      run all UI scenarios in Chromium
#
# PYTHON selects the Python of the environments. NETLAB_TEST_VENV moves the
# environment of the metrics and ui stages; a relative path starts at the checkout.
set -euo pipefail

usage() {
  sed -n '2,20s/^# \{0,1\}//p' "$0" >&2
  exit 2
}
if [ "$#" -eq 0 ]; then
  usage
elif [ "$#" -gt 2 ]; then
  [ "$2" = browser ] && [ "$3" = --part ] || usage
  [ "$#" -eq 4 ] || { [ "$#" -eq 5 ] && [ "$5" = --single-process ]; } || usage
fi
checkout="$(cd "$(dirname "$0")/.." && pwd -P)"
mkdir -p "$1"
work="$(cd "$1" && pwd -P)"
packages="$work/packages"
cd "$checkout"

# The caller's settings of Python and pytest could skip checks: PYTHONOPTIMIZE
# removes assertions, and PYTEST_ADDOPTS can select tests.
for name in ${!PYTHON@} ${!PYTEST_@}; do
  [ "$name" = PYTHON ] || unset "$name"
done
export NETLAB_CHECK_EVERY_BUILD=1

if [ "$#" -eq 1 ]; then
  bash dev/check_installed.sh "$work" packages
  failed=""
  for stage in environment wheel metrics ui node browser; do
    echo "== $stage"
    bash dev/check_installed.sh "$work" "$stage" || failed="$failed $stage"
  done
  [ -z "$failed" ] || { echo "Failed stages:$failed" >&2; exit 1; }
  echo "The installed package passed. Checked archives: $packages/dist"
  exit
fi

# Make a clean environment at $1 with the pip version that every stage uses.
new_environment() {
  ${PYTHON:-python3} -m venv --clear "$1"
  "$1/bin/python" -m pip install --upgrade pip==26.3.1
}

# Install into the environment of $1 from the built wheels alone.
install_built() {
  local python="$1"
  shift
  "$python" -m pip install --no-index --find-links "$packages/wheels" "$@"
  "$python" -m pip check
}

# Discover Node tests and account for every other file in the UI test tree.
ui_node_tests() {
  find ui/tests -name __pycache__ -prune -o \( -type f -o -type l \) \
     ! -name '.DS_Store' -print0 | while IFS= read -r -d '' path; do
    case "$path" in
      */test_*.mjs|*.test.mjs) printf '%s\0' "$path" ;;
      */test_*.py|*_test.py|*/conftest.py) ;;
      ui/tests/browser_smoke.py|ui/tests/study-mixed.yaml) ;;
      ui/tests/pages/network_view.py|ui/tests/pages/study_view.py) ;;
      ui/tests/pages/dialog.mjs|ui/tests/pages/document.mjs|\
      ui/tests/pages/netlab.mjs|ui/tests/pages/only.mjs|\
      ui/tests/pages/tips.mjs) ;;
      ui/tests/pages/models/entangled.yaml|ui/tests/pages/models/fibre.yaml|\
      ui/tests/pages/models/sites.yaml) ;;
      *) echo "No installed test stage for $path" >&2; return 1 ;;
    esac
  done
}

tests_python="${NETLAB_TEST_VENV:-$work/netlab-tests}"
case "$tests_python" in /*) ;; *) tests_python="$checkout/$tests_python" ;; esac
tests_python="$tests_python/bin/python"
wheel=("$packages/dist"/netlab-*.whl)

case "$2" in
  packages|local-packages)
    ui_node_tests > /dev/null
    rm -rf "$packages"
    new_environment "$work/netlab-build"
    python="$work/netlab-build/bin/python"
    "$python" -m pip install build
    "$python" -m build --outdir "$packages/dist" .
    "$python" -I "$checkout/dev/check_distributions.py" archives "$packages/dist"
    wheel=("$packages/dist"/netlab-*.whl)
    requirements=("${wheel[0]}[dev,sim]" "playwright==1.55.0")
    if [ "$2" = local-packages ]; then
      # dev/accept.py supplies only the selected source archives. Resolve the
      # remaining dependencies from the index within the project's bounds.
      test -f "$work/sources.txt"
      if [ -s "$work/sources.txt" ]; then
        "$python" -m pip wheel --no-deps --wheel-dir "$packages/local" -r "$work/sources.txt"
        requirements+=("$packages/local"/*.whl)
      fi
    else
      requirements+=(-r dev/requirements-ci.txt)
    fi
    "$python" -m pip wheel --wheel-dir "$packages/wheels" "${requirements[@]}"
    ;;
  environment)
    new_environment "${tests_python%/bin/python}"
    install_built "$tests_python" "$packages/wheels"/*.whl
    "$tests_python" -I -c 'import netlab_sim.frontend'
    ;;
  wheel)
    new_environment "$work/netlab-wheel"
    python="$work/netlab-wheel/bin/python"
    cd "$work"
    install_built "$python" "${wheel[0]}"
    "$python" -I "$checkout/dev/check_distributions.py" default "$packages/dist"
    install_built "$python" "${wheel[0]}[sim]"
    "$python" -I "$checkout/dev/check_distributions.py" sim "$packages/dist"
    # Keep Twine and its dependencies out of both distribution checks above.
    install_built "$python" twine
    "$python" -m twine check --strict "$packages/dist"/*
    ;;
  metrics)
    # Only dev comes from the checkout, so netlab can come only from its wheel.
    cd "$(mktemp -d "$work/netlab-metrics.XXXXXX")"
    ln -s "$checkout/dev" dev
    "$tests_python" - <<'PY'
import sys
from importlib.util import MAGIC_NUMBER, find_spec
from pathlib import Path

assert sys.pycache_prefix is None and not sys.dont_write_bytecode
spec = find_spec("netlab")
assert spec is not None and spec.origin is not None and spec.cached is not None
origin = Path(spec.origin).resolve()
assert origin.is_relative_to(Path(sys.prefix).resolve()), origin
assert Path(spec.cached).read_bytes()[:4] == MAGIC_NUMBER, spec.cached
PY
    "$tests_python" -m dev.verify_metrics --output build/live-metrics
    "$tests_python" - <<'PY'
import json
from pathlib import Path

from netlab import read_run

output = Path("build/live-metrics")
report = json.loads((output / "verification.json").read_text())
assert report["subsets"] == {"cuts": 16, "weight": 136, "area": 5 / 32}
assert report["scale"] == {"scale": "3/8"}
assert report["seeds"]["paired"]["n"] == 5
records = sorted(output.glob("*.run.json"))
assert len(records) == 23, len(records)
for path in records:
    run = read_run(path)
    assert path.name == f"{run.row}.run.json", path
    assert run.status == "completed" and run.reuse_key, (path, run.reuse_refusal)
PY
    ;;
  ui)
    cd "$work"
    pytest=("$tests_python" -I -u -m pytest --import-mode=importlib
      -c "$checkout/pyproject.toml" -o addopts=)
    "${pytest[@]}" --collect-only -q "$checkout/ui/tests" > netlab-ui-suite.txt ||
      { cat netlab-ui-suite.txt; exit 1; }
    "${pytest[@]}" -v -o timeout=120 -o timeout_method=thread \
      --junitxml="$work/results/junit.xml" "$checkout/ui/tests"
    version="$("$tests_python" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    "$tests_python" -I "$checkout/dev/suite_parts.py" check "$version" \
      netlab-ui-suite.txt results/junit.xml
    ;;
  node)
    unset NODE_OPTIONS NODE_PATH
    if ! command -v node > /dev/null || ! node -e '
      const [major, minor] = process.versions.node.split(".").map(Number);
      process.exit(major > 22 || (major === 22 && minor >= 12) ? 0 : 1);
    '; then
      echo "The installed UI tests require Node.js 22.12 or later." >&2
      exit 1
    fi
    new_environment "$work/netlab-node"
    python="$work/netlab-node/bin/python"
    install_built "$python" "${wheel[0]}[sim,geography]"
    installed="$("$python" -I -c 'from sysconfig import get_path; print(get_path("purelib"))')"
    cd "$(mktemp -d "$work/netlab-node-tests.XXXXXX")"
    # The test files import the app through relative paths. Copy the tests so
    # Node resolves those paths here and loads the package from the wheel.
    mkdir -p ui tests/data/models
    cp -R "$checkout/ui/tests" ui/tests
    cp "$checkout/tests/data/models/failover.yaml" tests/data/models/
    ln -s "$installed/netlab_ui" netlab_ui
    ui_node_tests > node-files
    files=()
    while IFS= read -r -d '' path; do
      files+=("$path")
    done < node-files
    test -s node-files || { echo "No UI Node test files found" >&2; exit 1; }
    NETLAB_PYTHON="$python" node --test --test-reporter=tap "${files[@]}" | tee node.tap
    for path in "${files[@]}"; do
      # Node reports the file as a passing subtest if it registers no tests.
      if grep -Fqx "# Subtest: $path" node.tap; then
        echo "No tests ran in $path" >&2
        exit 1
      fi
    done
    grep -Eq '^# tests [1-9][0-9]*$' node.tap
    grep -qx '# skipped 0' node.tap
    grep -qx '# todo 0' node.tap
    ;;
  browser-environment)
    new_environment "$work/netlab-browser"
    python="$work/netlab-browser/bin/python"
    cd "$work"
    install_built "$python" "${wheel[0]}[sim]" playwright
    # Playwright removes old browsers from its folder, so it gets one of its own.
    export PLAYWRIGHT_BROWSERS_PATH="$work/netlab-chromium"
    if [ -n "${CI:-}" ] && [ "$(uname -s)" = Linux ]; then
      "$python" -m playwright install --with-deps chromium
    else
      "$python" -m playwright install chromium
    fi
    ;;
  browser)
    if [ "$#" -eq 2 ]; then
      bash "$checkout/dev/check_installed.sh" "$work" browser-environment
    fi
    python="$work/netlab-browser/bin/python"
    if [ ! -x "$python" ]; then
      echo "Run the browser-environment stage before running a browser part." >&2
      exit 1
    fi
    export PLAYWRIGHT_BROWSERS_PATH="$work/netlab-chromium"
    cd "$work"
    marker="PASS installed NetLab UI browser smoke"
    if [ "$#" -gt 2 ]; then
      marker="$marker part $4"
    fi
    log="$(mktemp "$work/netlab-browser-smoke.XXXXXX")"
    "$python" -I "$checkout/ui/tests/browser_smoke.py" "${@:3}" | tee "$log"
    if [ "$(tail -n 1 "$log")" != "$marker" ]; then
      echo "Browser check did not finish: expected $marker" >&2
      exit 1
    fi
    ;;
  *)
    echo "Unknown stage: $2" >&2
    exit 2
    ;;
esac
echo "Finished installed check: $2"
