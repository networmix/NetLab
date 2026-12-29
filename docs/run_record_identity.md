# Installed code and run record reuse

A run record has a reuse key only if NetLab can tell exactly which code produced it. The
key covers the row, its inputs and its settings. It leaves out the number of solver
threads (`settings.workers`), because NetLab can take it from the free processors and
memory of the moment, and it never changes an answer. The key also covers the installed
packages, so before a worker publishes a row, NetLab checks that the files that Python
imported are those that the packages were installed with. If the check fails, the row is
still published with its results, but without a key, and the record gives the reason.
This page describes the check for readers who find such a reason or build tools on the
key.

## What is compared

The identity of a package is the digest of the `RECORD` file of its wheel, as it was
when the process first imported NetLab. Importable files are checked against the hashes
in `RECORD`, and every source file and extension module must have a matching one. Before
publication NetLab reads the `RECORD` files again and requires that the installation is
still the one that the build and solve workers have checked. An editable install, or one
from a local directory, has no fixed contents and never gives a key.

If a wheel is replaced while a worker that has imported it is still running, the row
gives the reason `installation changed during the run`. A new worker can be checked
against the new installation, and its key does not apply to the results of the old one.

The check sees only what changes between the first import and the publication, in the
process that produces the row. It does not see what happened before the import, or a
file that was replaced and restored between two reads.

## Reuse answers after changing prices

Pass `previous={row: path}` to `run_jobs` to offer a saved run for each named row.
NetLab prepares the model with the current inputs and runs the recipe again.
It can then reuse a complete, checked answer if the originating study, row,
coordinates, question settings and inputs to the answers match. NetLab compares the effective model
with component prices and power omitted only where the model does not read
those fields. Both the build and solve package identities must match. A record
that fails a check is ignored and the row is solved. Custom recipe steps lack
this package evidence, so their runs cannot supply or take earlier answers.

The published row records the new inputs and equipment totals. Its
`provenance.answers_from` identifies the earlier record by `content_sha256`.

## Bytecode

Python usually runs a cached `.pyc` file instead of the source, so NetLab also checks
the cache that the running interpreter would use. It asks the interpreter for the place
of the cache (`importlib.util.cache_from_source`), which depends on the optimization
level, such as `.opt-1` under `-O`, and on `sys.pycache_prefix`. The interpreter runs
the cache if its header passes this test:

- a header with a timestamp must have the modification time and the size of the source;
- a header with a hash must have the hash of the source if the interpreter compares it.
  The mode `--check-hash-based-pycs` decides that. A checked cache is compared unless
  the mode is `never`, and an unchecked one only if the mode is `always`. Without a
  comparison the interpreter runs the cache as it is.

A cache that passes must contain the code that compiling the checked source gives.
Otherwise the reason is `<path>: bytecode does not match its source`. Bytecode that the
interpreter would not run is ignored: a cache with an old timestamp or the checked hash
of an older source, one of another interpreter or optimization level, a file in
`__pycache__` while a prefix is set, and a `.pyc` beside the source of its module.

Before running a model and again before publication, NetLab rechecks `RECORD` and the
installed importable files. It checks which bytecode cache this interpreter would use for
each source. It reuses a saved successful comparison in the same interpreter when the
current source and eligible bytecode have the saved hashes. An audit hook or warnings
filter can affect a fresh compilation. Reusing the comparison skips that compilation.

A `.pyc` whose module has no source is what Python imports, so it needs a hash of its
own in `RECORD`. An ordinary `pip install` keeps the key, although it lists the bytecode
that it compiles without hashes. So does bytecode that Python writes again at import.
