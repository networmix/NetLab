# Installed code and run record reuse

A run record has a reuse key only if NetLab can tell which code produced it. The key covers
the row, its inputs, its settings and the installed packages. It leaves out the number of
solver threads (`settings.workers`), because NetLab can take it from the free processors
and memory of the moment, and it never changes an answer. If NetLab cannot tell which code
ran, the row is still published with its results, but without a key, and the record gives
the reason. This page is for readers who find such a reason or build tools on the key.

## What identifies a package

The solve package list always includes NetLab-Sim. It answers time questions, and
NetGraph also uses its BGP implementation for static questions.
If the recorded package identities omit NetLab-Sim, NetLab can still read an earlier
static record but cannot reuse its answers for a new run.

A package is identified by its version and the SHA-256 of the `RECORD` manifest installed
by its wheel. When a process imports NetLab, NetLab saves the manifest digests that it
sees. It checks them as the row starts and rechecks the producer's identities before
publication. A producer that sees a changed manifest reports `installation changed
during the run`. NetLab blocks publication when the installed package identities no
longer agree with the producer's.

`RECORD` must also describe the code that runs. An editable install and one from a local
directory have no fixed contents, so they never give a key. Neither does a package that
Python loads from another place than the installed one, such as a source tree on
`PYTHONPATH`. The reason then is `<path>: missing from RECORD`.

The identity check reads the manifest and checks the location of the imported module.
It does not hash the installed source files. Reinstall a changed package so that the
manifest describes the code again.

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
