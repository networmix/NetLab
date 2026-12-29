# Installed code and run record reuse

A run record has a reuse key only if NetLab can tell which code produced it. The key covers
the row, its inputs, its settings and the installed packages. It leaves out the number of
solver threads (`settings.workers`), because NetLab can take it from the free processors
and memory of the moment, and it never changes an answer. If NetLab cannot tell which code
ran, the row is still published with its results, but without a key, and the record gives
the reason. This page is for readers who find such a reason or build tools on the key.

## What identifies a package

A package is identified by its version and the digest of the text of the `RECORD` file that its wheel
installs. NetLab reads both when a process first imports it, and compares them again when
a row starts and just before its record is published. If a package is updated in between, a
row that has not been solved yet gives the reason `installation changed during the run`,
and one that has is not published, because the new version did not produce its results.

`RECORD` must also describe the code that runs. An editable install and one from a local
directory have no fixed contents, so they never give a key. Neither does a package that
Python loads from another place than the installed one, such as a source tree on
`PYTHONPATH`. The reason then is `<path>: missing from RECORD`.

NetLab does not read the installed files themselves. If you edit one in place, the key
stays the same, so install the package again instead.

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
