# Installed code and run record reuse

A worker's package identity starts with the installed wheel `RECORD` digests
seen when that process first imports NetLab. NetLab checks importable files
against the hashes in those records. Before publishing, it reads the records
again and checks that the current installation still matches what the build
and solve workers verified.

Sources and extension modules need a matching hash in `RECORD`. Bytecode is
checked by what the running interpreter would do with it. For each verified
source, NetLab asks the interpreter where its cache is
(`importlib.util.cache_from_source`). That place follows the optimization
level, such as `.opt-1` under `-O`, and `sys.pycache_prefix`, which moves
caches out of `__pycache__`. The loader runs that cache instead of the
source when its header passes the loader's check:

- a timestamp header must carry the source's modification time and size;
- a hash-based header must carry the source's hash when the interpreter's
  `--check-hash-based-pycs` mode compares it: for a checked pyc unless the
  mode is `never`, for an unchecked one only under `always`. Otherwise the
  loader runs the cache without comparing.

A cache the loader would run must hold the code that compiling its verified
source gives, or the row records `<path>: bytecode does not match its
source`. Bytecode the loader would not run is ignored: a stale timestamp, a
checked hash of an older source, another interpreter's or optimization
level's cache, or a `__pycache__` file while a prefix is set. A `.pyc` beside
its module's source is ignored too, since the path finder takes the source.
A `.pyc` whose module has no source is what the finder loads, so it needs
its own hash. An ordinary `pip install`, which lists the bytecode it
compiles without hashes, and bytecode Python writes again at import both
keep their reuse keys.

If a wheel is replaced during an already-imported worker's lifetime, its
measurement is still published. The row has no reuse key and records
`installation changed during the run`. A fresh worker can qualify against the
new installation without giving its key to a result from the old worker.

This check covers changes visible between the first import and publication
in the producing process. It is not an installation history. It cannot
determine what happened before the import or detect a replacement restored
between checks.
