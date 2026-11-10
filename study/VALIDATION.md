# Local validation — November 9, 2026

Validated using Python 3.14.0, the versions in `requirements.lock`, and Node.js
25.1.0 on macOS. No live model calls were made and no remote was configured.

| Check | Result |
|---|---|
| Collected pipeline and release tests | 27 passed |
| Benchmark tests | 251 passed |
| Five archived runner test suites | 33 passed |
| Collector behavior checks | 13 passed |
| Final original campaign integrity | All 4,575 original frozen hashes matched before export |
| Default offline reproduction in a relocated temporary checkout | 915/915 cells, 23 matching CSV tables |
| Full optional reproduction with the existing checksum-matching TouchML database in a separate temporary checkout | 915/915 cells, 24 matching CSV tables; 153,600 taps audited |
| Exploratory phone audit JSON | Scientific values and seeded intervals matched |
| Public-copy credential scan | No credential-pattern matches or nonempty credential fields found |
| File sizes | Largest included file below 3 MB; no Git LFS needed for current files |
| Backup archive | SHA-256 verified against its private checksum file |

The full optional check used the already-acquired local TouchML database in a
throwaway copy; that database is not in this public repository. Both reproduction
runs disabled socket connections in the analysis processes and rebuilt result
tables after removing the disposable copies of the archived outputs.

Tests emit a NumPy compatibility deprecation warning when reading the historical
PDD pickle. This does not affect the numerical checks. New downloads of the
pinned dependencies, the live TouchML URL, a new physical-device calibration,
and a fresh LaTeX compilation were not tested during this packaging task.
