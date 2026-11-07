# Rollback boundary

The wiring candidate is isolated in this directory and is not referenced by
the production service. If it is rejected, remove only
`experiments/pair2_half2/wiring/` and `evidence/q4-pair2-wiring-cpu-mock-006.log`.
The pair2 kernel, its four-row parity artifacts, and task 001–005 provenance
are independent and must be retained.

The adapter creates no queue registration. If a future wrapper adds one, it
must use a unique private task ID and remove only that exact registry entry
after a terminal receipt and executor RUNNING unlink.
