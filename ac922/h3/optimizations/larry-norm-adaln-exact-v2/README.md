# Exact SM70 norm2 + segmented AdaLN candidate, v2 loader staging

This staged copy changes only the Python-side native-module cache identity check. The CUDA source, extension bytes, arithmetic, profile range, and precision are copied from v1 unchanged.

`load_candidate()` now records `_h3_loaded_sha256` on the successfully loaded native module. A same-path cache hit is accepted only when that marker matches the SHA-256 of the current binary. Missing or mismatched markers fail closed and require a worker restart because Python cannot replace an already mapped extension safely.

This package is **CPU-source-only and not production-qualified**. It has not run on a GPU, its manifest status is not accepted by the production hook, and it is not referenced by the active service policy. The current v1 policy remains the production default. Do not enable this release until its intended GPU acceptance is complete.

CPU regression tests can be run with:

```sh
PYTHONPATH=.:service python3 -B -m unittest discover -s trials/production-tightening-20261107/fusion -v
```

These tests use fake native modules and do not load or overwrite a real shared object.
