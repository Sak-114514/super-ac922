# Production VAE batch integration smoke

The CPU preflight checked the active AC922 service helper and runtime receipt before the GPU task. `service/batch_integration.py` had SHA-256 `09cdd2d4e3c3540f293ae431c2034f476be8596edb08397dedb0da03d0bb2291`. The helper's batch probe path was hash pinned to `4e0dd6c38c3c579a2520bc0ed7a72d5f96591d205b6d68b0d3c55208c091095e`, and its digest matched the runtime asset. The input manifest used the same four preprocessed images, brand/stage/cat/dog order, 768×1344 size, and seed 482 as pair002.

The smoke called the active `batch_integration.encode_prepared_references` under the GPU2 executor and its original lock. Its `_run` stage started the registered batch binary and returned code 0. It loaded the VAE once for 2.724 seconds and wrote all four latent files. Every latent SHA-256 matched the corresponding pair002 single-image baseline. Metadata for role and order, seed and noise formula, input path, shape, finite count, and byte size matched too.

The enclosing helper returned a failure after encoding because the active `batch_contract.validate_outputs` checks for a four-axis shape at line 135. H3's actual reference latent metadata uses five axes, `[W,H,T,C,B]`, such as `[38,38,1,24,1]`. The failure was after the child command had completed, during CPU output validation. The exact four output hashes and validator evidence are in `cpu-audit-result.json`, and the batch command result is in `request-state.json`.

No DiT or complete video ran. The output files, expected CPU manifest, helper log, failure receipt, and queue monitor receipt are retained in this directory. GPU2 and API status were ready with no active or queued requests after the smoke.
