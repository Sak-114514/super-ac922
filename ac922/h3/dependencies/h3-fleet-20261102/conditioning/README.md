# Dynamic Ref2V conditioning

This private tool prepares a request-specific Ref2V bundle. Sampling values
come from the single fleet catalog at `research/h3-fleet-20261102/recipes.json`;
`runtime_assets.json` contains only local encoder, VAE, loader, and build paths.

## Request files

`--prompt-file` is the complete prompt. `--refs-json` is either an array or an
object containing `references`. Entries are ordered and may be strings or
objects with `path`, optional `role`, and optional `sha256`. This local path
currently accepts 1–4 images; requests above four fail before GPU admission.

Canvas width and height may vary within the selected recipe's pixel budget.
Both values must be multiples of 32. A non-default canvas is marked as needing
visual qualification in the bundle; it is not silently treated as a validated
orientation.

Each recipe supplies its own default step count and LoRA. An explicit
`--steps` value overrides only the step count and is marked experimental when
it differs from the LoRA's trained step count. It does not switch or rescale
the LoRA.

## Preview and guarded execution

```sh
python3 prepare_condition.py \
  --profile ref768 \
  --prompt-file /path/to/prompt.txt \
  --refs-json /path/to/refs.json \
  --width 1344 --height 768 --seed 42 --steps 8 \
  --out /path/to/unique-request-id --plan-only
```

The parent controller may run the same request with `--execute` only as a
child of its GPU2 guard. Execution also obtains the shared
`/dev/shm/h3-fleet-gpu2.lock` itself, checks the DDR and disk floors, and keeps
the GPU2 lock across the text/vision encoder, MLP, per-image VAE encodes, and
profile-matched TokenRefiner. It does not start the sampler or claim quality
verification. The parent controller remains responsible for launching the
matching sampler and output service.

If all GPU conditioning stages passed but the original CPU sampler capture
failed only because an empty `bundle/` directory was pre-created, validate and
recover that existing request with:

```sh
python3 resume_finalize.py --out /path/to/existing/request --validate-only
python3 resume_finalize.py --out /path/to/existing/request --execute
```

Recovery checks the saved prompt, ordered refs, identity, GPU outputs, VAE
latents, Refiner output hash, original failure log, and empty bundle directory.
It removes only that empty directory, appends a new CPU capture stage/log, and
preserves the original failure log. It never starts CUDA or reruns an encoder,
VAE, or Refiner stage.

`result.json` contains the bundle, refined context, refiner manifest, actual
base/LoRA identities, input hashes, and one shared condition fingerprint. The
fingerprint covers profile, base and LoRA SHA-256, prompt SHA-256, ordered
original-image SHA-256 values, width, height, and seed; it deliberately omits
NFE so step-count experiments can reuse the same conditioning identity.

## Verification boundary

The local tests check recipe lookup, budget validation, reference ordering,
step overrides, and fingerprint semantics. The server CPU capture build and
4-step/8-step capture smoke verify request-specific input/noise packaging.
Neither constitutes GPU conditioning, sampler execution, or visual-quality
verification.
