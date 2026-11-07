# Python conditioning worker source comparison

## Reused contracts

- The Unix socket loop follows `resident_enc_chain_service.py`: one JSON line per connection, serialized `ping`, `stats`, `mlp`, `refiner`, and `shutdown` operations.
- MLP initialization calls the existing module's `load_head()` and `prepare_torch_head()` once at worker boot. The MLP job preserves the established tap checks, sidecar copying, manifest fields, chunked head call, and first-token `sink_out` overwrite.
- The refiner loader follows `larry-native/run_larry_refiner.py`: Larry v4-600 EMA adapter SHA `5f3a626c…`, rank 64, strength 1.0, two adapter blocks, 12 static fold calls across the eight matrices, raw F32 condition projection, Q4 dequantize then FP16 folded matrices, and F32 GEMM outputs.
- Each base family owns a distinct Q4 binding, Larry adapter blocks, legacy refiner module, GGUF map, and imported `prepare_inputs` finalizer. Ref2VA profiles bind SHA `9ca1aef9…`; FL2VA profiles bind SHA `dd948e08…`. The family-specific finalizer module receives only its own `BASE_SHA256` override.
- Every refiner job builds its own folded projection cache and releases it afterward. The worker retains the MLP head and successfully loaded family base/adapter state.
- The compiled FA module is hash-checked from the server config, loaded lazily once as `_h3_flashattn_C`, and shared by the two Python family states. Refiner Python modules and finalizers remain family-isolated.
- The manifest preserves the CLI schema and field names. It retains the canonical `condition_identity`, `condition_fingerprint`, identity-file path, input/output paths, hashes, shape, precision, adapter receipt, and timing/memory fields. The native validator's historical `weights.family: Ref2V` label remains, with explicit `base_family` added to distinguish FL2VA.

## Deliberate differences from the one-shot CLI

- CLI initialization is split into boot-time MLP state, lazy per-family refiner loading, and `run_job(bundle, out_dir, profile_id)`.
- Profile bindings are server-side config only; RPC callers choose one fixed profile ID and cannot send a GGUF path.
- `ping`/`stats` report service availability separately from loaded-family flags. A cold family is not marked ready, and CPU mock outputs are marked `CPU_MOCK` with CPU device metadata.
- Optional server-side `warm_profiles` are validated against the fixed profile table and loaded serially before the socket opens; profiles in the same base family share one state.
- The previous CLI validates a single Ref2VA bundle. This worker selects Ref2VA/FL2VA by fixed profile and gives each family an isolated `prepare_inputs` module so its canonical finalizer checks the selected base SHA without mutating shared globals.

## Server config and RPC

Start with `conditioning_resident.py --config <json> --sock <path>`. The server config may use absolute paths or paths relative to `service_root` / `legacy_root`:

```json
{
  "service_root": "/home/debian/research/h3-service",
  "legacy_root": "/home/debian/research/h3-fleet-20261102",
  "runtime_root": "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime",
  "warm_profiles": ["larry-ref768", "larry-t2v544"],
  "profiles": {
    "larry-ref544": {"base_family": "Ref2VA", "base_sha256": "9ca1...", "gguf": "...", "q4_map": "..."},
    "larry-ref768": {"base_family": "Ref2VA", "base_sha256": "9ca1...", "gguf": "...", "q4_map": "..."},
    "larry-t2v544": {"base_family": "FL2VA", "base_sha256": "dd948...", "gguf": "...", "q4_map": "..."},
    "larry-t2v768": {"base_family": "FL2VA", "base_sha256": "dd948...", "gguf": "...", "q4_map": "..."}
  }
}
```

Profile IDs and family/SHA pairs are checked against fixed constants. Refiner RPC payloads contain only `profile_id`, absolute `bundle`, and absolute `output_dir`; clients cannot override model paths. `stage: ready` means the socket service is accepting requests. The response also carries `ready`, per-profile flags, and loaded family names so a cold family is never reported as warm.

## Verification boundary

The included tests use CPU fakes for profile isolation, canonical input rejection, manifest metadata, MLP sink/sidecar behavior, and socket RPC. They do not load model assets or run CUDA. The measured GPU timing retained from the existing resident ClipProj validation is prior evidence, not a result from this worker.
