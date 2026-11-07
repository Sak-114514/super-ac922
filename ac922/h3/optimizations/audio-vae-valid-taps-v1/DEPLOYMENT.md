# Deployment and rollback protocol

This folder contains review material only. Production files and the live
`commands.json` have not been changed.

## Current wiring

The authoritative snapshot supplied by the main agent is
`evidence/commands.before.json` (SHA-256 recorded in `MANIFEST.json`). Its
`gpu2_services` entry named `audio` launches the legacy canonical runner.
The proposed change is only `/gpu2_services/1/command/0`, which points to the
versioned runner under
`/home/debian/research/h3-service/optimizations/audio-vae-valid-taps-v1/bin/`.
`deploy/commands.after.example.json` is a review example. It is not a live
registry and must not replace the whole live file.

## Startup persistence findings

- `service/operations.py` calls `install_gpu2_registry` during startup. That
  function reads the existing legacy `commands.json` and updates only
  `h3-prepare-v2` and `h3-post-v2` when needed; it preserves existing keys,
  including `gpu2_services` and the audio command.
- `service/operations.py` reuses a ready GPU2 guardian. It does not regenerate
  the audio command.
- The fleet operations entrypoint at
  `research/h3-fleet-20261102/operations/fleetctl.py` delegates a missing GPU2
  start to `control/start_gpu2.sh`; the supervisor then reads the existing
  `commands.json` and starts every entry in `gpu2_services`.
- A running supervisor keeps its already launched processes. Changing the
  file persists across future starts, but it does not switch the current audio
  process. The main agent must schedule a guarded GPU2 supervisor restart to
  activate the new command. That shared restart also restarts the LightVAE
  service; leave its command and all other registry entries unchanged.

No additional service startup hook or command regeneration change is needed.

## Enable gate

Before editing the live registry, the main agent must:

1. Copy the versioned candidate binary to the path above and check its SHA-256
   against `MANIFEST.json` and `evidence/build-receipt.json`.
2. Run `python3 manifest_gate.py --enable-check --binary <versioned-runner>
   --acceptance-receipt evidence/full-pair-v3/receipt.json`. The gate requires
   the pinned `evidence/full-pair-v3-guard/guard-result.json` to report
   `PASS`, `returncode=0`, and `guard_fault=null`, plus matching
   source/build/binary hashes and bit-identical
   baseline, candidate, and archived full waveforms for both T=207 and T=405.
3. Under the existing GPU2 fleet guard, edit only the `command[0]` value on
   the unique `name == "audio"` entry in the current live
   `/home/debian/research/h3-fleet-20261102/commands.json`. Preserve the live
   file's current contents and verify a recursive JSON diff reports exactly
   `/gpu2_services/1/command/0` (or the discovered audio-entry index if the
   live file changed structurally).
4. Restart the shared GPU2 supervisor under the main agent's guarded
   maintenance procedure so it loads the new command. Confirm both LightVAE
   and audio sockets report ready and the audio process identity points to the
   versioned runner.

The prepared JSON patch records the current audio command, intended versioned
command, and baseline snapshot hash. Abort if the current audio `command[0]`
does not equal the recorded old value; do not overwrite a newer registry.

## Rollback

Under the same GPU2 guard, first verify that the current audio `command[0]`
still equals the versioned candidate path. Replace only that one value with
the old value from `deploy/commands-field-patch.json`, write the current JSON
atomically, and verify the recursive diff contains only that path. Restart
the shared GPU2 supervisor so the old runner is loaded again, then confirm
both services and the audio binary identity. Leave the versioned runner,
private candidate archive, old runner, and old archive in place for evidence.

This package does not perform any of these operations.
