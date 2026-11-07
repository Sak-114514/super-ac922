# AudioVAE valid-tap runner release

This package prepares a versioned AudioVAE-only runner built by replacing the
frozen `conv-transpose-1d.cu.o` member in a private copy of the actual linked
`libggml-cuda.a`. The old runner and archive remain intact. The candidate
changes only the ConvTranspose1D inner tap enumeration for the verified
`dilation=1`, `stride>1` route.

The local release is intentionally **prepared, not enabled**. Its source patch,
private CPU build receipt, live-baseline command snapshot, one-field command
example, and actual full-pair/guard receipts are present. The versioned binary
is the remaining server-copy artifact.

Run `python3 manifest_gate.py` to verify local source/build/command artifacts.
It reports the package as not enableable until the candidate binary is copied
to the versioned path. The full-pair receipt and separate GPU2 guard-result
receipt are both copied and pinned. Passing the gate only
proves the release evidence is complete; it does not edit `commands.json`.

See [DEPLOYMENT.md](DEPLOYMENT.md) for the single-field change and rollback
protocol. Do not copy the example JSON over the live registry: apply the
one-field patch to the current live file and preserve its other entries.
