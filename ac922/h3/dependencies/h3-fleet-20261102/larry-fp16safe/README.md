# Private Larry FP16-safe Comfy node

This lane retains the upstream MIT FP16-safe H3 node source byte-for-byte at
`vendor/original_nodes.py`. `fp16safe_native.py` is a private copy with one
execution change: its scaled D128 attention calls Comfy's **model-specific**
`MiniMaxH3V100FlashAttention` override, so V100 never builds dense 45k² scores.
It keeps the upstream 16x gate scale, 8x FC2 operand scale and 128x FP32
restore, 16,384-row SwiGLU chunks, FP32 residual stream, RMSNorm and text
condition islands. The author Larry v4-600 EMA LoRA stays upstream's 1.0
bypass path, so its updates enter each projection before the corresponding
safe rescale and are restored with that projection.

`MiniMaxH3LarryFP16Safe` is optional and belongs after the author LoRA and
before the V100 FA1 node. `probe_forward_only=True` runs one complete model
forward, reports finite input/reference conditions and outputs, and ends before
the next sampler step. A non-finite fast-path fuse ends the probe without
trying a V100-incompatible FP32 attention fallback. This probe is a numerical
diagnostic, never a rendered-video or quality pass.

No inference code clamps or replaces NaN/Inf values. The exact upper-stage
overflow headroom for the Larry rank-64, strength-1.0 checkpoint on this
Q4 base remains unmeasured until the parent's guarded probe runs.
