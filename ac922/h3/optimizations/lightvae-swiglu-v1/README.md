# LightVAE SwiGLU v1

Versioned worker derived from the actual production `lightvae-gpu-yuv-v1`. The existing FlashAttention and BT.709 YUV paths are unchanged.

The value-first native SwiGLU is enabled only for aligned contiguous CUDA FP16 `[1,1797,16384]` projections. Other shapes keep the original expression. The compatibility scratch retains the original intermediate allocation shape, so peak VRAM does not decrease. Removing it did not preserve full-RGB parity in the earlier experiment.

## Measured acceptance

The production Python environment used the accepted 124-frame Ref768 latent. Cold baseline, warm baseline and fused full RGB hashes are identical. Warm CUDA decode: 15.051846 s to 14.833444 s (1.45%). Peak allocated and reserved memory are unchanged. The actual worker called the fused operator 2,352 times with no fallback and exported exactly the accepted decoded YUV bytes. Both fleet guards passed. This is a VAE decode improvement, not a sampler or end-to-end video timing claim. Other shapes retain the baseline path.

The former D64 no-copy candidate failed its separate parity gate and was never production-enabled. Its source is not included here. Historical attempts remain in the trial evidence.

## Operation

`python deploy.py enable` selects this worker when GPU2 and admission are idle. `python deploy.py rollback` restores the exact prior GPU-YUV pool. Both preserve the versioned sources.

CPU hook regression: `PYTHONPATH=. python3 -B -m unittest discover -s tests -q`. Device receipts and source hashes are under `acceptance/` and `MANIFEST.json`.
