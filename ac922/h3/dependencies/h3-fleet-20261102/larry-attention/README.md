# Larry route: V100 D128 attention

This private, optional Comfy node applies only to the cloned H3 model. It wraps
Comfy's per-model optimized attention override and delegates all non-H3
attention calls to the existing override or upstream function.

## Verified dispatch contract

The pinned ComfyUI H3 Attention.forward makes Q/K/V tensors with shape
[1,56,S,128] (BHSD), then calls optimized_attention with skip_reshape=True,
mask=None, and the model's transformer_options. The pinned D128 extension
forward(q,k,v,scale,key_tile,query_tile) accepts FP16 [B,S,H,128] (BSND),
unmasked MHA, and inference-only inputs. The adapter permutes BHSD to BSND,
passes key_tile=0 (the extension's length-based 64/128 decision) and
query_tile=64, then reshapes its [B,S,H,128] result to Comfy's [B,S,H*128]
output contract.

The adapter fails explicitly for an H3-shaped call with a mask, GQA or unequal
Q/K/V shapes, wrong head count, non-FP16, gradients, or non-SM70 device. Other
shapes delegate to the previous Comfy backend. Thus no H3 D128 call silently
falls through to the quadratic score implementation. The separate LightVAE
D64 extension is not used.

## Install into the private Comfy tree

Copy this directory to ComfyUI/custom_nodes/ComfyUI-H3V100Attention/. The
adapter expects the pinned library at
lib/_h3_flashattn_fa1_prefetch.cpython-311-powerpc64le-linux-gnu.so, or an
explicit H3_LARRY_FA1_SO path. It checks the deployed library SHA-256 before
importing it:

9d4263f5496fb2f7ab1f84a19709ba2d9039456b5035f812231046e32cf830bd

In the author workflow, wire the H3 model through MiniMaxH3V100FlashAttention
after the Larry LoRA patch and before the scheduler/guider. The original V100
sampler remains independent.

This source-level adapter has not itself been GPU-run or video-validated. The
existing extension has prior SM70 bitwise regression evidence for its supported
MHA shapes; verify live node import, selected extension path, all expected H3
calls, and output correctness under the existing V100 guard before adopting it.

## Optional LightVAE decoder route

The same custom-node package also exposes MiniMaxH3V100LightVAED64(vae: VAE) ->
VAE. Place it after LightVAELoader and connect its output to the reference node
and video VAEDecode. It accepts an H3 LightVAE whose decoder is selected. It
patches only this cached LightVAE instance's decoder attention methods. The
original/base video encoder and audio VAE stay on their existing routes.

The node patches methods only on the selected decoder-only LightVAE loader
instance's decoder Attention modules. It stores each original bound method for
rollback and diagnosis. It does not change the attention class or any tensor,
weight, dtype, normalization, encoder, or reference path. Reapplying the node
to that same LightVAE instance is idempotent; independently loaded LightVAE
instances are untouched. The selected cached loader output uses FA1 for the
rest of that instance's lifetime.

The D64 call keeps incoming FP16 BHSD tensors and calls the existing
flash_attn_v100.flash_attn_bhmd_func(q, k, v, causal=False) with no additional
normalization, casting, or scale override. It verifies 32 heads, D=64, equal
self-attention shapes, FP16, inference mode, and SM70; unsupported inputs raise.
The FA result is converted from BHSD to Comfy's B,S,H*D output layout before
the native nan_to_num step.
The package checks SHA-256 pins for its initializer, Python interface, legacy
policy, and POWER9 CUDA extension before loading it. Library root defaults to
/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100 and can be overridden
with H3_V100_FA_ROOT.

The Comfy node wiring and D64 dispatch policy are CPU-tested, but this new
LightVAE node has not been GPU-tested or quality-validated in the Larry graph.
