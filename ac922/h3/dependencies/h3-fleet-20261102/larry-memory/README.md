# H3 reference encoder only

ComfyUI's reference-image path only needs the original MiniMax-H3 video VAE
encoder, quantizer, and latent mean/standard-deviation values. Larry's decoder
path supplies the LightVAE decoder independently. This private node reads those
original tensors directly from the source Safetensors file and passes the
selected state to ComfyUI's native H3 VAE loader. It creates no rewritten
weight file and leaves every selected tensor value and dtype unchanged.

On the present server's original `minimax_h3_video_vae_fp16.safetensors`
header, the full payload is 5,207,742,160 bytes. The exact encoder-only payload
(116 `encoder.*` tensors, two `quant_conv.*` tensors, and the two original
24-element F16 latent-statistic tensors) is 360,675,872 bytes. This removes
4,847,066,288 payload bytes per Comfy process, about 4.51 GiB. That figure is
the selected tensor payload from the file header. It is not a GPU measurement,
resident-memory measurement, or full-request saving; Comfy's model objects and
runtime also use memory.

Connect `H3OriginalEncoderVAELoader` to `LightVAELoader.base_vae`, select the
original encoder-only alias, keep `encoder=none`, and select the H3 LightVAE
decoder. The normal Ref2VA node receives that LightVAE output. The audio VAE
uses its existing separate loader.

The implementation checks the original H3 tensor markers and required encoder,
quantizer, and latent-statistics keys before loading. Its offline tests validate
the header filter and exact byte accounting without Torch or image/video
dependencies. A real Comfy encode equivalence run is still needed before using
this node in production.
