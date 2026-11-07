# Source origins and licenses

This source snapshot contains multiple components. The parent repository's Apache-2.0 license does **not** replace licenses or copyright notices of copied components. Retain each original file header and the license beside its source.

| Component | Origin / preserved notice | Distribution boundary |
|---|---|---|
| Service/queue/lifecycle and integration additions | Original project additions, with AI assistance; parent repository license where no other notice applies | CPU-tested source snapshot; no model assets |
| H3 Comfy runtime/model and compatibility edits | ComfyUI `6b904b5fafd062effc1acbc46b1d3196922f7055`; GPL-3.0 text in `licenses/COMFY-RUNTIME-GPL-3.0.txt` and dependency directory | Selected H3 files and local patches; obtain matching complete upstream checkout separately |
| Attention/CUTLASS derivatives | NVIDIA copyright and BSD-3-Clause headers, plus 1Cat-vLLM contributor notices | Exact prepared Q-resident/PV/P-exp sources; `licenses/CUTLASS-BSD-3-Clause.txt` |
| V100 FlashAttention dependency | D. Skryabin / 1Cat FlashAttention-V100; original BSD-3-Clause notice | `licenses/FLASH-ATTENTION-V100-BSD-3-Clause.txt`; matching runtime dependency is required |
| GGML-derived Q4 pair2 and AudioVAE tap traversal | GGML authors' MIT notice | `licenses/GGML-MIT.txt`, per-file notices and original patches retained |
| Dynamic encoder JSON header | nlohmann/json v3.12.0, Niels Lohmann, MIT | Unmodified single header and `licenses/NLOHMANN-JSON-MIT.txt`; embedded component notices remain in the header |
| Model, LoRA, tokenizer/encoder and VAE checkpoints | Each publisher's own model terms | Not redistributed in this Git snapshot; hashes/asset bindings are not a model license grant |

The baseline external `libh3_q4k_direct_f16_sm70.so` has no confirmed source-to-binary binding in this snapshot. It is **not redistributed** and is not attributed the nearby pair2 source's license by inference. This gap is an external deployment dependency, not a claim that the binary was rebuilt from the published pair2 source.

No unrelated full ComfyUI, Torchvision, model vocabulary or weights tree is vendored here. The pinned upstream checkout and exact compatibility patches are recorded in `dependencies/h3-fleet-20261102/larry-runtime/`.
