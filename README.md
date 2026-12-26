# Omega-Continuity: Consumer SSD-Backed 35B MoE + 128K Neural KV Continuity on 4 GB VRAM

> **Work in progress — ongoing.** This code is actively being built and tested on live hardware; some bugs may exist. Do not treat older settings as final.


**Running a 35B-A3B hybrid sparse-attention MoE model (`128K` context), persistent working KV memory, offline CPU vision/speech, and zero-crash multi-model switching on a 4 GB RTX 3050 Ti laptop (`16 GB` system RAM).**

> **Hardware Reality Check:** Everything reported here was measured directly on an everyday consumer laptop (**Intel i5-11400H, 16 GB DDR4 RAM, NVIDIA RTX 3050 Ti 4 GB VRAM, Intel 670p QLC NVMe SSD ~630 MiB/s sequential read ceiling**) and an **Apple M4 MacBook Air (16 GB unified memory)**. Zero data-center hardware, zero H100/DOCA GPUDirect RDMA, zero cloud APIs.

### Related Repositories in This Program
- **Standalone Cross-Family KV Transfer Whitepaper & Benchmarks (Experiments 1–8):** [DrackonKnight/zero-backprop-cross-family-kv](https://github.com/DrackonKnight/zero-backprop-cross-family-kv)
- **LLM ECU & Dyno Showcase (Telemetry, OBD-II Diagnostics, Surgical Hybrid Quantization):** [DrackonKnight/llm-ecu-dyno](https://github.com/DrackonKnight/llm-ecu-dyno)
- **4 GB VRAM Edge MoE Speed Builds & Launchers:** [DrackonKnight/edge-moe-speed-builds](https://github.com/DrackonKnight/edge-moe-speed-builds)
- **Hybrid 2-bit/3-bit GGUF Release (Hugging Face):** [DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF](https://huggingface.co/DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF)

---

## New — 8K KV Cache Compression Pareto Frontier (Experiments 17–23 · Dec 26, 2026)

**`21/24` (`87.5%`, beating live uncompressed `FP16` `19/24` and live `q8_0` `19/24`) at `5.88×` compression, and `18/24` (`75.0%`, beating live `q4_0` `13/24` by `+5` facts at `1.89×` smaller size) at `7.10×` compression** on an exact `8,184`-token / `24`-fact needle-in-a-haystack benchmark (`mlx-community/Qwen2.5-3B-Instruct-4bit`, Apple M4 16 GB, zero backprop, blind 3-second disjoint prose calibration, `NORM == STRICT`, bit-exact 32-bit `rANS`, one-time static `U_brain` asset = `4.47 MB` FP16).

| Arm (`T = 8,184`, ALL 24 facts in-window, all run live) | **Total Ratio** | **24-Fact Score** | **vs `FP16` (`19/24`)** | `rANS` `K / V` bps | Mean `H` (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FP16_Baseline` (uncompressed) | `1.00×` | `19/24` (`79.2%`) | `baseline` | — | `0.0619` |
| `Standard_q8_0_KV` (live Group-64 8-bit) | `1.94×` | `19/24` (`79.2%`) | `0` | — | `0.0613` |
| `Standard_q4_0_KV` (live Group-64 4-bit) | `3.76×` | `13/24` (`54.2%`) | `-6` | — | `0.1587` |
| **`All36L_G64_int5_Fold81_HH10 + rANS`** | **`5.38×`** | **`21/24` (`87.5%`)** | **`+2 OVER FP16`** | `4.592 / 4.537` | **`0.0708`** |
| **`All36L_G64_int5_Fold81_HH5 + rANS`** | **`5.88×`** | **`21/24` (`87.5%`)** | **`+2 OVER FP16`** | `4.592 / 4.537` | `0.1161` |
| **`All36L_G64_int4_Fold81_HH5 + rANS`** | **`7.10×`** | **`18/24` (`75.0%`)** | **`+5 OVER q4_0` @ `1.89×` smaller** | `3.510 / 3.457` | `0.1388` |

```bash
pip install -r benchmarks/requirements_kv_exp23.txt
python benchmarks/exp23_kv_compression_repro.py --quick   # ~2 min on Apple Silicon
```

Full methodology, accounting disclosures (static `4.47 MB` $U_{\text{brain}}$, 4-table `rANS` headers, query-agnostic residual-error `HH5`/`HH10`), and honest negative results: [KV_COMPRESSION_EXP17_TO_23_REPORT.md](KV_COMPRESSION_EXP17_TO_23_REPORT.md).

---

## What Actually Broke (And Why Standard Inference Fails at 4 GB)

If you try to run a 35B-class sparse MoE model with long context (`64K–128K`) and local multimodal companions on a `4 GB VRAM / 16 GB RAM` machine using off-the-shelf defaults, four physical bottlenecks hit in order:

1. **VRAM Allocation Spills (`-c 65536` / `128K`):** Even when 3 out of 4 layers are fixed-state recurrent layers (e.g., Gated DeltaNet 3:1 hybrid attention), full-precision or dense KV + staging buffers overflow a 4 GB card and spill into host RAM over PCIe, collapsing decode speeds.
2. **SSD Bandwidth Walls & OS Paging Collapse:** Streaming `13.6 GiB` of 3-bit experts off a ~630 MiB/s QLC SSD hits a hard physical wall (~11–14 tok/s). Meanwhile, over-sizing a host L2 RAM expert cache (`4–6 GiB`) alongside a `128K` cold KV buffer (`~2 GiB`) pushes free Windows physical RAM below `350 MB` and triggers Windows memory compression stalls (`18.7 -> 4.2 tok/s` decay).
3. **Neural Amnesia Across Evictions & Restarts:**
   - Standard `seq_rm(0, p)` window shifting discards contextualized Keys/Values forever and breaks hybrid recurrent state continuity.
   - Standard prefix-trimming wrappers invalidate the server Longest Common Prefix (`LCP`), triggering full cache resets.
   - Restoring a serialized slot without invalidating a staged GPU Hot-KV Bank serves stale GPU rows.
4. **Companion Multimodal OOMs Under Standby Cache:** Launching a 2B vision/audio model on CPU (`llama-mtmd-cli` / `llama-tts`) with default weight repacking allocates **`2.13–3.68 GB` of private heap RAM**, tripping low-RAM guards when the primary brain holds 10 GB RSS—even when `11.8 GB` of virtual commit headroom is open.

---

## Core Engineering Components in This Release

### 1. Consumer MFlashKV (Fixed GPU Hot-KV Bank + Host Cold KV + Direct-I/O Experts)
- **Fixed `65 MiB` GPU Hot-KV Bank** (`8,192` active slots across the sparse-attention layers) backed by a paged Host Cold KV pool and quantized indexer (`Q8_0` / pre-norm `k_raw`).
- **Measured on `4 GB` RTX 3050 Ti (`UD-IQ2_XXS`):**
  - `128K` context (`21K` filled, `MTP-3`): **`33.57 tok/s`** warm decode (`88.65 tok/s` prefill), **`3,904.0 MiB`** peak VRAM, needle + math PASS.
  - `128K` deep stress (`93,061` active tokens — **`11.3×` larger than the GPU bank**, needle at Section `300/1800`, `L2=3072 MiB`, no MTP): **`21.12–21.38 tok/s`** sustained across multi-turn pressure, **`3,320.0 MiB`** peak VRAM (`needle_ok`, `code_ok`, `json_ok`, `no_loop` PASS).
  - `Q4_0` `128K` (`-ctk q4_0 -ctv q4_0`) with Temporal Void Box compensation: **`2,950–2,971 MiB` peak VRAM (`< 3.0 GB`)**, passing needle recall in both `voidbox=0` and `voidbox=1` modes.

### 2. Two-Layer Neural KV Continuity (`src/01_portable_kv_continuity.hpp`, `02_portable_kv_continuity_ops.cpp`, `03_portable_slot_persistence.py`)
- **Layer A — Atomic Slot Persistence + Append-Only LCP Budget:**
  - Pre-stop atomic save (`*.slot.tmp` -> `*.slot` with disk budget eviction), boot-time restore (`127.2 ms` for `52` tokens; `215 MB` live switch survival), dynamic context-scaled history budget (`70–75%` of `n_ctx`), and **`mflash_invalidate_all()`** on restore.
  - Verified live `Agent A -> Agent B -> Agent A` single-GPU handoff retaining `cache_n=60` warm tokens at `24.88 tok/s`.
- **Layer B — Intra-Engine Eviction Capture & Delta-RoPE + Hadamard Reload:**
  - **Speculative Rollback Filter:** Ignores draft-decoding rejections below `min_evict_cells` (`32`).
  - **Surprise + Hit-Count Compaction (`kpool`-aligned):** Ranks evicted cells using GPU Hot-KV selection counters (`hit_cnt`), Layer-0 K energy, edge boundary anchors, and **Shannon/Vopson surprise weighting ($1/\sqrt{\text{freq}}$)**.
  - **Exact Reload Mathematics:**
    1. Safely copies host or device KV tensors (`backend_tensor_get` for VRAM buffers).
    2. Applies orthogonal inverse Hadamard ($H^T = H$) via an in-place $O(d \log d)$ Fast Walsh-Hadamard Transform (`fwht_inplace`, zero heap allocations; benchmarked `16.6×` faster at `2.12 µs/call` vs `35.27 µs/call`, max error `4.77e-7`) when channel rotation is enabled.
    3. Re-rotates Keys by exact `delta_pos = target_pos - orig_pos` under NEOX/IMRoPE geometry using a cached `inv_freq` table and reused `thread_local` scratch buffers.
    4. Re-applies Hadamard and optionally runs **Causal Temporal Void Box Error Feedback** ($r_t = x_t - \operatorname{dequant}(\operatorname{quant}(x_t))$ with bounded feedback gain $\Omega = 0.0341$; **default `enable_voidbox = false`** after KL divergence ablation showed error-feedback degrades Keys: `0.0104` vs `0.0014` clean `Q8_0`) + **Boundary Phase Wedge** ($K = 81/80 = 1.0125$).
    5. Restores invariant pre-norm/pre-RoPE indexer keys (`k_raw`) and marks indexer layout stale cleanly.
  - **Verified `759 -> 256` token compaction & zero-text-reinjection recall (`COBALT-FENRIR-4192`) at `28.57 tok/s` (`3,134 MiB` VRAM, `928.5 MB` free RAM).**
- **Layer C — Closed-Form Cross-Model Orthogonal Procrustes KV Alignment (`apply_procrustes_affine_f32`):**
  - Aligns cached Keys and Values between models **without a trained neural adapter/translation layer**, using a closed-form centered, Frobenius-scale-matched $SO(D)$ rotation fitted on shared anchor representations:
    $$\hat{z}_B = \mu_B + s (z_A - \mu_A) R^T, \quad s = \frac{\|\tilde{Z}_B\|_F}{\max(\|\tilde{Z}_A\|_F, \Omega)}$$
  - Uses separate K and V transforms, zero per-call heap allocations (`thread_local` scratch reuse), and pairs with blind functional-accuracy layer-pair selection (avoiding geometric-similarity collapse and prompt-priming contamination).
  - **Verified Strictly Blind Cross-Family Receipt (`benchmarks/blind_cross_family_procrustes.py`, `2026-12-20`):** `Qwen2.5-3B-Instruct-4bit` (`2048-D`, L31) → `Gemma-4-E4B-it-4bit` (`2560-D`, L33, `enable_thinking=False`), `843` disjoint training anchors, `35` held-out blind test facts (zero subject tokens in recipient prompt, donor unloaded before recipient load):
    - Blind baseline (no injection): **`0.0%` Top-1** / `5.7%` Top-5
    - Shuffled-donor control (wrong rotated donor vector): **`0.0%` Top-1** / **`0.0%` Top-5**
    - Full-rank centered, unscaled Procrustes: **`65.7%` Top-1** / `91.4%` Top-5 (`23/35` exact)
    - Full-rank centered, Frobenius-scaled Procrustes (`s = 0.4233`): `54.3%` Top-1 / **`97.1%` Top-5** (`34/35`)
    - PCA-256 centered, Frobenius-scaled Procrustes: `45.7%` Top-1 / `82.9%` Top-5
    - Recipient self-swap ceiling (L33): `97.1%` Top-1 / `100.0%` Top-5

### 3. Lean Multimodal CPU Companion (`--no-repack -ctk q8_0 -ctv q4_0 -fa on` + Commit Guard)
- Keeps the multimodal companion at `0 MB` host footprint while idle and cuts transient private heap spikes so it executes smoothly alongside a 10 GB primary brain:
  - **Vision (`2B` VLM on CPU):** `2,129.4 MB` -> **`1,305.8 MB`** private RAM (**`-823.6 MB`**, **`13.5 s`** live turn).
  - **Native 24 kHz TTS (`2B` Audio/TTS on CPU):** `3,681.3 MB` (`4.99 s`) -> **`1,275.9 MB`** private RAM (**`-2,405.4 MB`**, **`2.51 s`**, **`2×` faster**).

---

## Repository Structure

```text
.
├── README.md                              # Architecture overview & verified benchmarks
├── WHITEPAPER_v2.md                       # Formal v2 whitepaper (strictly blind Procrustes + 4 GB KV continuity)
├── RELEASE_NOTES_v1.0.md                  # Honest v1.0 changelog, gates, and rejected paths
├── BENCHMARKS_AND_METHODOLOGY.md          # Reproducible numbers & falsification checks
├── CMakeLists.txt                         # Warning-clean C++17 portable library build
├── LICENSE                                # MIT License
├── benchmarks/                            # Reproducible strictly blind MLX scripts & JSON receipts
│   ├── blind_cross_family_procrustes.py
│   ├── blind_qwen25_to_gemma4_receipt_2026-12-20.json
│   ├── blind_multitoken_late_layer_gen.py
│   ├── blind_multitoken_late_layer_gen_results.json
│   ├── blind_incontext_2000_boost.py
│   ├── blind_incontext_2000_boost_results.json
│   ├── blind_multitoken_kv_fullvocab.py
│   ├── blind_multitoken_kv_fullvocab_results.json
│   ├── blind_prerope_kv_lambda_sweep.py
│   ├── blind_prerope_kv_lambda_sweep_results.json
│   ├── blind_whole_idea_prerope_kv.py
│   ├── blind_whole_idea_prerope_kv_results.json
│   ├── blind_sharp_entities_prerope_kv.py
│   └── blind_sharp_entities_prerope_kv_results.json
├── docs/
│   ├── 00_ARCHITECTURE_AND_WHY.md         # Why text RAG fails vs Layer A + Layer B KV continuity
│   └── 04_PORTING_AND_VERIFICATION_GUIDE.md  # Engine hooks + 4-gate red-team test suite
└── src/
    ├── 01_portable_kv_continuity.hpp      # Portable structs, LayerQuantCodec, & API
    ├── 02_portable_kv_continuity_ops.cpp  # Compaction, Hadamard, Delta-RoPE, Void Box, Manifest
    └── 03_portable_slot_persistence.py    # Atomic slot save/restore + LCP budget manager
```

## Quick Build & Syntax Verification

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python3 -m py_compile src/03_portable_slot_persistence.py
```

See [docs/04_PORTING_AND_VERIFICATION_GUIDE.md](docs/04_PORTING_AND_VERIFICATION_GUIDE.md) for wiring `capture_and_archive_eviction(...)` and `reload_archived_block_into_cells(...)` into your inference server's `seq_rm` / slot lifecycle and running the 4-test falsification suite.

---
*Released under the MIT License by Omega Cipher Labs.*
