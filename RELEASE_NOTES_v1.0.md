# Release Notes — `v1.0.0` (2026-12-14)

## Highlights
1. **Stage 5 & Stage 5.5 Neural KV Continuity Engine:**
   - Fixed `65 MiB` GPU Hot-KV Bank (`8,192` slots × sparse attention layers) + Host Cold KV + eviction-boundary capture (`seq_rm` hook) + Hadamard / NEOX `delta_pos` re-rotation / Causal Temporal Void Box reload.
   - `mflash_invalidate_all()` on slot restore eliminates stale GPU Hot-KV reads after model restarts/switches.
2. **4/4 Stage 5.5 Falsification Suite Passing:**
   - Draft rollback immunity (`t1_mtp_filter`: `0` blocks created during `MTP-2` speculative decode).
   - Eviction-boundary compaction & zero-text-reinjection recall (`t2_eviction_and_reload`: `759 -> 256` kept, `28.57 tok/s`, `voidbox_res_rms=0.000113101`).
   - Cold kill/restart slot restore (`t3_slot_save_restore`: `127.2 ms` restore, exact recall).
   - Sub-3 GB `Q4_0` `128K` context recall (`t4_q4_voidbox_cmp`: `2,950–2,971 MiB` peak VRAM).
3. **Production Stability & Multimodal Edge Hardening (`14/14` Checks):**
   - Rejected mixed 3-bit/2-bit (`UD-IQ3_M2`) from production default after a 5-turn `--jinja` stress gate exposed a `17.14 tok/s` floor, `3,936 MiB` VRAM, and `228.4 MB` free RAM starvation. Kept production safely on `UD-IQ2_XXS` (`k=8` lossless at `30.50 tok/s` median / `k=6` at `34.93–37.62 tok/s`).
   - Fixed multimodal CPU companion (`LFM3-Omni-2B`) memory spikes via `--no-repack -ctk q8_0 -ctv q4_0 -fa on` + commit-headroom guard (`-823.6 MB` Vision private RAM; `-2,405.4 MB` and `2×` speed on Native 24 kHz TTS).
   - Fixed HTTP upload magic-byte verification, multi-agent image routing, and automated context-overflow trim-and-retry (`HTTP 400`).

## Known Tradeoffs & Honest Boundaries
- Pure `UD-IQ3_XXS` (`13.625 GiB` experts) remains physically limited to `~11–14.8 tok/s` on a `~630 MiB/s` QLC NVMe drive.
- On `16 GB` system RAM hosts, daily MFlashKV is safest capped at `128K` with `L2 <= 3,072 MiB`; `256K` leaves tight (`~192 MB`) free RAM headroom once `2.08 GiB` Host Cold KV is allocated.
- Cross-platform portable C++ code in `src/` excludes Windows/CUDA-specific transport glue so downstream builders can drop it into `llama.cpp`, Metal/MLX, or custom CUDA runners cleanly.
