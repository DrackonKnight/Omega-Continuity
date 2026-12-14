# Benchmarks & Falsification Methodology

All metrics below were recorded directly during live testing on hardware with zero cloud fallbacks.

## 1. Test Hardware
- **Inference Workstation:** ASUS laptop — Intel i5-11400H, `16 GB` system RAM (`15.7 GiB` usable), NVIDIA RTX 3050 Ti (`4,096 MiB` VRAM), Intel 670p QLC NVMe SSD (`~630 MiB/s` sequential read ceiling).
- **Primary Model (`Stage 3 / 5 / 5.5`):** `Qwen4-35B-A3B` (`UD-IQ2_XXS`, 256 experts, top-8 routing, 3:1 Gated DeltaNet-to-Sparse-Attention).
- **Multimodal CPU Companion:** `LFM3-Omni-2B-Q4_0` (`1,001 MiB` model + `258 MiB` `mmproj`, CPU-only `-ngl 0`).
- **Pretrain Prototype (Secondary Track):** `Cipher2FailoverLM` (`72,435,840` params, 14 blocks, single trunk) trained ground-up on Apple Silicon M4 (`16 GiB` unified RAM) to step `580,028` (`2,375,794,688` tokens).

---

## 2. Long-Context MFlashKV Benchmarks (`4 GB` VRAM Ceiling)
- **`S5_128K_smoke_21k` (`-c 131072`, no MTP):** `92.05 tok/s` prefill, **`24.72 / 25.33 tok/s`** decode (`k=6`), `93.20%` Hot-KV hit rate, **`3,297.0 MiB`** peak VRAM, `733.1 MB` free RAM.
- **`S5_128K_MTP3_21k` (`-c 131072`, `MTP-3`):** `88.65 tok/s` prefill, **`27.90 / 33.57 tok/s`** decode (`86.3%` draft accept), **`3,904.0 MiB`** peak VRAM, `443.1 MB` free RAM (`needle_ok=True, math_ok=True`).
- **`S5_128K_deep_91k` (`93,061` live tokens — `>11×` larger than `65 MiB` GPU Hot-KV Bank):**
  - `L2=4096 MiB`: `3,930 MiB` VRAM, `72°C`, passed needle/math/code/JSON, but dropped free RAM to `322.0 MB` (`18.73 -> 8.03 -> 4.26 tok/s` under Windows compression).
  - **`S5_90k_guardrails` (`L2=3072 MiB`, no MTP):** **`3,320.0 MiB` peak VRAM (`< 3.3 GB`)**, sustained **`16.49 / 19.55 / 21.38 / 21.12 tok/s`**, `needle_ok=True, code_ok=True, json_ok=True, no_loop=True, temp_ok=True (77°C)`.
- **`S5_256K_MTP3_21k` (`-c 262144`):** Up to **`28.83 tok/s`** warm decode, `3,935 MiB` VRAM (`191.6–340.8 MB` free RAM; held out of daily defaults in favor of `128K` with `L2<=3072 MiB`).

---

## 3. Stage 5.5 Neural KV Continuity Verification (`4/4` PASS)
| Gate Test | Condition | Measured Result | Peak VRAM / Min Free RAM |
| :--- | :--- | :--- | :--- |
| `t1_mtp_filter` | `MTP-2` speculative rollback + short `seq_rm` (`< 32` cells) | `0` spurious archive blocks written (`archive_blocks_after_mtp=0`) | `3,636.0 MiB` / `493.8 MB` |
| `t2_eviction_and_reload` | Evict `759` cells (`COBALT-FENRIR-4192`), prove empty baseline `"UNKNOWN"`, reload `256` condensed cells (`654.7 ms`, `voidbox_res_rms=0.000113101`) | **Recalled exact secret with 0 prompt text re-injected** (`28.57 tok/s`) | `3,134.0 MiB` / `928.5 MB` |
| `t3_slot_save_restore` | Save `52` tokens (`199.1 MB`), hard kill & restart server, restore in `127.2 ms` (`mflash_invalidate_all()`) | Recalled `STARLIGHT-KOMMA-8180` (`cache_n=52`) | `3,126.0 MiB` / `505.2 MB` |
| `t4_q4_voidbox_cmp` | `-ctk q4_0 -ctv q4_0` at `-c 131072` (`voidbox=0` & `voidbox=1`) | Both passed recall (`ZENITH-OMEGA-3410`) under **`< 3.0 GB` VRAM** | `2,950–2,971 MiB` / `680–693.6 MB` |

- **Live Cross-Model GPU Switch Test:** Saved `215,248,144 B` slot -> unloaded Agent A -> loaded Agent B (`:8097 ok`) -> unloaded Agent B -> reloaded Agent A cleanly with **`cache_n=60`** warm tokens surviving at **`24.88 tok/s`** (`1,063.4 MB` free RAM).

---

## 4. Lean Multimodal Companion Optimization (`LFM3-Omni-2B`, CPU-Only)
| Workload | Default Flags | Optimized Flags (`-t 6 --no-repack -ctk q8_0 -ctv q4_0 -fa on`) | Savings |
| :--- | :--- | :--- | :--- |
| **Vision (`llama-mtmd-cli`, `-c 2048`)** | `2,129.4 MB` private (`13.87 s`) | **`1,305.8 MB`** private (`13.5 s` live) | **`-823.6 MB` (`-38.7%`)** |
| **Native 24 kHz TTS (`llama-tts`, `-c 2048`)** | `3,681.3 MB` private (`4.99 s`) | **`1,275.9 MB`** private (`2.51 s` CLI / `3.18 s` HTTP) | **`-2,405.4 MB` (`-65.3%`), `2×` faster** |
| **Live WebUI & Multimodal Edge Gate** | Blocked at `208 MB` free RAM | **`14/14` passing** (commit-aware lean guard, magic-byte validation, HTTP `400` auto-trim recovery) | Zero runtime OOMs |

---

## 5. Honest Negative Results (What Did Not Ship as Default)
- **Mixed 3-Bit (`UD-IQ3_M2`, `k=8`):** Single-shot benchmarks hit `24.81 tok/s`, but a 5-turn `--jinja` stress gate exposed a `17.14 tok/s` floor, `3,936.0 MiB` VRAM (`vram_ok=False`), and `228.4 MB` free RAM (`ram_ok=False`). Kept strictly opt-in; production remained on `UD-IQ2_XXS` (`30.50 tok/s` lossless `k=8`, `34.93–37.62 tok/s` `k=6`).
- **Pure 3-Bit (`UD-IQ3_XXS`, `13.625 GiB` experts):** Hard NVMe bandwidth bottleneck (`~11–14.8 tok/s`) on a `~630 MiB/s` QLC SSD.
