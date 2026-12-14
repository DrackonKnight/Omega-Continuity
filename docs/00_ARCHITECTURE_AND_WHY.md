# Portable Neural KV Continuity & Eviction-Capture Architecture (v1.0)
*Designed for Omega Cipher Systems (OCS), by Omega Cipher Labs.*

> **Scope & Sanitization Notice:** This package is a **hardware-agnostic, model-agnostic** reference specification and implementation for preserving working neural KV / recurrent state across session switches and context-window evictions. It contains **only** the KV continuity, Slot persistence, sparse heavy-hitter archival, Delta-RoPE re-rotation, and bounded quantization error-feedback math used for this engine. All local device paths, hardware identifiers, model weights/names, personal data, and unrelated kernel families are intentionally excluded.

---

## 1. Why Text-Only RAG Memory ("Overflow") Is Not Enough — And Why KV Gets Lost

Most local agent stacks rely exclusively on external text retrieval (vector DB / SQLite / RAG) when context resets or switches occur. That creates two severe failure modes:

1. **Neural Amnesia Across Process Restarts & Accelerator Handoffs:**
   When an inference backend shuts down cleanly or swaps models on shared memory/VRAM, the live Key/Value (`KV`) tensors, sparse index structures, and recurrent state buffers are discarded unless explicitly serialized. Reloading from text re-prefills thousands of tokens slowly and loses subtle multi-token attention bindings.
2. **Silent Prefix Destruction in Wrapper / Harness Trim Loops:**
   Many agent wrappers trim conversation history to a small character budget (e.g., pruning old message pairs from the front of `messages[]`, or mutating earlier tool results in place). Any prefix edit invalidates the Longest Common Prefix (`LCP`) in the inference server:
   - In pure Transformer KV caches, the server runs `seq_rm` past the mismatch and forces partial/full re-prefill.
   - In **hybrid recurrent + sparse-attention** models (e.g., Gated DeltaNet + Top-K Sparse Attention), recurrent state cannot rewind arbitrarily without checkpoints, so any prefix break triggers a full `seq_rm(0, -1)` **wipe of the entire live neural state**.
3. **Discarding Evicted Attention States Forever (`seq_rm`):**
   When context actually fills and `seq_rm(seq_id, p0, p1)` shifts or evicts old tokens `[p0, p1)`, those contextualized Key/Value vectors—built across every transformer layer—are destroyed. Re-injecting raw text summaries later is much noisier and costs extra prefill compute.

---

## 2. Two-Layer Neural Continuity Solution

To make working memory persist **inside the model's real KV/recurrent state**, we split continuity into two complementary layers:

### Layer A — Lossless Neural Slot Persistence + Append-Only Prefix Discipline
- **Atomic Slot Snapshots:** Enable server-side slot serialization (`--slot-save-path <dir>`) with atomic temporary-file commits (`*.slot.tmp` -> `*.slot` after verifying byte count and a strict rolling disk quota, e.g. `<= 2.0 GiB`).
- **Pre-Stop Hook:** Before any model switch or server shutdown, check `/health`; if live, snapshot Slot 0 (`POST /slots/0?action=save`) while idle, then terminate cleanly.
- **Boot Restore Hook:** On startup, if a matching snapshot exists (matching quantization/architecture/slot bounds), restore Slot 0 (`POST /slots/0?action=restore`) before serving user turns, invalidating any separate GPU hot-KV staging cache so stale device pointers never survive a restore.
- **Prefix-Preserving Wrapper Budget:** Scale the wrapper's conversation budget dynamically to `~70-75%` of configured `n_ctx` (reserving headroom for reasoning + reply), keep earlier turns **strictly immutable and append-only** until real window pressure hits, and avoid in-place mutation of past messages so `LCP` hits stay at `100%`.

### Layer B — Intra-Engine Eviction-Boundary Capture, Condense & Delta-RoPE Reload
When real window pressure forces eviction (`seq_rm`), Layer B intercepts the cells **before** they are cleared:

1. **Draft Rollback Filter (Zero Speculative Spam):**
   Speculative decoding (`MTP` / draft models) frequently calls `seq_rm` on `1..8` rejected tokens. Layer B enforces a minimum evicted cell threshold (default `min_cells = 32` or `64`) so speculative rollbacks never pollute the archive.
2. **Empirical Heavy-Hitter Scoring (Zero Extra Matrix Multiply):**
   - When a sparse-attention / Hot-KV bank selector is active, every cell selection increments an integer hit counter `hit_cnt[cell]`.
   - When dense/full-cache mode is active (no sparse selector), fall back to Layer-0 Key L2 norm energy.
   - Boundary anchors (first `A` sink/header cells and last `A` tail cells of the evicted window, e.g. `A = 4`) receive an explicit anchor priority boost so structural framing is retained.
   - Top `keep_pct` (`15-20%`, rounded down to a multiple of the indexer pool stride `kpool`) are retained, giving `5x-7x` compaction.
3. **Why Sparse Indexer Raw Keys (`k_raw`) Simplify Reload:**
   In block-sparse / pooled-indexer architectures where the side buffer stores **`[k_raw | pooled_key]`** prior to RMSNorm and RoPE rotation:
   - `k_raw` is **position-invariant** (neither normalized nor RoPE-rotated yet).
   - Copying `k_raw` directly back into reloaded indexer cells and marking the sequence indexer layout stale automatically causes the next forward pass to re-pool, re-norm, and re-apply RoPE at the **new target positions** accurately.
4. **Solving the RoPE & Rotation Trap on Reloaded Attention Keys:**
   Stored Attention Keys `K` already carry:
   - Rotary Positional Embeddings (`RoPE` / `IMRoPE` / `NEOX`) baked in at `orig_pos`, and
   - Optional orthogonal Hadamard channel rotation (`H`) used before KV quantization (`H * H = I` because normalized Walsh-Hadamard is its own inverse).
   If you reload a Key from `orig_pos` into target position `target_pos` without adjusting angles, `Q * K^T` sees corrupted relative distances (`q_pos - orig_pos` instead of `q_pos - target_pos`).
   **Exact Reload Transform:**
   1. Safe backend read (`memcpy` if Host RAM buffer; `backend_tensor_get` if device/VRAM buffer — preventing GPU pointer dereference crashes!).
   2. Dequantize `K` row to `FP32`.
   3. If `n_rot_k > 0` (Hadamard KV enabled): apply orthogonal inverse `H^T` (`H`) per `n_rot_k` block.
   4. Apply exact relative RoPE rotation by `delta = target_pos - orig_pos` over `[n_offs .. n_offs + n_rot)`. *(For M-RoPE / IMRoPE text tokens where `(t, y, x, z)` coordinates share the text position, standard NEOX pairing handles arbitrary integer shifts identically.)*
   5. If `n_rot_k > 0`: re-apply forward Hadamard `H`.
   6. Re-quantize `K` back to target storage format with Void Box residual compensation (Section 3).
   7. Copy Value (`V`) rows directly (Values carry zero RoPE dependence and stay in the same basis).
5. **Offset-Aware Prompt Injection (`pos_offset`):**
   If reloaded cells are placed into positions `[0 .. N_reloaded)` before incoming prompt tokens, increment the slot's next-token position base by `stage55_pos_offset = N_reloaded` and skip `seq_rm` across `[0 .. N_reloaded)` so subsequent prompt prefills attend causally across the reloaded condensed KV anchors at positions `< P_query`.

---

## 3. Applied Mathematical Primitives Used in This Engine

Only the exact mathematical transforms required for KV continuity and quantization resilience are included here:

1. **Omega Chaos Residue Floor ($\Omega = 0.0341$):**
   Derived from $\alpha \times \delta$. Acts as a numerical safety floor preventing denominator collapse and setting the conservative feedback gain during KV re-quantization.
2. **Syntonic Komma Ratchet ($K = 81/80 = 1.0125$):**
   Breaks harmonic symmetry lock at discrete boundaries ($K \cdot \Omega \approx 0.03452625$).
3. **Module 16 Boundary Phase Wedge ($\theta_{\text{wedge}}$):**
   Applied to boundary anchor Keys on archival capture to preserve sub-quantization phase continuity across evicted chunk seams:
   $$\theta_{\text{wedge}} = r_{\text{norm}} \cdot \Omega \cdot K$$
   Applied as a minimal 2D Givens rotation on the leading active pair $(k_0, k_1)$ before archival packing.
4. **Void Box Kahan Error-Feedback Carry ($r_t$):**
   When converting re-rotated `FP32` Keys back into quantized cache rows (e.g. `Q8_0` / block-scaled ints), truncation drops sub-LSB tail energy. Before writing final quantized blocks, we measure block reconstruction residual:
   $$r_t = x_t - \operatorname{dequant}(\operatorname{quant}(x_t))$$
   and run a bounded single-pass residual compensation ($x'_t = x_t + \Omega \cdot r_{t-1}$ or intra-block Kahan carry $c \leftarrow \Omega \cdot (x_t - \hat{x}_t)$ across sequential channels within scale limits) so phase/norm drift stays bounded without amplifying outliers.
5. **Dual-Write Manifest Bridge:**
   Every binary archive append writes an atomic JSONL metadata record (`block_id, seq_id, pos_min, pos_max, n_evicted, n_kept, phase_fingerprint, bin_offset, bin_bytes, voidbox_res_rms`) with a capped rolling file limit so long-running daemons never exhaust disk.
