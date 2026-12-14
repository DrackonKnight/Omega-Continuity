# Porting & Verification Guide (Model- & Hardware-Agnostic)
*Designed for Omega Cipher Systems (OCS), by Omega Cipher Labs.*

## 1. Porting to Any Inference Engine
1. **Launch Server With Slot Persistence:**
   Pass `--slot-save-path <slot_cache_dir>` to your server process and call `save_slot_before_stop()` / `restore_slot_on_boot()` from `03_portable_slot_persistence.py` around every restart or device handoff.
2. **Preserve Longest Common Prefix (`LCP`) in Agent Wrappers:**
   Use `scale_append_only_char_budget(num_ctx)` instead of small static caps like `14000` chars. Keep earlier conversation turns and tool digests immutable until real capacity approaches; mutating past turns forces `seq_rm` and breaks hybrid recurrent state.
3. **Hook Engine `seq_rm` Before Erasure (`01` & `02`):**
   - Construct an `ArchConfig` and `std::vector<LayerQuantCodec>` for the model's attention layers.
   - Maintain a lightweight per-cell `hit_cnt[cell]` counter in your attention / hot-KV selector.
   - Right before clearing `[p0, p1)` in `seq_rm`, populate `std::vector<CellSnapshotRef>` for all active cells in `[p0, p1)` and call `capture_and_archive_eviction(...)`.
4. **Invalidate Device Hot-KV Banks on State Restore:**
   When `state_read` restores serialized state into Host/CPU KV caches alongside a GPU Hot-KV Bank (e.g. Clock-SLRU), always invalidate the GPU Hot-KV mapping table immediately so stale device rows cannot be served.
5. **Handle Reloaded Offset Positions Cleanly:**
   When `reload_archived_block_into_cells(...)` injects `N` condensed heavy-hitter cells into positions `[pos_target .. pos_target + N)`, either:
   - Place them at `[0 .. N)` on an idle slot and offset subsequent new prompt token positions by `stage_pos_offset = N`, skipping `seq_rm` below `N`, OR
   - Place them immediately before the incoming query tokens `[n_past .. n_past + N)` and preserve `[0 .. n_past + N)`.

## 2. Independent Red-Team Verification Protocol
Any port should pass these 4 falsification checks before production use:
1. **Switch Survival Test (Layer A):** Plant a unique nonce (`NONCE-A`) across multi-turn chat -> run `save_slot_before_stop()` -> stop server completely -> start fresh server + `restore_slot_on_boot()` -> ask for `NONCE-A` with external RAG/Overflow disabled. Verify exact recall + `n_prompt_cached > 0`.
2. **MTP / Speculative Filter Test:** Run speculative decoding generating draft rejections (`1..8` tokens) and assert `0` spurious archive blocks are written below `min_evict_cells`.
3. **Eviction + Condensed Reload Recall Test (Layer B):** Plant a multi-sentence secret inside a prompt (`> min_evict_cells`) -> trigger `seq_rm` clearing all live KV cells -> verify **baseline failure** without reload -> call `reload_archived_block_into_cells(...)` -> verify exact recall strictly from reloaded condensed KV tensors (zero text re-injection).
4. **Budget Guard Test:** Confirm bounded disk growth under repeated evictions (`max_archive_mb` / `max_gb` rollover) and confirm `delta_pos != 0` reloads match RoPE cosine-similarity stability with Hadamard undo/redo enabled.
