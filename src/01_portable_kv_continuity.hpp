#pragma once
/*
 * 01_portable_kv_continuity.hpp
 * Hardware-agnostic, model-agnostic Two-Layer KV Continuity & Eviction-Archive Interface.
 *
 * Designed for Omega Cipher Systems (OCS), by Omega Cipher Labs.
 */

#include <cstdint>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace ocs_kv_continuity {

constexpr float OMEGA = 0.0341f;
constexpr float KOMMA = 1.0125f; // 81/80
constexpr float WEDGE_GAIN = OMEGA * KOMMA; // ~0.03452625f
constexpr uint32_t ARCHIVE_MAGIC = 0x35355453u; // "ST55"
constexpr uint32_t FINGERPRINT_DIMS = 64u;

enum class RopeMode : uint8_t {
    NONE   = 0,
    NORM   = 1, // adjacent pairs (2i, 2i+1)
    NEOX   = 2, // split halves (i, i + n_rot/2) -- also used for 1D text shifts in IMRoPE/M-RoPE
};

struct ArchConfig {
    // Model geometry (agnostic across dense, GQA, sparse QSA, hybrid recurrent)
    uint32_t n_kv_layers     = 0;
    uint32_t n_head_kv       = 0;
    uint32_t n_embd_head_k   = 0;
    uint32_t n_embd_head_v   = 0;
    uint32_t idx_dim_raw     = 0;   // 0 if model has no sparse side-indexer raw key
    uint32_t kpool_stride    = 1;   // align kept cells to multiple of kpool_stride (>= 1)

    // RoPE / Rotation geometry
    RopeMode rope_mode       = RopeMode::NEOX;
    uint32_t rope_n_rot      = 0;
    uint32_t rope_n_offs     = 0;
    float    rope_freq_base  = 10000.0f;
    float    rope_freq_scale = 1.0f;
    uint32_t hadamard_k_dim  = 0;   // 0 if K cache is not Hadamard-rotated

    // Policy knobs
    uint32_t min_evict_cells = 32;  // filters out speculative-decoding 1..8 token rollbacks
    uint32_t keep_pct        = 20;  // retain 20% heavy-hitters + anchors (~5x compaction)
    uint32_t min_keep_cells  = 8;
    uint32_t max_keep_cells  = 256;
    uint32_t anchor_edges    = 4;   // preserve leading & trailing structural boundary cells
    uint64_t max_archive_mb  = 512; // bounded rolling binary quota
    bool     enable_voidbox  = false; // OFF: KV voidbox hurt keys (KL 0.0104 vs q8 0.0014)
    bool     enable_mod16    = true;
};

struct LayerQuantCodec {
    size_t row_bytes_k = 0;
    size_t row_bytes_v = 0;
    size_t row_bytes_idx_raw = 0; // raw indexer key bytes only (excludes pooled half)

    // Codec callbacks let this module work with any quantization (FP16, Q8_0, Q4_0, etc.)
    std::function<void(const void * raw, float * f32_out, int64_t n_elem)> dequant_k;
    std::function<void(const float * f32_in, void * raw_out, int64_t n_elem)> quant_k;
};

struct CellSnapshotRef {
    uint32_t cell_idx = 0;
    int32_t  orig_pos = 0;
    int32_t  token_id = -1;
    uint32_t hit_score = 0;
    bool     already_recalled = false; // prevent redundant re-archiving of reloaded anchors
};

struct ArchivedBlockHeader {
    uint32_t magic      = ARCHIVE_MAGIC;
    uint32_t version    = 1;
    uint64_t block_id   = 0;
    int32_t  seq_id     = 0;
    int32_t  pos_min    = 0;
    int32_t  pos_max    = 0;
    uint32_t n_evicted  = 0;
    uint32_t n_kept     = 0;
    uint32_t n_layers   = 0;
    uint32_t kpool      = 1;
    uint64_t ts_us      = 0;
    float    voidbox_res_rms = 0.0f;
    float    fingerprint[FINGERPRINT_DIMS] = {0};
};

// Backend-safe I/O interface (works identically for Host RAM mmap, CPU RAM, CUDA, Metal, Vulkan)
struct CacheAccessor {
    std::function<void(uint32_t ikv, uint32_t cell, void * host_dst, size_t nbytes)> read_k;
    std::function<void(uint32_t ikv, uint32_t cell, void * host_dst, size_t nbytes)> read_v;
    std::function<void(uint32_t ikv, uint32_t cell, const void * host_src, size_t nbytes)> write_k;
    std::function<void(uint32_t ikv, uint32_t cell, const void * host_src, size_t nbytes)> write_v;

    // Optional sparse indexer raw-key side-buffer hooks (no-op if model lacks side indexer)
    std::function<void(uint32_t ikv, uint32_t cell, void * host_dst, size_t nbytes)> read_idx_raw;
    std::function<void(uint32_t ikv, uint32_t cell, const void * host_src, size_t nbytes)> write_idx_raw;

    // Optional normalized Hadamard matrix H of shape [dim, dim] where H^T == H (involution)
    const float * hadamard_k_matrix = nullptr;
};

// Core transforms (model/hardware independent)
void apply_hadamard_blocks(float * vec, int64_t n_heads, int64_t head_dim, int64_t block_dim, const float * H);

// Centered, Frobenius-scale-matched SO(D) orthogonal Procrustes basis for
// zero-retraining cross-model KV subspace alignment:
//   z_hat = mu_tgt + scale * ((z_src - mu_src) @ R_right)
// where R_right is [dim, dim] row-major (R^T) and scale = ||Z_tgt - mu_tgt||_F / max(||Z_src - mu_src||_F, OMEGA).
struct ProcrustesAffineBasis {
    int64_t       dim     = 0;
    float         scale   = 1.0f;
    const float * mu_src  = nullptr; // [dim], optional (treated as 0 if null)
    const float * mu_tgt  = nullptr; // [dim], optional (treated as 0 if null)
    const float * r_right = nullptr; // [dim * dim], row-major right-multiply orthogonal matrix
};

// Applies ProcrustesAffineBasis in-place to [n_heads, head_dim] (zero heap churn via thread_local scratch).
void apply_procrustes_affine_f32(
    float * vec,
    int64_t n_heads,
    int64_t head_dim,
    const ProcrustesAffineBasis & basis);

void rerotate_key_delta_f32(
    float * k_f32,
    int64_t n_heads,
    int64_t head_dim,
    RopeMode mode,
    uint32_t n_rot,
    uint32_t n_offs,
    float freq_base,
    float freq_scale,
    int32_t delta_pos,
    const float * ext_freq_factors = nullptr);

// Module 16 boundary phase wedge on anchor key
void apply_module16_boundary_wedge(float * k_f32, int64_t n_elem, float remainder_r);

// Void Box single-pass Kahan error-feedback quantization
float quantize_with_voidbox_carry(
    const float * k_f32,
    void * raw_out,
    int64_t n_elem,
    const LayerQuantCodec & codec,
    bool enabled);

// Eviction-boundary selection & compaction (returns sorted subset of evicted candidates)
std::vector<CellSnapshotRef> select_heavy_hitter_cells(
    const ArchConfig & cfg,
    const std::vector<CellSnapshotRef> & candidates,
    const std::function<float(uint32_t cell_idx)> & energy_fallback_fn);

// Persist evicted condensed heavy-hitters + optional idx_raw + JSONL manifest bridge
bool capture_and_archive_eviction(
    const std::string & archive_dir,
    const ArchConfig & cfg,
    const std::vector<LayerQuantCodec> & codecs,
    const CacheAccessor & io,
    int32_t seq_id,
    const std::vector<CellSnapshotRef> & candidates,
    uint64_t block_id,
    uint64_t ts_us);

// Reload archived block(s) into caller-allocated free target cells starting at pos_target
int32_t reload_archived_block_into_cells(
    const std::string & archive_dir,
    uint64_t target_block_id, // UINT64_MAX = latest block
    const ArchConfig & cfg,
    const std::vector<LayerQuantCodec> & codecs,
    const CacheAccessor & io,
    const std::vector<uint32_t> & free_cells,
    int32_t pos_target,
    std::vector<int32_t> & out_reloaded_pos,
    std::vector<int32_t> & out_reloaded_tok);

} // namespace ocs_kv_continuity
