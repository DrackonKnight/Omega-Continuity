/*
 * 02_portable_kv_continuity_ops.cpp
 * Hardware-agnostic, model-agnostic implementation of Two-Layer KV Eviction Capture,
 * Heavy-Hitter Selection, Module 16 + Void Box Quantization, Delta-RoPE Re-Rotation,
 * and Condensed Archive Reload.
 *
 * Designed for Omega Cipher Systems (OCS), by Omega Cipher Labs.
 */

#include "01_portable_kv_continuity.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace ocs_kv_continuity {

// In-place normalized Fast Walsh-Hadamard Transform: O(n log n), zero heap.
static inline void fwht_inplace(float * x, int64_t n) {
    for (int64_t len = 1; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += len << 1) {
            for (int64_t j = i; j < i + len; ++j) {
                const float a = x[j], b = x[j + len];
                x[j] = a + b; x[j + len] = a - b;
            }
        }
    }
    const float sc = 1.0f / std::sqrt((float) n);
    for (int64_t i = 0; i < n; ++i) x[i] *= sc;
}

// True if H is the normalized Sylvester Hadamard matrix (verified once per pointer).
static bool is_sylvester(const float * H, int64_t n) {
    thread_local const float * last_H = nullptr; thread_local int64_t last_n = 0; thread_local bool last_ok = false;
    if (H == last_H && n == last_n) return last_ok;
    bool ok = (n & (n - 1)) == 0;
    const float sc = 1.0f / std::sqrt((float) n);
    for (int64_t i = 0; ok && i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            const float e = (__builtin_popcountll((unsigned long long) (i & j)) & 1) ? -sc : sc;
            if (std::fabs(H[i * n + j] - e) > 1e-4f) { ok = false; break; }
        }
    last_H = H; last_n = n; last_ok = ok;
    return ok;
}

void apply_hadamard_blocks(float * vec, int64_t n_heads, int64_t head_dim, int64_t block_dim, const float * H) {
    if (!H || block_dim <= 0 || head_dim < block_dim || (head_dim % block_dim) != 0) {
        return;
    }
    const int64_t n_blocks = head_dim / block_dim;
    if (is_sylvester(H, block_dim)) {
        for (int64_t k = 0; k < n_heads * n_blocks; ++k) fwht_inplace(vec + k * block_dim, block_dim);
        return;
    }
    // Fallback for non-Sylvester rotations: dense matvec with reused scratch.
    thread_local std::vector<float> tmp;
    tmp.resize((size_t) block_dim);
    for (int64_t k = 0; k < n_heads * n_blocks; ++k) {
        float * blk = vec + k * block_dim;
        for (int64_t i = 0; i < block_dim; ++i) {
            const float * row = H + i * block_dim;
            float acc = 0.0f;
            for (int64_t j = 0; j < block_dim; ++j) acc += row[j] * blk[j];
            tmp[(size_t) i] = acc;
        }
        std::memcpy(blk, tmp.data(), (size_t) block_dim * sizeof(float));
    }
}

void apply_procrustes_affine_f32(
    float * vec,
    int64_t n_heads,
    int64_t head_dim,
    const ProcrustesAffineBasis & basis) {
    if (!vec || !basis.r_right || basis.dim <= 0 || basis.dim != head_dim || n_heads <= 0) {
        return;
    }
    const int64_t d = basis.dim;
    thread_local std::vector<float> centered, out;
    centered.resize((size_t) d);
    out.resize((size_t) d);

    for (int64_t h = 0; h < n_heads; ++h) {
        float * hp = vec + h * d;
        for (int64_t i = 0; i < d; ++i) {
            centered[(size_t) i] = basis.mu_src ? (hp[i] - basis.mu_src[i]) : hp[i];
        }
        // out[j] = mu_tgt[j] + scale * sum_i centered[i] * r_right[i * d + j]
        for (int64_t j = 0; j < d; ++j) {
            out[(size_t) j] = 0.0f;
        }
        for (int64_t i = 0; i < d; ++i) {
            const float ci = centered[(size_t) i] * basis.scale;
            const float * row = basis.r_right + i * d;
            for (int64_t j = 0; j < d; ++j) {
                out[(size_t) j] += ci * row[j];
            }
        }
        if (basis.mu_tgt) {
            for (int64_t j = 0; j < d; ++j) {
                hp[j] = out[(size_t) j] + basis.mu_tgt[j];
            }
        } else {
            std::memcpy(hp, out.data(), (size_t) d * sizeof(float));
        }
    }
}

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
    const float * ext_freq_factors) {

    if (delta_pos == 0 || mode == RopeMode::NONE || n_rot < 2 || n_offs + n_rot > (uint32_t) head_dim) {
        return;
    }

    const int64_t half = (int64_t) n_rot / 2;
    const float log_base = std::log(std::max(1.0001f, freq_base));

    thread_local std::vector<float> inv_tab, cos_tab, sin_tab;
    thread_local uint32_t inv_n_rot = 0; thread_local float inv_base = 0.0f;
    if (inv_n_rot != n_rot || inv_base != freq_base) {
        inv_tab.resize((size_t) half);
        for (int64_t i = 0; i < half; ++i) inv_tab[(size_t) i] = std::exp(-2.0f * (float) i * log_base / (float) n_rot);
        inv_n_rot = n_rot; inv_base = freq_base;
    }
    cos_tab.resize((size_t) half); sin_tab.resize((size_t) half);
    for (int64_t i = 0; i < half; ++i) {
        const float inv_freq = inv_tab[(size_t) i];
        const float ext = ext_freq_factors ? (1.0f / std::max(1e-6f, ext_freq_factors[i])) : 1.0f;
        const float theta = (float) delta_pos * inv_freq * freq_scale * ext;
        cos_tab[(size_t) i] = std::cos(theta);
        sin_tab[(size_t) i] = std::sin(theta);
    }

    for (int64_t h = 0; h < n_heads; ++h) {
        float * base = k_f32 + h * head_dim + n_offs;
        if (mode == RopeMode::NEOX) {
            for (int64_t i = 0; i < half; ++i) {
                const float x0 = base[i];
                const float x1 = base[i + half];
                const float c = cos_tab[(size_t) i];
                const float s = sin_tab[(size_t) i];
                base[i]        = x0 * c - x1 * s;
                base[i + half] = x0 * s + x1 * c;
            }
        } else {
            for (int64_t i = 0; i < half; ++i) {
                const float x0 = base[2 * i];
                const float x1 = base[2 * i + 1];
                const float c = cos_tab[(size_t) i];
                const float s = sin_tab[(size_t) i];
                base[2 * i]     = x0 * c - x1 * s;
                base[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

void apply_module16_boundary_wedge(float * k_f32, int64_t n_elem, float remainder_r) {
    if (!k_f32 || n_elem < 2 || std::fabs(remainder_r) < 1e-8f) {
        return;
    }
    const float theta_wedge = std::clamp(remainder_r, -1.0f, 1.0f) * WEDGE_GAIN;
    const float c = std::cos(theta_wedge);
    const float s = std::sin(theta_wedge);
    const float k0 = k_f32[0];
    const float k1 = k_f32[1];
    k_f32[0] = k0 * c - k1 * s;
    k_f32[1] = k0 * s + k1 * c;
}

float quantize_with_voidbox_carry(
    const float * k_f32,
    void * raw_out,
    int64_t n_elem,
    const LayerQuantCodec & codec,
    bool enabled) {

    if (!enabled || !codec.dequant_k) {
        codec.quant_k(k_f32, raw_out, n_elem);
        return 0.0f;
    }

    // Pass 1: baseline quantization & residual measurement
    codec.quant_k(k_f32, raw_out, n_elem);
    thread_local std::vector<float> recon, comp;
    recon.resize((size_t) n_elem); comp.resize((size_t) n_elem);
    codec.dequant_k(raw_out, recon.data(), n_elem);

    // Bounded Kahan / Void Box residual feedback carry along adjacent elements
    float carry = 0.0f;
    for (int64_t i = 0; i < n_elem; ++i) {
        const float r = k_f32[i] - recon[(size_t) i];
        comp[(size_t) i] = k_f32[i] + OMEGA * carry;
        carry = r;
    }

    // Pass 2: error-compensated quantization
    codec.quant_k(comp.data(), raw_out, n_elem);
    codec.dequant_k(raw_out, recon.data(), n_elem);

    double post_sq = 0.0;
    for (int64_t i = 0; i < n_elem; ++i) {
        const float d = k_f32[i] - recon[(size_t) i];
        post_sq += (double) d * (double) d;
    }
    return n_elem > 0 ? (float) std::sqrt(post_sq / (double) n_elem) : 0.0f;
}

std::vector<CellSnapshotRef> select_heavy_hitter_cells(
    const ArchConfig & cfg,
    const std::vector<CellSnapshotRef> & candidates,
    const std::function<float(uint32_t cell_idx)> & energy_fallback_fn) {

    std::vector<CellSnapshotRef> clean;
    clean.reserve(candidates.size());
    for (const auto & c : candidates) {
        if (!c.already_recalled) {
            clean.push_back(c);
        }
    }
    if (clean.size() < cfg.min_evict_cells) {
        return {};
    }

    // Sort chronologically first so leading/trailing structural anchors are identified
    std::sort(clean.begin(), clean.end(), [](const CellSnapshotRef & a, const CellSnapshotRef & b) {
        return a.orig_pos < b.orig_pos;
    });

    size_t target = (clean.size() * std::max<uint32_t>(1u, cfg.keep_pct)) / 100u;
    target = std::clamp<size_t>(target, cfg.min_keep_cells, cfg.max_keep_cells);
    if (cfg.kpool_stride > 1) {
        target = (target / cfg.kpool_stride) * cfg.kpool_stride;
        if (target == 0 && clean.size() >= cfg.kpool_stride) {
            target = cfg.kpool_stride;
        }
    }
    target = std::min(target, clean.size());
    if (target == 0) {
        return {};
    }

    struct Ranked {
        size_t idx;
        double score;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(clean.size());
    for (size_t i = 0; i < clean.size(); ++i) {
        double sc = (double) clean[i].hit_score;
        if (sc <= 0.0 && energy_fallback_fn) {
            sc = (double) energy_fallback_fn(clean[i].cell_idx);
        }
        const bool is_edge = (i < cfg.anchor_edges) || (i + cfg.anchor_edges >= clean.size());
        if (is_edge) {
            sc += 1e9;
        }
        ranked.push_back({i, sc});
    }

    std::partial_sort(ranked.begin(), ranked.begin() + target, ranked.end(),
        [](const Ranked & a, const Ranked & b) { return a.score > b.score; });

    std::vector<CellSnapshotRef> kept;
    kept.reserve(target);
    for (size_t i = 0; i < target; ++i) {
        kept.push_back(clean[ranked[i].idx]);
    }
    std::sort(kept.begin(), kept.end(), [](const CellSnapshotRef & a, const CellSnapshotRef & b) {
        return a.orig_pos < b.orig_pos;
    });
    return kept;
}

bool capture_and_archive_eviction(
    const std::string & archive_dir,
    const ArchConfig & cfg,
    const std::vector<LayerQuantCodec> & codecs,
    const CacheAccessor & io,
    int32_t seq_id,
    const std::vector<CellSnapshotRef> & candidates,
    uint64_t block_id,
    uint64_t ts_us) {

    if (archive_dir.empty() || codecs.size() != cfg.n_kv_layers || cfg.n_kv_layers == 0) {
        return false;
    }

    const int64_t n_k_elem = (int64_t) cfg.n_head_kv * (int64_t) cfg.n_embd_head_k;
    auto energy_fn = [&](uint32_t cell_idx) -> float {
        std::vector<uint8_t> buf(codecs[0].row_bytes_k);
        std::vector<float> kf((size_t) n_k_elem);
        io.read_k(0, cell_idx, buf.data(), buf.size());
        codecs[0].dequant_k(buf.data(), kf.data(), n_k_elem);
        double acc = 0.0;
        for (float v : kf) acc += (double) v * (double) v;
        return (float) std::sqrt(acc);
    };

    const auto kept = select_heavy_hitter_cells(cfg, candidates, energy_fn);
    if (kept.empty()) {
        return false;
    }

    fs::create_directories(archive_dir);
    const fs::path bin_path = fs::path(archive_dir) / "kv_archive_blocks.bin";
    const fs::path idx_path = fs::path(archive_dir) / "kv_archive_index.jsonl";

    // Enforce rolling byte cap
    if (fs::exists(bin_path) && cfg.max_archive_mb > 0) {
        const uint64_t sz = fs::file_size(bin_path);
        if (sz > cfg.max_archive_mb * 1024ull * 1024ull) {
            const fs::path prev_path = fs::path(archive_dir) / "kv_archive_blocks.prev.bin";
            std::error_code ec;
            fs::rename(bin_path, prev_path, ec);
        }
    }

    ArchivedBlockHeader hdr;
    hdr.block_id  = block_id;
    hdr.seq_id    = seq_id;
    hdr.pos_min   = kept.front().orig_pos;
    hdr.pos_max   = kept.back().orig_pos;
    hdr.n_evicted = (uint32_t) candidates.size();
    hdr.n_kept    = (uint32_t) kept.size();
    hdr.n_layers  = cfg.n_kv_layers;
    hdr.kpool     = cfg.kpool_stride;
    hdr.ts_us     = ts_us;

    // Build Layer-0 mean phase/direction fingerprint for cold block matching
    std::vector<float> fp_sum(FINGERPRINT_DIMS, 0.0f);
    std::vector<uint8_t> tmp_k(codecs[0].row_bytes_k);
    std::vector<float> kf((size_t) n_k_elem);
    for (const auto & c : kept) {
        io.read_k(0, c.cell_idx, tmp_k.data(), tmp_k.size());
        codecs[0].dequant_k(tmp_k.data(), kf.data(), n_k_elem);
        const uint32_t lim = std::min<uint32_t>(FINGERPRINT_DIMS, (uint32_t) n_k_elem);
        for (uint32_t d = 0; d < lim; ++d) {
            fp_sum[d] += kf[d];
        }
    }
    double fp_norm = 0.0;
    for (float x : fp_sum) fp_norm += (double) x * (double) x;
    fp_norm = std::sqrt(std::max(1e-12, fp_norm));
    for (uint32_t d = 0; d < FINGERPRINT_DIMS; ++d) {
        hdr.fingerprint[d] = (float) ((double) fp_sum[d] / fp_norm);
    }

    std::ofstream bf(bin_path, std::ios::binary | std::ios::app);
    if (!bf) return false;
    const uint64_t bin_offset = (uint64_t) bf.tellp();

    bf.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));

    for (const auto & c : kept) {
        bf.write(reinterpret_cast<const char *>(&c.orig_pos), sizeof(c.orig_pos));
        bf.write(reinterpret_cast<const char *>(&c.token_id), sizeof(c.token_id));
        bf.write(reinterpret_cast<const char *>(&c.hit_score), sizeof(c.hit_score));
    }

    double rms_sum = 0.0;
    uint32_t rms_cnt = 0;
    for (uint32_t ikv = 0; ikv < cfg.n_kv_layers; ++ikv) {
        std::vector<uint8_t> kbuf(codecs[ikv].row_bytes_k);
        std::vector<uint8_t> vbuf(codecs[ikv].row_bytes_v);
        std::vector<uint8_t> ibuf(codecs[ikv].row_bytes_idx_raw);
        for (size_t j = 0; j < kept.size(); ++j) {
            io.read_k(ikv, kept[j].cell_idx, kbuf.data(), kbuf.size());
            io.read_v(ikv, kept[j].cell_idx, vbuf.data(), vbuf.size());
            if (cfg.enable_mod16 && j == 0) {
                codecs[ikv].dequant_k(kbuf.data(), kf.data(), n_k_elem);
                apply_module16_boundary_wedge(kf.data(), n_k_elem, OMEGA);
                rms_sum += quantize_with_voidbox_carry(kf.data(), kbuf.data(), n_k_elem, codecs[ikv], cfg.enable_voidbox);
                rms_cnt++;
            }
            bf.write(reinterpret_cast<const char *>(kbuf.data()), kbuf.size());
            bf.write(reinterpret_cast<const char *>(vbuf.data()), vbuf.size());
            if (io.read_idx_raw && !ibuf.empty()) {
                io.read_idx_raw(ikv, kept[j].cell_idx, ibuf.data(), ibuf.size());
                bf.write(reinterpret_cast<const char *>(ibuf.data()), ibuf.size());
            }
        }
    }

    const uint64_t bin_end = (uint64_t) bf.tellp();
    bf.flush();
    const float avg_rms = rms_cnt ? (float) (rms_sum / rms_cnt) : 0.0f;

    std::ofstream jf(idx_path, std::ios::app);
    if (jf) {
        jf << "{\"block_id\":" << block_id
           << ",\"seq_id\":" << seq_id
           << ",\"pos_min\":" << hdr.pos_min
           << ",\"pos_max\":" << hdr.pos_max
           << ",\"n_evicted\":" << hdr.n_evicted
           << ",\"n_kept\":" << hdr.n_kept
           << ",\"kpool\":" << hdr.kpool
           << ",\"bin_offset\":" << bin_offset
           << ",\"bin_bytes\":" << (bin_end - bin_offset)
           << ",\"voidbox_res_rms\":" << avg_rms << "}\n";
    }
    return true;
}

int32_t reload_archived_block_into_cells(
    const std::string & archive_dir,
    uint64_t target_block_id,
    const ArchConfig & cfg,
    const std::vector<LayerQuantCodec> & codecs,
    const CacheAccessor & io,
    const std::vector<uint32_t> & free_cells,
    int32_t pos_target,
    std::vector<int32_t> & out_reloaded_pos,
    std::vector<int32_t> & out_reloaded_tok) {

    const fs::path bin_path = fs::path(archive_dir) / "kv_archive_blocks.bin";
    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf || codecs.size() != cfg.n_kv_layers) {
        return 0;
    }

    // Locate requested or latest matching block
    std::streampos chosen_payload_pos = -1;
    ArchivedBlockHeader chosen_hdr{};
    while (bf.peek() != EOF) {
        ArchivedBlockHeader hdr{};
        if (!bf.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) break;
        if (hdr.magic != ARCHIVE_MAGIC || hdr.n_layers != cfg.n_kv_layers) break;

        const std::streampos payload_pos = bf.tellg();
        size_t payload_bytes = (size_t) hdr.n_kept * (sizeof(int32_t) * 2 + sizeof(uint32_t));
        for (uint32_t ikv = 0; ikv < hdr.n_layers; ++ikv) {
            payload_bytes += (size_t) hdr.n_kept * (codecs[ikv].row_bytes_k + codecs[ikv].row_bytes_v + codecs[ikv].row_bytes_idx_raw);
        }

        if (target_block_id == UINT64_MAX || hdr.block_id == target_block_id) {
            chosen_hdr = hdr;
            chosen_payload_pos = payload_pos;
            if (hdr.block_id == target_block_id) break;
        }
        bf.seekg((std::streamoff) payload_bytes, std::ios::cur);
    }

    if (chosen_payload_pos < 0 || chosen_hdr.n_kept == 0 || free_cells.size() < chosen_hdr.n_kept) {
        return 0;
    }

    bf.clear();
    bf.seekg(chosen_payload_pos);

    std::vector<int32_t> orig_pos(chosen_hdr.n_kept);
    std::vector<int32_t> tok_ids(chosen_hdr.n_kept);
    for (uint32_t j = 0; j < chosen_hdr.n_kept; ++j) {
        uint32_t sc = 0;
        bf.read(reinterpret_cast<char *>(&orig_pos[j]), sizeof(int32_t));
        bf.read(reinterpret_cast<char *>(&tok_ids[j]), sizeof(int32_t));
        bf.read(reinterpret_cast<char *>(&sc), sizeof(uint32_t));
    }

    const int64_t n_k_elem = (int64_t) cfg.n_head_kv * (int64_t) cfg.n_embd_head_k;
    std::vector<float> kf((size_t) n_k_elem);

    for (uint32_t ikv = 0; ikv < cfg.n_kv_layers; ++ikv) {
        std::vector<uint8_t> kbuf(codecs[ikv].row_bytes_k);
        std::vector<uint8_t> vbuf(codecs[ikv].row_bytes_v);
        std::vector<uint8_t> ibuf(codecs[ikv].row_bytes_idx_raw);

        for (uint32_t j = 0; j < chosen_hdr.n_kept; ++j) {
            bf.read(reinterpret_cast<char *>(kbuf.data()), kbuf.size());
            bf.read(reinterpret_cast<char *>(vbuf.data()), vbuf.size());
            if (!ibuf.empty()) {
                bf.read(reinterpret_cast<char *>(ibuf.data()), ibuf.size());
            }

            const int32_t new_pos = pos_target + (int32_t) j;
            const int32_t delta = new_pos - orig_pos[j];
            if (delta != 0) {
                codecs[ikv].dequant_k(kbuf.data(), kf.data(), n_k_elem);
                if (cfg.hadamard_k_dim > 0 && io.hadamard_k_matrix) {
                    apply_hadamard_blocks(kf.data(), cfg.n_head_kv, cfg.n_embd_head_k, cfg.hadamard_k_dim, io.hadamard_k_matrix);
                }
                rerotate_key_delta_f32(
                    kf.data(), cfg.n_head_kv, cfg.n_embd_head_k,
                    cfg.rope_mode, cfg.rope_n_rot, cfg.rope_n_offs,
                    cfg.rope_freq_base, cfg.rope_freq_scale, delta);
                if (cfg.hadamard_k_dim > 0 && io.hadamard_k_matrix) {
                    apply_hadamard_blocks(kf.data(), cfg.n_head_kv, cfg.n_embd_head_k, cfg.hadamard_k_dim, io.hadamard_k_matrix);
                }
                quantize_with_voidbox_carry(kf.data(), kbuf.data(), n_k_elem, codecs[ikv], cfg.enable_voidbox);
            }

            const uint32_t c = free_cells[j];
            io.write_k(ikv, c, kbuf.data(), kbuf.size());
            io.write_v(ikv, c, vbuf.data(), vbuf.size());
            if (io.write_idx_raw && !ibuf.empty()) {
                io.write_idx_raw(ikv, c, ibuf.data(), ibuf.size());
            }
        }
    }

    out_reloaded_pos.resize(chosen_hdr.n_kept);
    out_reloaded_tok.resize(chosen_hdr.n_kept);
    for (uint32_t j = 0; j < chosen_hdr.n_kept; ++j) {
        out_reloaded_pos[j] = pos_target + (int32_t) j;
        out_reloaded_tok[j] = tok_ids[j];
    }
    return (int32_t) chosen_hdr.n_kept;
}

} // namespace ocs_kv_continuity
