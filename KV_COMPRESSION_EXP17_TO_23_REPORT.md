# KV Cache Compression & Continuity Benchmarks (Experiments 17–23)

**`21/24` (`87.5%`, beating live uncompressed `FP16` `19/24` and live `q8_0` `19/24`) at `5.88×` compression, and `18/24` (`75.0%`, beating live `q4_0` `13/24` by `+5` facts at `1.89×` smaller size) at `7.10×` compression — measured on an exact `8,184`-token / `24`-fact needle-in-a-haystack benchmark on a consumer Apple M4 MacBook Air (16 GB unified memory), zero backprop, zero training, bit-exact 32-bit `rANS`.**

---

## Headline Results — Experiment 23 Live Apples-to-Apples Scoreboard (`T = 8,184` tokens, ALL 24 Facts In-Window)

Model: `mlx-community/Qwen2.5-3B-Instruct-4bit` (`rope_theta = 1,000,000` auto-detected) · Blind disjoint $U_{\text{brain}}$ calibration: `2.98s` on 1,024 tokens of unrelated prose (**0% overlap** with haystack) · Grading: `NORM == STRICT` across every arm · Bit-exactness: `rans_bit_exact == True` on every arm.

| Arm (all run live on the exact same 8,184-token ChatML haystack) | **Total Ratio** | **24-Fact Score (`NORM == STRICT`)** | **vs `FP16` (`19/24`)** | `rANS` `K / V` bps | Mean Entropy `H` (nats) | Top-1 `P1` | `H > 0.9659` Breach |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16_Baseline` (uncompressed, `301.69 MB`) | `1.00×` | `19/24` (`79.2%`) | `baseline` | — | `0.0619` | `0.9752` | `0.56%` |
| `Standard_q8_0_KV` (live Group-64 8-bit) | `1.94×` | `19/24` (`79.2%`) | `0` | — | `0.0613` | `0.9756` | `0.56%` |
| `Standard_q4_0_KV` (live Group-64 4-bit) | `3.76×` | `13/24` (`54.2%`) | `-6` | — | `0.1587` | `0.9476` | `3.68%` |
| **`All36L_G64_int6_Fold81_HH5 + rANS`** | **`5.06×`** | **`21/24` (`87.5%`)** | **`+2 OVER FP16`** | `5.625 / 5.571` | `0.1179` | `0.9524` | `3.17%` |
| **`All36L_G64_int5_Fold81_HH10 + rANS`** | **`5.38×`** | **`21/24` (`87.5%`)** | **`+2 OVER FP16`** | `4.592 / 4.537` | **`0.0708`** | **`0.9716`** | **`0.61%`** |
| **`All36L_G64_int5_Fold81_HH5 + rANS`** | **`5.88×`** | **`21/24` (`87.5%`)** | **`+2 OVER FP16`** | `4.592 / 4.537` | `0.1161` | `0.9530` | `2.30%` |
| **`All36L_G64_int4_Fold81_HH5 + rANS`** | **`7.10×`** | **`18/24` (`75.0%`)** | **`+5 OVER q4_0` @ `1.89×` smaller** | `3.510 / 3.457` | `0.1388` | `0.9439` | `3.43%` |

### Transparent Accounting Disclosures
- **Static per-model $U_{\text{brain}}$ basis (`4.47 MB` FP16 total across all 36 layers):** The `(mu, Vt)` projection matrices are a one-time static model asset amortized across all sessions and context lengths (not per-context KV overhead), and are reported explicitly in every run's JSON (`static_ubrain_model_asset_mb`).
- **Exact per-layer `rANS` byte accounting:** Per-layer compressed sizes count the 4-token FP16 Attention Sink, Group-64 FP16 scales, `P=81` FP16 scaffolds, query-agnostic residual-error Heavy-Hitter (`HH5`/`HH10`) `uint16` indices/scales/residuals, **all 4 `rANS` frequency tables (`2,048 B/layer` for `K`, `V`, `HH_K`, `HH_V`)**, and `exact Shannon H_0 + 0.02 bps` per symbol; full 32-bit `rANS` bit-exact encode/decode round-trip (`np.array_equal == True`) is verified live on `32,768` sampled symbols across `L0, L12, L24` on every run.

---

## One-Command Reproduction (Apple Silicon / MLX, ~2 Minutes)

```bash
pip install -r benchmarks/requirements_kv_exp23.txt
python benchmarks/exp23_kv_compression_repro.py          # Full 7-arm matrix (~3 min)
python benchmarks/exp23_kv_compression_repro.py --quick  # FP16 + q8_0 + q4_0 + 5.88x + 7.10x (~2 min)
```

---

## Why It Works — The Five-Stage Demodulation Pipeline

1. **Global Attention Sink Pinning (`SINK_LEN = 4`):** First 4 tokens are kept uncompressed so attention mass normalization never drifts.
2. **Exact Native `Un-RoPE` (`getattr(model.args, "rope_theta", 1e6)`):** Strips the spinning RoPE positional carrier wave from Keys before compression and re-applies exact `Re-RoPE` on unfold. In **Exp 20**, stripping RoPE jumped `P=81` periodic scaffold variance explained by **`+19%` to `+26%`** across deep layers (`L12: 57.3% → 80.5%`, `L24: 50.0% → 75.8%`, `L35: 66.7% → 85.9%`).
3. **Blind Disjoint Per-Layer Eigen-Basis ($U_{\text{brain}}$) + Layer-Adaptive Budget:** A one-time 3-second SVD calibration on 1,024 tokens of unrelated prose projects each layer into its native eigen-coordinates. Early layers (`L0–L11`) pack `95%–99%` of unseen energy into 25% of eigen-channels (`K25/V30`), mid layers (`L12–L19`) use `K40/V45`, deep retrieval layers (`L20–L31`) receive `K60/V60`, and the exit flare (`L32–L35`) uses `K75/V75` at `int6`. Unlike time-axis DCT, eigen-channel compaction introduces **zero time-axis smearing** of aperiodic needle facts — and denoises the base model's own late-window attention magnet (`SAPPHIRE-KITE`), explaining why `5.88×` (`21/24`) beats live uncompressed `FP16` (`19/24`).
4. **Baseband Periodic Scaffold Stripping (`Fold P=81`) + Group-64 Scaling:** Subtracting the repeating `P=81` baseband scaffold lowers residual dynamic range so per-group (`group_size=64`) `int5`/`int4` quantization resolves faint aperiodic facts without a single outlier token stretching the scale across 8,180 tokens. In **Exp 21**, adding `Fold(P=81)` at identical `3.65×` footprint improved **all 4 metrics simultaneously** (recall `13/24 → 14/24`, `rANS` `K: 7.334 → 7.037 bps`, `V: 7.158 → 6.998 bps`, entropy `H: 0.2866 → 0.2843`).
5. **Query-Agnostic Residual-Error Heavy-Hitter (`HH5` / `HH10`) + Bit-Exact 32-bit `rANS`:** Top 5%–10% highest reconstruction-error tokens per layer (selected purely from prefill residual energy — zero query knowledge, zero attention-score H2O leakage) retain full-rank group-64 residuals, and all quantized integer streams are packed losslessly with 32-bit `rANS`.

---

## Honest Negative Results Logged Along the Way (Exp 17–21)
- **Exp 18A/B (Pure Time-Axis Block-DCT at 8K without `HH10`):** Scored `0/12` in-window facts because 256-token spectral blocks smear isolated 18-token Dirac-spike facts across background filler (`HH10` rescued entropy `-60%` to `5/12`). Moving primary compaction from time-axis DCT to **channel-axis $U_{\text{brain}}$** solved this completely (`21/24`).
- **Exp 19 (Raw Cross-Layer Delta `L_i - L_{i-1}`):** Subtracting adjacent layers in unaligned coordinates *increased* entropy (`5.761 → 6.437 bps`), proving layers sit in rotated bases and require eigen-basis alignment first.
- **Exp 21 (Global `axis=0` Scaling):** Computing a single `int8` scale across all 8,180 tokens allowed isolated spikes to crush needle dynamic range; switching to **Group-64 scaling** in Exp 22 eliminated the leak immediately.
