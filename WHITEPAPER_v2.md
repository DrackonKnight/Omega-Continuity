# Closed-Form Orthogonal Procrustes Alignment and Portable Neural KV Continuity on Consumer Hardware

**Author:** Kenneth Burns Lanham III (Omega Cipher Labs)  
**Date:** December 20, 2026  
**Repository:** `https://github.com/DrackonKnight/Omega-Continuity`  
**License:** MIT License  
**Hardware Tested:** Apple M4 MacBook Air (16 GB unified memory, MLX 0.32.2) · Consumer Laptop (Intel i5-11400H, 16 GB DDR4, NVIDIA RTX 3050 Ti 4 GB VRAM, Intel 670p QLC NVMe SSD)

---

## Abstract

We present a reproducible, strictly blind empirical evaluation of **zero-retraining, closed-form linear state transfer across heterogeneous Transformer families** (`Qwen2.5-3B-Instruct-4bit`, hidden dimension 2048 ↔ `Gemma-4-E4B-it-4bit`, hidden dimension 2560; distinct tokenizers and layer counts), alongside a portable C++17 **Neural KV Continuity** library (`Omega-Continuity`) for consumer 4 GB VRAM / 16 GB RAM workstations.

Using strictly disjoint anchor/validation/test splits, complete donor-model unloading prior to recipient loading, and zero subject tokens in recipient prompts, we establish four empirical results:

1. **Cross-Family World-Fact Transfer (`Qwen2.5-3B L31 → Gemma-4-E4B L33`):** Full-rank centered Orthogonal Procrustes fitted on 843 disjoint anchors achieves **65.7% Top-1 / 91.4% Top-5** (unscaled) and **54.3% Top-1 / 97.1% Top-5** (Frobenius-scaled, $s = 0.4233$) on 35 held-out blind prompts, against **0.0% Top-1 / 5.7% Top-5** blind baseline and **0.0% / 0.0%** shuffled-donor control (recipient self-swap ceiling: 97.1% / 100.0%).
2. **Cross-Family In-Context Working-Memory Transfer (`Gemma-4-E4B → Qwen2.5-3B`):** Aligning on 2,000 disjoint in-context reading anchors and introducing **2-Layer Causal-Blended Orthogonal Procrustes** (`L35 → L32` full replacement + `L36 → L33` residual blend $\beta = 0.35$, Frobenius-scaled $s = 3.271$) lifts strictly blind in-context accuracy on 30 novel items (LLM architecture specs, counterfactual overrides, and fictional secrets) to **43.3% Top-1 / 76.7% Top-5** (MRR 0.5694; **82.2%** of the recipient's 93.3% Top-5 self-swap ceiling) against **0.0% / 0.0%** on both blind and shuffled-donor controls. Strict Orthogonal Procrustes ($R^T R = I$) outperforms unconstrained closed-form Ridge regression (**26.7% / 70.0%** vs. **13.3% / 50.0%** single-layer).
3. **Single-Shot Seeded Multi-Token Generation (`Qwen2.5-3B L31 → Gemma-4-E4B L33`):** Injecting a single rotated vector at generation step 0 on a blind prompt yields exact multi-token autoregressive completions on **40.0% (4/10)** of held-out multi-word capitals (`Buenos Aires`, `Mexico City`, `Ulaanbaatar`, `Reykjavik`) vs. **0.0% (0/25)** shuffled-donor control.
4. **Honest Empirical Boundaries (Negative Results):** Direct 24-layer early/mid-layer KV-cache projection across different model families fails on zero-shot unseen lexical tokens (**0.0% Top-1 / 2.7% Top-5**, tied with shuffled control) while lifting calibrated novel bindings by **+15.6 pp Top-5** (35.6% vs. 20.0%). We also report negative results on KV Void Box error-feedback (KL 0.0104 vs. 0.0014 clean `Q8_0`), speculative NVMe expert prefetching on a saturated QLC SSD (9.08–9.84 vs. 11.17 tok/s reactive), and explain the prompt-priming flaw that led us to retract an earlier June 17, 2026 draft.

---

## 1. Motivation and Prior Art Context

Transferring internal representations between neural language models without gradient-based adapter training addresses two practical problems: (a) eliminating redundant context prefill during multi-model orchestration on memory-constrained edge hardware, and (b) probing whether distinct pretraining pipelines converge to linearly related late-layer concept geometries.

An initial June 17, 2026 prototype (`Toroidal-Resonance-Framework`, commit `81bee3e5`) attempted cross-model KV transfer from Qwen 1.5 1.8B to Gemma 4 E4B. On June 24, 2026 (commit `156ca821`), that draft was voluntarily retracted after auditing revealed prompt-priming contamination (the target model had natively processed the context string prior to layer injection), mismatched layer indices (`0..3` mapped to `5, 11, 17, 23`), raw token-index slicing across incompatible tokenizers, and an algebraic rounding bug (`T + (ceil(T) - T) == ceil(T)`).

Independent work from Stanford Hazy Research (*Plato's Key*, November 25, 2026) subsequently demonstrated that closed-form centered, Frobenius-scaled Orthogonal Procrustes alignment with functional-accuracy layer selection transfers factual residual-stream representations across 12 base LLMs (41% median accuracy vs. 55% self-swap ceiling, and 4.5% when layers are selected by geometric mKNN similarity). This v2 report replaces the retracted June draft with a strictly blind, uncontaminated replication and extends closed-form Orthogonal Procrustes in two directions: **2-layer causal-blended in-context transfer** and **portable C++17 KV continuity** for 4 GB VRAM consumer GPUs.

---

## 2. Mathematical Formulation

### 2.1 Centered, Frobenius-Scale-Matched Orthogonal Procrustes

Given $N$ paired anchor representations $Z_A \in \mathbb{R}^{N \times D_A}$ from donor model $A$ and $Z_B \in \mathbb{R}^{N \times D_B}$ from recipient model $B$, let $\mu_A = \frac{1}{N}\sum_{i=1}^N z_{A,i}$ and $\mu_B = \frac{1}{N}\sum_{i=1}^N z_{B,i}$ denote the anchor means, with centered matrices $\tilde{Z}_A = Z_A - \mathbf{1}\mu_A^T$ and $\tilde{Z}_B = Z_B - \mathbf{1}\mu_B^T$.

We compute the thin Singular Value Decomposition of the cross-covariance matrix $M = \tilde{Z}_B^T \tilde{Z}_A \in \mathbb{R}^{D_B \times D_A}$:

$$M = U \Sigma V^T, \qquad R = U V^T \in \mathbb{R}^{D_B \times D_A}$$

When $D_A = D_B$ and $\det(R) < 0$, the last column of $U$ is sign-flipped so $R \in SO(D)$. For rectangular transfers ($D_A \neq D_B$, e.g., $2048 \leftrightarrow 2560$), $R$ lies on the Stiefel manifold ($R^T R = I_{D_A}$ or $R R^T = I_{D_B}$), enforcing exact isometry on the active subspace.

To match layer normalization magnitudes across architectures, we compute the global Frobenius scale factor with a non-zero stability floor $\Omega = 0.03407281$:

$$s = \frac{\|\tilde{Z}_B\|_F}{\max(\|\tilde{Z}_A\|_F, \Omega)}, \qquad \hat{z}_B = \mu_B + s (z_A - \mu_A) R^T$$

### 2.2 Two-Layer Causal-Blended Residual Injection

Single-layer replacement at a deep recipient layer $L_B$ leaves all preceding layers $0 \dots L_B - 1$ conditioned solely on the generic blind prompt. Conversely, full replacement (`beta = 1.0`) at two consecutive layers $(L_B - 1, L_B)$ overwrites the attention/MLP disambiguation performed by layer $L_B$.

We introduce **2-Layer Causal-Blended Procrustes**:
1. At layer $L_B - 1$: full replacement $h_{L_B - 1} \leftarrow \hat{z}_{B, L_B - 1}$ from donor layer $L_A - 1$.
2. At layer $L_B$: residual blend $h_{L_B} \leftarrow (1 - \beta)\, h_{L_B}^{\text{native}} + \beta\, \hat{z}_{B, L_B}$ from donor layer $L_A$, with $\beta \in (0, 1)$ selected on a disjoint validation split (optimal $\beta = 0.35$).

This preserves layer $L_B$'s native token-prefix resolution while reinforcing the rotated semantic trajectory.

### 2.3 Portable C++17 KV Continuity Primitives (`src/01_portable_kv_continuity.hpp`, `src/02_portable_kv_continuity_ops.cpp`)

For same-family persistence and long-context eviction recovery on 4 GB VRAM systems, `Omega-Continuity` implements:
- **In-Place Fast Walsh-Hadamard Transform (`fwht_inplace`):** Replaces $O(d^2)$ dense matrix multiplication with an $O(d \log d)$ zero-allocation butterfly transform (benchmarked **16.6× faster**: `2.12 µs/call` vs. `35.27 µs/call`, `maxdiff = 4.77e-7` at $d=128$, 8 heads).
- **Delta-RoPE Key Re-Rotation (`rerotate_key_delta_f32`):** Re-rotates archived keys by exact $\Delta p = p_{\text{target}} - p_{\text{orig}}$ using cached `inv_freq` tables and `thread_local` scratch buffers.
- **Closed-Form Affine Procrustes Operator (`apply_procrustes_affine_f32`):** Zero-allocation C++17 implementation of Section 2.1 (`maxdiff = 4.77e-7`, warning-clean under `clang++ -std=c++17 -O2 -Wall -Wextra`).
- **Void Box Error-Feedback Default (`enable_voidbox = false`):** Disabled by default after KL-divergence ablation demonstrated key degradation (`KL = 0.0104` vs. `0.0014` clean `Q8_0`).

---

## 3. Strictly Blind Experimental Protocol

Every cross-family experiment in Section 4 enforces five anti-contamination invariants:
1. **Zero Subject Tokens in Recipient Prompt:** During evaluation, the recipient receives only a generic neutral question (e.g., `"What is the capital of the country?"` or `"Based on the note, what is the answer?"`). No entity, fact, or answer token appears in the recipient prompt.
2. **Zero Train/Val/Test Overlap:** Anchor sets, validation sets (used exclusively for layer-pair and $\beta$ selection), and held-out test sets are verified strictly disjoint (case-insensitive).
3. **Complete Memory Isolation:** The donor model is loaded, hidden states are extracted, and the donor model is deleted (`del`, `gc.collect()`, `mx.clear_cache()`) *before* the recipient model is loaded.
4. **Native Chat-Template Control:** Instruction-tuned models (`Gemma-4-E4B-it` with `enable_thinking=False`, `Qwen2.5-3B-Instruct`) use their native chat templates so native full-prompt accuracy is verified before testing transfer.
5. **Dual Negative Controls + Self-Swap Ceiling:** Every test reports (a) **Blind Baseline** (no injection), (b) **Shuffled-Donor Control** (injecting a mismatched test item's rotated donor vector), and (c) **Recipient Self-Swap Ceiling** (injecting the recipient's own native vector from the full prompt into the blind prompt).

---

## 4. Empirical Results

### 4.1 Experiment 1 — Cross-Family World-Fact Transfer & 2×2 Ablation
*Script: `benchmarks/blind_cross_family_procrustes.py` · Receipt: `benchmarks/blind_qwen25_to_gemma4_receipt_2026-12-20.json`*  
Donor: `Qwen2.5-3B-Instruct-4bit` (`L31`, 2048-D) → Recipient: `Gemma-4-E4B-it-4bit` (`L33`, 2560-D). Split: 843 train anchors, 15 val, 35 strictly held-out test facts.

| Arm / Variant (35 held-out blind test facts) | Top-1 | Top-5 | Scale $s$ |
|---|---:|---:|---:|
| Blind Baseline (no injection) | `0.0%` | `5.7%` | — |
| Shuffled-Donor Control | `0.0%` | `0.0%` | — |
| Full-Rank Uncentered + Unscaled | `60.0%` | `94.3%` | `1.0000` |
| **Full-Rank Centered + Unscaled** | **`65.7%`** (`23/35`) | `91.4%` | `1.0000` |
| **Full-Rank Centered + Frobenius-Scaled** | `54.3%` | **`97.1%`** (`34/35`) | `0.4233` |
| Full-Rank Uncentered + Scaled | `54.3%` | `88.6%` | `0.8046` |
| PCA-256 Centered + Scaled | `45.7%` | `82.9%` | `0.4166` |
| Gemma Self-Swap Ceiling (`L33`) | `97.1%` | `100.0%` | — |

Compressing to 256 principal components retains `76.2%` of uncentered full-rank Top-1 (`45.7 / 60.0`), closely matching Stanford's reported 74% retention at 256 PCs.

### 4.2 Experiment 2 — Single-Shot Seeded Multi-Token Autoregressive Generation
*Script: `benchmarks/blind_multitoken_late_layer_gen.py` · Receipt: `benchmarks/blind_multitoken_late_layer_gen_results.json`*  
Donor: `Qwen2.5-3B` (`L31`) → Recipient: `Gemma-4-E4B` (`L33`), 819 disjoint anchors, 25 held-out multi-word facts. One rotated vector is injected at step 0; Gemma then autoregressively generates up to 8 tokens freely.

| Arm (`25` held-out multi-word facts) | Full Match | Partial Match |
|---|---:|---:|
| Blind Baseline (no injection) | `8.0%` (`2/25`) | `8.0%` (`2/25`) |
| Shuffled-Donor Control | `0.0%` (`0/25`) | `0.0%` (`0/25`) |
| **Qwen `L31` → Gemma `L33` (Step-0 Seed Only)** | **`16.0%`** (`4/25`) · **`40.0%` (`4/10`) on Capitals** | `20.0%` (`5/25`) |
| Gemma Self-Swap Ceiling (`L33`) | `80.0%` (`20/25`) | `84.0%` (`21/25`) |

Exact blind multi-token completions generated from a single rotated step-0 vector: `"Buenos Aires"`, `"Mexico City"`, `"Ulaanbaatar"`, and `"Reykjavik"`.

### 4.3 Experiment 3 — In-Context Working-Memory Transfer & 2-Layer Causal Blend
*Script: `benchmarks/blind_incontext_2000_boost.py` · Receipt: `benchmarks/blind_incontext_2000_boost_results.json`*  
To separate pretrained factual pointers from active in-context working memory, we evaluate 30 novel items whose bindings do not exist in pretraining (10 LLM architecture specs, 10 upside-down counterfactuals such as *"Python runs inside Excel"* and *"sharks fly through Clouds"*, and 10 fictional mission secrets). Donor: `Gemma-4-E4B` (93.3% native) → Recipient: `Qwen2.5-3B` (63.3% native). Split: 2,000 disjoint in-context reading anchors, 15 disjoint val, 30 held-out test.

| Arm (`30` held-out novel in-context items) | Config (selected on `VAL_15`) | Top-1 | Top-5 | MRR |
|---|---|---:|---:|---:|
| Arm 1: Blind Baseline | No injection | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0000` |
| Arm 2a / 2b: Shuffled-Donor (1L & 2L) | `shift=7` | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0000` |
| Arm 3: 1-Layer Scaled Procrustes | `L36 → L33`, $s = 3.271$ | `26.7%` (`8/30`) | `70.0%` (`21/30`) | `0.4694` |
| Arm 4: 1-Layer Closed-Form Ridge | `L36 → L33`, $\lambda = 0.05$ | `13.3%` (`4/30`) | `50.0%` (`15/30`) | `0.2944` |
| **Arm 5: 2-Layer Causal-Blended Procrustes** | **`L35→L32` + `0.35 × L36→L33`** | **`43.3%`** (`13/30`) | **`76.7%`** (`23/30`) | **`0.5694`** |
| Arm 5b: 3-Layer Causal-Blended Procrustes | `L35..37 → L32..34`, $\beta=0.35$ | `36.7%` (`11/30`) | `76.7%` (`23/30`) | `0.5300` |
| Arm 6: Qwen Self-Swap Ceiling | Native Qwen `L33` | `63.3%` (`19/30`) | `93.3%` (`28/30`) | `0.7528` |

Category breakdown for **Arm 5 (2-Layer Causal-Blended Procrustes)**:
- **LLM Architecture (10):** `40.0%` Top-1 / **`90.0%` Top-5** (`Metal`, `Softmax`, `Tensor`, `Direct` Top-1)
- **Upside-Down Counterfactuals (10):** `30.0%` Top-1 / **`70.0%` Top-5** (`Excel`, `Carbon`, `Clouds` Top-1)
- **Fictional Mission Secrets (10):** **`60.0%` Top-1** / **`70.0%` Top-5** (`Horizon`, `Panther`, `Emerald`, `Saturn`, `Titanium`, `Violin` Top-1)

Two key findings emerge:
1. **Isometry beats unconstrained Ridge when $N < D$:** With $N = 2000 < D_{\text{Gemma}} = 2560$, Ridge overfits the anchor span and distorts angles (`13.3% / 50.0%`), whereas strict Orthogonal Procrustes ($R^T R = I$) generalizes cleanly (`26.7% / 70.0%` single-layer, `43.3% / 76.7%` 2-layer).
2. **Frobenius scaling is essential when norms diverge:** `Qwen L33` exhibits a $3.27\times$ larger residual norm than `Gemma L36`; unscaled transfer drops to `6.7% / 23.3%` vs. `26.7% / 70.0%` scaled.

### 4.4 Experiment 4 — Honest Negative Result: Direct 24-Layer Cross-Family KV Projection
*Script: `benchmarks/blind_multitoken_kv_fullvocab.py` · Receipt: `benchmarks/blind_multitoken_kv_fullvocab_results.json`*  
Projecting Qwen2.5-3B multi-token residuals directly into all 24 Gemma-4-E4B KV layers (20 sliding $2\times256$ + 4 global $2\times512$, fitted on 500 passages / 7,000 aligned tokens spanning 3,200 shared words):

| Suite (`Qwen2.5-3B → Gemma-4-E4B`, 24 KV layers) | Shuffled Control | Projected KV | Gemma Self-KV Ceiling |
|---|---:|---:|---:|
| Suite A: Zero-Shot Unseen Words (75 blind queries) | `0.0%` T1 / `2.7%` T5 | **`0.0%` T1 / `2.7%` T5** | `80.0%` T1 / `81.3%` T5 |
| Suite B: Novel Bindings of Calibrated Words (45 blind queries) | `6.7%` T1 / `20.0%` T5 | `6.7%` T1 / **`35.6%` T5** (+15.6 pp) | `71.1%` T1 / `80.0%` T5 |

**Interpretation:** Early/mid-layer KV caches encode model-specific tokenizer embeddings and induction-head copy circuits rather than the late-layer shared semantic manifold. Consequently, **same-family persistence** should operate on native KV caches (Section 5), while **cross-family transfer** should operate on late residual layers (`L35–L36 → L32–L33`).

---

## 5. Same-Family 4 GB VRAM KV Continuity & Consumer Hardware Receipts

On a consumer **NVIDIA RTX 3050 Ti 4 GB VRAM / 16 GB RAM / Intel 670p QLC NVMe** workstation running `Qwen4-35B-A3B`:
- **MFlashKV 128K Context (`93,061` active tokens, 11.3× larger than the 65 MiB GPU Hot-KV Bank):** `21.12–21.38 tok/s` sustained decode at `3,320.0 MiB` peak VRAM (needle, code, JSON, no-loop gates PASS).
- **Intra-Engine Eviction Compaction & Reload (`src/02_portable_kv_continuity_ops.cpp`):** `759 → 256` token compaction with zero-text-reinjection nonce recall (`COBALT-FENRIR-4192`) at `28.57 tok/s` (`3,134 MiB` VRAM).
- **Live Single-GPU Model Switching (`03_portable_slot_persistence.py`):** Atomic slot save/restore retaining warm prefix (`cache_n = 60`, `215.25 MB`, `24.88 tok/s`).
- **Rejected Paths (Verified Negative Results):**
  - Speculative lookahead expert prefetching (1-hop LES and 2/3-hop HC-aware cascading): despite `98.91% / 92.92% / 87.31%` prediction precision, speculative reads saturated the Intel 670p QLC SSD (`113.7k` vs. `89.3k` IOs) and trailed reactive hot-expert caching (`9.08–9.84` vs. `11.17 tok/s`).
  - Causal Void Box error-feedback on Keys: degraded key KL divergence (`0.0104` vs. `0.0014` clean `Q8_0`); default set to `enable_voidbox = false`.

---

## 6. Limitations & Scope

1. **Late-Layer Readout Scope:** In Experiment 3, `Gemma L35–L36` and `Qwen L32–L33` sit near the output-concept space. While Experiment 3 proves that non-pretrained in-context bindings (counterfactuals and fictional secrets) transfer cleanly (`76.7%` Top-5, `0.0%` controls), passing plain text remains 100% lossless for single-word message passing; latent transfer is most relevant for continuous multi-dimensional state, dark-memory probing, and intra-family KV persistence.
2. **Anchor Scaling:** Cross-family accuracy scales with anchor coverage relative to hidden dimension ($500 \to 2000$ anchors jumped in-context Top-5 from `30.0%` to `70.0%` single-layer and `76.7%` 2-layer).
3. **Model Scale:** All MLX cross-family experiments used 4-bit quantized 3B–4B consumer models (`Qwen2.5-3B-Instruct-4bit`, `Gemma-4-E4B-it-4bit`).

---

## 7. Reproduction

```bash
# C++17 portable KV continuity + Procrustes library
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
python3 -m py_compile src/03_portable_slot_persistence.py

# Strictly blind cross-family benchmarks (Apple Silicon, MLX >= 0.32, mlx-lm >= 0.31)
python3 benchmarks/blind_cross_family_procrustes.py
python3 benchmarks/blind_multitoken_late_layer_gen.py
python3 benchmarks/blind_incontext_2000_boost.py
python3 benchmarks/blind_multitoken_kv_fullvocab.py
```

---

## 8. References & Acknowledgments

We gratefully acknowledge the researchers, open-source maintainers, and model teams whose prior work and tooling made this empirical study possible:

1. **Stanford Hazy Research — *Plato's Key* (November 25, 2026):** Vivien Cheng, Jerry Liu, Morris Yau, and Christopher Ré, for independently demonstrating closed-form centered, Frobenius-scale-matched Orthogonal Procrustes transfer across 12 base LLMs and establishing functional-accuracy layer selection over geometric mKNN similarity.
2. **Orthogonal Procrustes Problem:** Peter H. Schönemann (1966), *"A generalized solution of the orthogonal Procrustes problem,"* *Psychometrika*, 31(1), 1–10.
3. **Rotary Position Embeddings (RoPE):** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu (2021), *"RoFormer: Enhanced Transformer with Rotary Position Embedding,"* arXiv:2104.09864.
4. **Inference Runtime (`llama.cpp`):** Georgi Gerganov and the `ggml-org/llama.cpp` contributors, whose upstream C++/CUDA inference engine (`b13435`), GGUF quantization formats, and MoE offloading primitives underpin our 4 GB VRAM consumer-hardware KV continuity benchmarks.
5. **Apple Silicon ML Framework (`MLX` & `mlx-lm`):** Awni Hannun and the Apple MLX / `mlx-lm` contributors, alongside the **mlx-community** maintainers for publishing the 4-bit MLX model conversions (`mlx-community/Qwen2.5-3B-Instruct-4bit`, `mlx-community/gemma-4-e4b-it-4bit`).
6. **Open-Weights Model Families:** The **Alibaba Qwen Team** (`Qwen2.5-3B-Instruct`, `Qwen4-35B-A3B`) and the **Google DeepMind Gemma Team** (`Gemma-4-E4B-it`).
7. **Information-Theoretic Eviction Weighting:** Claude E. Shannon (1948) and Melvin M. Vopson (2019–2023), whose information-entropy formulations inspired the surprise-weighted KV compaction score ($1/\sqrt{\text{freq}}$) in Layer B.
8. **AI Model Research & Engineering Collaborators (April–December 2026):** We acknowledge the frontier and local AI models that contributed across mathematical derivation, C++/Python implementation, auditing, and experimental verification throughout this research program: **Google Gemini** (including Gemini Neon, Pro, and Flash), **Anthropic Claude** (Opus and Sonnet), **DeepSeek** (V3/V4/R1), **xAI Grok**, and local open-weights **Alibaba Qwen** and **Google Gemma** models.

*Authored by Kenneth Burns Lanham III (Omega Cipher Labs). Released under the MIT License.*
