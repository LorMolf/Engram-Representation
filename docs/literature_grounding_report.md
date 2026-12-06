# Literature Grounding Report: N-Gram Representations, Standard Evaluation Paradigms, and H-Net–Guided Table Optimization

> **Verification Status (2026-12-06):** Finalized and cross-checked directly against the **arXiv API** (`literature-search-arxiv`, 79 verified records) and **OpenAlex API** (`literature-search-openalex`, 16 verified peer-reviewed records).
>
> **Companion Files in Workspace:**
> - [data_and_baselines_spec.md](data_and_baselines_spec.md) — Verified HuggingFace dataset IDs, open-weight checkpoints, official GitHub baseline repos, `lm-eval` commands, and RAM/bandwidth profiling metrics.
> - [references.bib](references.bib) — 95 machine-verified BibTeX entries generated directly from arXiv and OpenAlex metadata.

---

## Locked-In Research Direction (Plain English)

1. **Both granularities:** Evaluate and optimize $n$-gram lookup tables at **both token-level and byte-level**.
2. **Both efficiency axes:** Optimize **both table RAM (rows, width, bits)** and **lookup bandwidth (how often the table is fetched per unit of text)**.
3. **Data & baselines first:** Lock in a **100% off-the-shelf, zero-custom-benchmark** data suite first, then benchmark **all closest baselines** (retrofitting methods, 2026 table compressors, gate-aware quantizers, and non-learned controls).
4. **Upgrade existing open-weight models:** Demonstrate real gains on **existing open-weight models** — both *adding* compact/boundary-gated memory to models without it (**OLMo-2 / Bolmo**, **OLMoE**, **Qwen3**, **H-Net**) and *compressing/thinning* massive native production tables (**Qwen4-35B-A3B**'s 20.5B Layer-2 table and **Meta BLT-1B/7B**'s 3B+ byte hash table).

---

## 1. The 30-Year NLP Lineage of $N$-Gram Tables (Standard NLP, Not a 2026 Invention)

Framing $n$-gram lookup tables as a 2026 Qwen or DeepSeek invention is historically inaccurate. Nearly every primitive—pruning, hashing, quantization, and constant-time RAM lookup—comes from 30 years of standard NLP.

### Four Eras of $N$-Gram Tables

| Era | Verified Milestone Papers | Core Contribution |
| :--- | :--- | :--- |
| **Era 1: Classical $N$-Gram LMs & Compact Tables (1996–2011)** | Seymore & Rosenfeld (ICSLP 1996); Stolcke (1998; `cs/0006025`); Moore & Quirk (EMNLP 2009); Brants et al. (2007); Church et al. (2007); Talbot & Osborne (2007); Talbot & Brants (ACL 2008); Weinberger et al. (ICML 2009, *Feature Hashing*); Guthrie & Hepple (EMNLP 2010); Pauls & Klein (ACL 2011, *BerkeleyLM*); Heafield (WMT 2011, *KenLM*) | Solved entropy/significance pruning (shrinking LMs to 26% at zero loss), Bloom/minimal-perfect hashing without storing raw strings, signed feature hashing, 23-bit lossless tries, and $O(1)$ CPU-RAM retrieval at web scale. |
| **Era 2: Neural $N$-Gram Embeddings & Multi-Hash Pools (2012–2021)** | Word2Vec Phrases (Mikolov et al., NeurIPS 2013); Charagram (Wieting et al., EMNLP 2016); **fastText** (Bojanowski et al., TACL 2017 `1607.04606`; Joulin et al., EACL 2017 `1607.01759`); **FastText.zip** (Joulin et al., `1612.03651`); **Hash Embeddings** (Svenstrup et al., NeurIPS 2017 `1709.03933`); **byteSteady** (Zhang et al., `2106.13302`, hashed byte $n$-gram embeddings); CANINE (TACL 2022); tokenizer absorption (WordPiece, BPE, Unigram, SuperBPE COLM 2025 `2503.13423`) | Hashed character, byte, and word $n$-grams into $2\text{M}$–$10\text{M}$ neural buckets via FNV-1a; compressed hashed tables 10×–100× via PQ + pruning; invented **multi-hash shared pools** (direct precursor to multi-head hashing in BLT & Engram). |
| **Era 3: Lookup & $N$-Gram Memory Inside Transformers (2019–2025)** | Product Key Memory (Lample et al., NeurIPS 2019 `1907.05242`); kNN-LM (Khandelwal et al., ICLR 2020 `1911.00172`); RETRO (Borgeaud et al., ICML 2022 `2112.04426`); **N-Grammer** (Roy et al., `2207.06366` — *arXiv preprint, not ICLR 2022*); Infini-gram (Liu et al., COLM 2024 `2401.17377`); UltraMem (Huang et al., ICLR 2025 `2411.12364`); Memory Layers at Scale (Berges et al., ICML 2025 `2412.09764`); **BLT** (Pagnoni et al., ACL 2025 `2412.09871`); **Over-Encoding** (Huang et al., ICML 2025 `2501.16975`); **SCONE** (Yu et al., NeurIPS 2025 `2502.01637`) | Embedded hashed $n$-gram tables directly inside Transformers (N-Grammer latent bigrams, BLT rolling byte $n$-gram hashes, Over-Encoding log-linear input-vocab scaling law), and demonstrated **host-RAM offloaded $n$-gram tables** in SCONE nearly a year before DeepSeek Engram. |
| **Era 4: Production Wave, Audits & Qwen Attribution (May 2025–Dec 2026)** | Gemma 3n PLE (May 2025) → **DeepSeek Engram** (`2601.07372`) & **STEM** (`2601.10639`) → **DeepSeek-V4.1-Flash** (196B Engram) → Compression & Routing wave (**X-GRAM** `2604.21724`, **TN-gram** `2606.08347`, **TF-Engram** `2607.07388`, **PolyHash-Engram** `2607.29065`, **MoME** `2609.15126`, **FactorEngram** `2609.35578`, **2-bit CP** `2610.21810`, **4-bit N-gram** `2610.31646`, **GateRQ** `2610.35985`, **Chorus** `2611.23386`) → Mechanistic audits (**Memory Is Not Always Needed** `2608.23982`, **EngramEdit** `2610.10533`, **Writability** `2610.21553`, **Atoms, Not Knowledge** `2610.25317`) → **Qwen3.8-Flash-Next** (Aug 2026, 51.2B table) & **Qwen4-35B-A3B** (Dec 4, 2026, 20.5B Layer-2 table) | DeepSeek explicitly framed Engram as *"modernizing classic $N$-gram embeddings"*, contributing MoE-vs-memory U-shaped scaling laws, context gating, and <3% overhead async DRAM prefetching. Qwen had **no** $n$-gram tables in Qwen2.5–3.5 and adopted Layer-2 offloaded $n$-gram tables in Aug–Dec 2026. |

**What is genuinely new in 2025–2026 (vs. 1996–2024):** Not the $n$-gram lookup table itself, but (1) scaling laws proving static lookup memory complements MoE compute, (2) context-aware gating + early-layer injection inside frontier backbones, and (3) deterministic async CPU-DRAM/CXL prefetching (`2601.07372`, `2603.10087`) overlapped with GPU Transformer execution.

---

## 2. Grounding Representation Evaluation: Three Established Templates (Replacing DSRI)

Instead of inventing a custom composite index ("DSRI"), our analysis uses **three established, reviewer-accepted evaluation templates** from ICML/ICLR/ACL/EMNLP, plotting simple curves across normalized depth ($l/L$) and always pairing representation probes with downstream transfer.

### Template 1: Layer-by-Layer Semantic vs. Surface Probing (with Baseline Controls)
- **Lineage:** *Layer by Layer* (Skean et al., ICML 2025 Oral `2502.02013` — middle layers beat final layers by 2%–16% on 32 MTEB tasks), *BERT Rediscovers the Classical NLP Pipeline* (Tenney et al., ACL 2019 `1905.05950`), *Probing Classifiers* checklist (Belinkov, CL 2022): selectivity/control tasks (Hewitt & Liang, EMNLP 2019 `1909.03368`), MDL codelength (Voita & Titov, EMNLP 2020 `2003.12298`), and **conditional $\mathcal{V}$-information gain over Layer 0** (Hewitt et al., EMNLP 2021; Ethayarajh et al., ICML 2022).
- **Critical late-2026 motivation:**
  - **Atoms, Not Knowledge** (Gao et al., Oct 2026 `2610.25317`) & **Writability and the Pathway** (`2610.21553`) audit production Qwen3.8-Flash-Next-FP8 (320M rows) and DeepSeek-V4.1-Flash, showing addressed-memory writes behave as *"independently retrievable, precisely addressable, reversible **atoms**, not composable into reasoning"* (2-hop = 26% vs. 25% chance).
  - **Beyond Token Scale: Chunk-Level SAEs** (Wang et al., Sep 2026 `2609.35521`) shows token-level objectives waste sparse capacity on lexical/formatting details while **chunk-level representations** cleanly isolate high-level semantic features.
  - **Alignment without Transfer** (von Rad, Stenetorp & Lu, Nov 2026 `2611.27491`) proves on 39 controlled 1B models that tokenizer effects on representation alignment show up **in early-to-mid layers** (missed by output-layer-only checks), AND that **alignment can rise without downstream transfer improving** — proving why representation probes must ALWAYS be paired with downstream transfer!
- **Off-the-shelf stress tests:** **WiC** (polysemy — also targeted by **MoME** `2609.15126`), **PAWS** (word-order traps), **NevIR** (negation), **Sentence Smith** (EMNLP 2025 `2502.14734`), **MAGPIE & ID10M** (idiomatic vs. literal MWEs, Miletić & Schulte im Walde TACL 2024), **EvalRank** on **SimLex-999**, and **Skean's MTEB / MTEB-Lite**.

### Template 2: Unsupervised Depth Geometry & Auditing DeepSeek's "Effective Depth" Claim
- **Lineage:** Intrinsic Dimension expansion–compression (Valeriani et al., NeurIPS 2023) and **GRIDE high-dimensional abstraction phase** (Cheng et al., ICLR 2025 `2405.15471`), paired with **local mutual-$k$NN** (*Platonic Representation Hypothesis*, Huh et al., ICML 2024 `2405.07987`; *Global Divergence, Local Convergence*, Ben-Artzy & Schwartz, `2609.08692`), **Orthogonal Procrustes** (Ding et al., NeurIPS 2021; Williams et al., NeurIPS 2021), and whitened causal inner-product geometry (Park et al., ICML 2024 `2311.03658`; ICLR 2025 Oral `2406.01506`).
- **Direct scientific hook:** DeepSeek Engram's headline claim (*"Layer 5 of Engram ≈ Layer 12 of MoE"*) rests solely on LogitLens + global linear CKA, which is known to be dominated by top principal directions and outliers (Ethayarajh EMNLP 2019 `1909.00512`; Ding 2021; Davari ICLR 2023; Ben-Artzy & Schwartz 2026). Testing **GRIDE abstraction onset + Procrustes + local mutual-$k$NN** directly audits whether Engram and H-Net truly accelerate semantic abstraction.

### Template 3: Inner Lexicon, Detokenization & Byte-vs-Token Perturbation Audits
- **Lineage:** *From Tokens to Words* (Kaplan et al., ICLR 2025 `2410.05864`), *Token Erasure* (Feucht et al., EMNLP 2024 `2406.20086`), *TokSuite* (Altıntaş et al., ICML 2026 `2512.20757`), *No Single Tokenizer Feature* (Lopardo et al., Findings EMNLP 2026 `2610.21679`), *Tokenizer Myths* (Schaeffer & Koyejo, Nov 2026 `2611.04215`), *Tokenization Is More Than Compression* (Schmidt et al., EMNLP 2024), *Beyond Text Compression* (Lotz et al., ACL 2025 — controlled 350M–1B models predict large-scale trends), *MoTo* (Altıntaş & Raffel, NeurIPS 2026 `2611.11027`), *CUTE* (Edman et al., EMNLP 2024), and *Noisy HellaSwag* (BLT / H-Net).
- **Critical late-2026 byte-level insights:**
  - **What Tokens are Learned when Tokenization is Optimized Jointly with LM?** (Vemula & Krishnamurthy, Aug 2026 `2608.17325`) compares H-Net vs. fixed tokenizers across **18 languages**, showing H-Nets prioritize byte efficiency and produce longer chunks with **very low overlap** with standard BPE subwords.
  - **Toppling the Hierarchy in Byte-level LM** (Edman & Fraser, Aug 2026 `2609.00463`) shows hierarchical byte downsampling trades off fine-grained character manipulation vs. pure byte attention.
  - **One Byte, One Token** (Zhang et al., Nov 2026 `2611.13607`) byteifies Qwen3.8-27B directly (no patching/encoder): it surges on **CUTE (75.2 → 84.0)**, yet **loses static lookup knowledge** (e.g., Chinese pronunciation/stroke count) and suffers 4×–6.5× throughput drop — **exposing the exact complementary role of a chunk-gated byte $n$-gram memory table!**

---

## 3. Grounding & Refining Your Method: H-Net–Guided $N$-Gram Table Optimization

### Critical Design Discovery from Late-2026 arXiv (`GateRQ`, `Memory Is Not Always Needed`, `MoME`, `DFM`)

Our direct arXiv sweep surfaced **four brand-new late-2026 papers** that sharpen our method design decisively:

1. **`GateRQ` — *"Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs"* (Chen, Li et al., Oct 2026, `arXiv:2610.35985`):**
   - Removing Engram from DeepSeek-V4.1-Flash costs **36.8 PopQA points**.
   - **MAJOR DESIGN CORRECTION:** Giving more precision/width to **frequently accessed** $n$-grams (the classic Baevski & Auli / RecSys / X-GRAM intuition!) **BACKFIRES** — performing *worse than random*! Why? Because the context gate $\alpha_t$ is **small for frequent $n$-grams** (the dense Transformer already knows them) and **LARGE for rare long-tail entity $n$-grams**!
   - GateRQ stores each row as a ladder of 1-bit residual codes, keeps Level 1 in GPU RAM to compute $\alpha_t$, and fetches deeper bits only for high-gate lookups — cutting GPU table RAM by **7.8×**, lifting vLLM throughput **11%–31% over FP8**, and losing only **0.2 PopQA points at 2.10 bits/lookup**.
   - **Massive strategic win for your H-Net idea:** Unlike frequency-based allocation (which points in the *wrong* direction!), **H-Net's learned boundary probability $p_t$ fires on high-surprisal, low-predictability semantic transitions and rare entities** — naturally aligning with **high-gate conditional memory lookups**!
2. **`Memory Is Not Always Needed` (Bi et al., Aug 2026, `arXiv:2608.23982`):**
   - Proves always-on conditional memory introduces distracting shortcuts on reasoning tasks, and shows **selective routing** beats both always-on lookup and activation-rate-matched random routing. Directly validates our boundary-gated lookup principle!
3. **`MoME` — *"Mixture-of-Memory Embeddings"* (Li, Sigal & Liao, Sep 2026, `arXiv:2609.15126`):**
   - Solves surface polysemy (*python* language vs. animal) by keeping $M$ slots per token selected via a hidden-state gate. Essential baseline for WiC/polysemy tests.
4. **`Deep Fusion Memory (DFM)` (Wei, Lin et al., Oct 2026, `arXiv:2610.25100`):**
   - Closest chunk-level memory neighbor: predicts a shared chunk-level memory vector via a causal predictor trained from offline retrieval, fused via gated cross-attention on frozen Qwen3-4B/8B and Mistral-7B. Distinct from our focus (hashed $n$-gram lookup tables + H-Net learned dynamic boundaries), so must be cited and contrasted cleanly.

### Novelty Verdict (Re-Verified on arXiv through Dec 2026)
**Still genuine white space.** Across all 2025–2026 arXiv papers:
- RAM compressors (**X-GRAM**, **TN-gram**, **FactorEngram**, **Chorus**, **4-bit N-gram**, **2-bit CP**, **GateRQ**) still trigger lookups on **every single token or byte** (GateRQ reduces *bits per lookup* via 1-bit residual ladders, not *which sequence positions/chunks* trigger lookups, and requires every-token Level-1 fetches).
- Dynamic chunkers (**H-Net**, **FLEXITOKENS**, **SOMBRERO**, **ConceptMoE**, **Multi-Ratio ConceptMoE**, **Bolmo**, **When Tokenizers Fail** `2608.27658`) do not optimize or index $n$-gram lookup tables (and **BLT** keeps its 3B+ byte $n$-gram hash table strictly decoupled, firing 6 lookups on *every single byte* before patching).
- **No paper** uses **H-Net dynamic chunking** to jointly cut **lookup frequency/bandwidth ($R\times$)** and **table RAM / embedding dimension**, tested across both token-level and byte-level open-weight models!

### Refined Candidate Mechanisms (Incorporating the `GateRQ` Insight!)

1. **Mechanism 1 (Core): H-Net Boundary-Gated Lookup**
   - Place a lightweight H-Net / ConceptMoE boundary router early (Layer 0–1) and fire $n$-gram lookups **only at high-surprisal chunk boundaries** ($b_t = 1$, i.e. $1/R$ of positions), smoothing/upsampling retrieved memory across the chunk.
   - **Saves BOTH Bandwidth & RAM:** Cuts DRAM/PCIe lookup count by **$R\times$** AND stops redundant intra-word / predictable-interior $n$-grams from polluting hash buckets (allowing a smaller table at equal loss/PopQA).
   - **Preserves async prefetching:** Placing the router at Layer 0–1 and the memory table at Layer 2–6 gives a multi-layer async prefetch window once $b_t$ is decided.
2. **Mechanism 2 (Corrected by `GateRQ`!): Surprisal/Boundary-Conditioned Width & Precision (NOT Frequency-Based!)**
   - Instead of giving larger dimension to *frequent* tokens (which GateRQ proved backfires!), allocate full embedding width / residual precision to **high-boundary-probability / high-surprisal chunks** (rare entities, semantic shifts) and narrow width / skipped lookup to low-surprisal predictable spans.
   - **Compounds multiplicatively with 4-bit / GateRQ:** Combining $R\times$ fewer boundary lookups with 2–4 bit residual quantization yields up to **$4R\times$–$8R\times$ total bandwidth reduction** plus large RAM cuts!
3. **Mechanism 3 (Byte-Level Unlock): Variable-Length Chunk-Span Keying**
   - Hash the exact byte/token span of each learned H-Net chunk (and chunk bigram) via rolling polynomial byte hashing (cf. *PolyHash-Engram* `2607.29065`), collapsing BLT's 6 fixed byte hash tables ($n \in \{3..8\}$, 3B+ params) into 1–2 semantically aligned chunk tables — and restoring the static lookup knowledge lost by pure byteification (`One Byte, One Token` `2611.13607`).
   - *Mandatory training guardrail:* Freeze or warm-start the boundary router (2-stage schedule, as in Bolmo / BLT) to prevent moving boundaries from churning hash buckets during training.

---

## 4. Four-Track Experimental Plan (Upgrading Existing Open-Weight Models)

Full checkpoints, repos, HuggingFace dataset IDs, and profiling formulas are in [data_and_baselines_spec.md](data_and_baselines_spec.md):

1. **Track 1 — Compress & Thin Native Token Table (`Qwen/Qwen4-35B-A3B`):** Directly optimize Qwen4's native 20.5B Layer-2 table (`160M × 128`, 16 lookups/tok) for RAM + lookup bandwidth vs. 4-bit Lloyd-Max (`lowbit-ngram`), 2-bit CP, **GateRQ**, ALBERT SVD, Adaptive width, and Fixed-stride / Circular-shifted skipping.
2. **Track 2 — Compress & Thin Native Byte Table (`facebook/blt-1b`, `blt-7b`):** Byte-level twin of Track 1 — compress BLT's oversized 3B+ byte hash table (3× larger than the 1B backbone, 6 lookups/byte!) and shift from every-byte to patch/H-Net boundary lookup vs. SpaceByte, Fixed-stride $1/R$, Circular-shifted control, and 4-bit/GateRQ.
3. **Track 3 — Retrofit Token-Level Open Models (`allenai/OLMo-2-0425-1B`, `allenai/OLMoE-1B-7B-0924`, `Qwen/Qwen3-0.6B/4B`):** Attach H-Net/ConceptMoE boundary-gated $n$-gram memory vs. Incremental N-gram (50× dual LR), Engram Adapter (`2608.29327`), TF-Engram (`2607.07388`), MoME (`2609.15126`), Chorus & FactorEngram (`dualverse-ai/chorus`), X-GRAM (`Longyichen/X-gram`), PolyHash-Engram, and classical controls.
4. **Track 4 — Retrofit Byte-Level Models & Direct Token-vs-Byte Twin (`allenai/Bolmo-1B` paired with `OLMo-2-1B` + `cartesia-ai/hnet_{1stage,2stage}_L`):** Upgrade pretrained byte/H-Net models with chunk-boundary & chunk-span $n$-gram memory on the exact same byte stream as `OLMo-2-1B`, testing whether compact chunk-gated byte memory recovers lookup knowledge without hurting CUTE/Noisy HellaSwag!

---

## Appendix: Verified Primary Literature URLs (arXiv & OpenAlex)

All records below were retrieved and verified directly via `literature-search-arxiv` and `literature-search-openalex` (full BibTeX in [references.bib](references.bib)):

- **Conditional Memory, Engram & 2026 Table Optimization (arXiv):**
  - DeepSeek Engram (`2601.07372`): https://arxiv.org/abs/2601.07372
  - STEM (`2601.10639`): https://arxiv.org/abs/2601.10639
  - Engram-Nine (`2601.16531`): https://arxiv.org/abs/2601.16531
  - CXL-Engram (`2603.10087`): https://arxiv.org/abs/2603.10087
  - X-GRAM (`2604.21724`): https://arxiv.org/abs/2604.21724
  - Memory Grafting (`2605.20948`): https://arxiv.org/abs/2605.20948
  - Lngram v1 (`2605.24869`): https://arxiv.org/abs/2605.24869
  - TN-gram (`2606.08347`): https://arxiv.org/abs/2606.08347
  - TF-Engram (`2607.07388`): https://arxiv.org/abs/2607.07388
  - Sequential Engram Editing (`2607.24805`): https://arxiv.org/abs/2607.24805
  - PolyHash-Engram (`2607.29065`): https://arxiv.org/abs/2607.29065
  - Memory Is Not Always Needed (`2608.23982`): https://arxiv.org/abs/2608.23982
  - When to Adapt (`2608.29327`): https://arxiv.org/abs/2608.29327
  - Lngram v2 (`2609.03426`): https://arxiv.org/abs/2609.03426
  - MoME (`2609.15126`): https://arxiv.org/abs/2609.15126
  - FactorEngram (`2609.35578`): https://arxiv.org/abs/2609.35578
  - EngramEdit (`2610.10533`): https://arxiv.org/abs/2610.10533
  - Writability and the Pathway (`2610.21553`): https://arxiv.org/abs/2610.21553
  - N-Gram Memories at Two Bits (`2610.21810`): https://arxiv.org/abs/2610.21810
  - Deep Fusion Memory (`2610.25100`): https://arxiv.org/abs/2610.25100
  - Atoms, Not Knowledge (`2610.25317`): https://arxiv.org/abs/2610.25317
  - Low-Bit N-Gram Embeddings (`2610.31646`): https://arxiv.org/abs/2610.31646
  - GateRQ: Let the Gate Decide (`2610.35985`): https://arxiv.org/abs/2610.35985
  - Incremental N-gram Embeddings (`2611.20415`): https://arxiv.org/abs/2611.20415
  - Chorus (`2611.23386`): https://arxiv.org/abs/2611.23386
- **Dynamic Chunking, H-Net, BLT & Byte-Level LMs (arXiv):**
  - MEGABYTE (`2305.07185`): https://arxiv.org/abs/2305.07185
  - SpaceByte (`2404.14408`): https://arxiv.org/abs/2404.14408
  - BLT (`2412.09871`): https://arxiv.org/abs/2412.09871
  - H-Net (`2507.07955`): https://arxiv.org/abs/2507.07955
  - FLEXITOKENS (`2507.12720`): https://arxiv.org/abs/2507.12720
  - H-Net++ (`2508.05628`): https://arxiv.org/abs/2508.05628
  - Bolmo (`2512.15586`): https://arxiv.org/abs/2512.15586
  - ConceptMoE (`2601.21420`): https://arxiv.org/abs/2601.21420
  - SOMBRERO (`2601.22805`): https://arxiv.org/abs/2601.22805
  - Disentangling LM & Boundaries (`2608.03599`): https://arxiv.org/abs/2608.03599
  - ReconSpan (`2608.12756`): https://arxiv.org/abs/2608.12756
  - Jointly Optimized Tokenization / H-Net Analysis (`2608.17325`): https://arxiv.org/abs/2608.17325
  - When Tokenizers Fail (`2608.27658`): https://arxiv.org/abs/2608.27658
  - Nested Byte-Level Vocabularies (`2608.28151`): https://arxiv.org/abs/2608.28151
  - Toppling the Hierarchy in Byte-Level LM (`2609.00463`): https://arxiv.org/abs/2609.00463
  - Chunk-Level SAEs (`2609.35521`): https://arxiv.org/abs/2609.35521
  - Multi-Ratio ConceptMoE (`2610.14074`): https://arxiv.org/abs/2610.14074
  - Next-Concept Modeling (`2610.14162`): https://arxiv.org/abs/2610.14162
  - One Byte, One Token (`2611.13607`): https://arxiv.org/abs/2611.13607
- **Historical & Neural N-Gram / Memory Predecessors (arXiv & OpenAlex):**
  - Stolcke (2000): https://doi.org/10.48550/arxiv.cs/0006025
  - Talbot & Brants (2008): https://openalex.org/W2155794909
  - Weinberger et al. (ICML 2009): https://doi.org/10.1145/1553374.1553516
  - Pauls & Klein (2011): https://openalex.org/W2128808215
  - Heafield KenLM (2011): https://openalex.org/W2134800885
  - fastText Subword (TACL 2017): https://doi.org/10.1162/tacl_a_00051 / https://arxiv.org/abs/1607.04606
  - fastText Classifier (`1607.01759`): https://arxiv.org/abs/1607.01759
  - FastText.zip (`1612.03651`): https://arxiv.org/abs/1612.03651
  - Hash Embeddings (`1709.03933`): https://arxiv.org/abs/1709.03933
  - Adaptive Input Representations (`1809.10853`): https://arxiv.org/abs/1809.10853
  - PKM (`1907.05242`): https://arxiv.org/abs/1907.05242
  - ALBERT (`1909.11942`): https://arxiv.org/abs/1909.11942
  - kNN-LM (`1911.00172`): https://arxiv.org/abs/1911.00172
  - byteSteady (`2106.13302`): https://arxiv.org/abs/2106.13302
  - RETRO (`2112.04426`): https://arxiv.org/abs/2112.04426
  - N-Grammer (`2207.06366`): https://arxiv.org/abs/2207.06366
  - Infini-gram (`2401.17377`): https://arxiv.org/abs/2401.17377
  - UltraMem (`2411.12364`): https://arxiv.org/abs/2411.12364
  - Memory Layers at Scale (`2412.09764`): https://arxiv.org/abs/2412.09764
  - Over-Encoding (`2501.16975`): https://arxiv.org/abs/2501.16975
  - SCONE (`2502.01637`): https://arxiv.org/abs/2502.01637
  - SuperBPE (`2503.13423`): https://arxiv.org/abs/2503.13423
- **Representation Evaluation, Geometry & Tokenizer Audits (arXiv & OpenAlex):**
  - Tenney et al. (ACL 2019 `1905.05950`): https://arxiv.org/abs/1905.05950
  - Ethayarajh (EMNLP 2019 `1909.00512`): https://arxiv.org/abs/1909.00512
  - Hewitt & Liang (EMNLP 2019 `1909.03368`): https://arxiv.org/abs/1909.03368
  - Voita & Titov MDL (EMNLP 2020 `2003.12298`): https://arxiv.org/abs/2003.12298
  - Ding et al. (NeurIPS 2021): https://doi.org/10.48550/arxiv.2108.01661
  - Hewitt et al. Conditional Probing (EMNLP 2021): https://doi.org/10.18653/v1/2021.emnlp-main.122
  - Belinkov Probing Survey (CL 2022): https://doi.org/10.1162/coli_a_00422
  - Ethayarajh et al. V-Info (ICML 2022): https://doi.org/10.48550/arxiv.2110.08420
  - Davari et al. CKA Reliability (ICLR 2023): https://doi.org/10.48550/arxiv.2210.16156
  - Valeriani et al. Geometry (NeurIPS 2023): https://doi.org/10.52202/075280-2230
  - Park et al. Linear Rep (ICML 2024 `2311.03658`): https://arxiv.org/abs/2311.03658
  - Miletić & Schulte im Walde MWEs (TACL 2024): https://doi.org/10.1162/tacl_a_00657
  - NevIR (EACL 2024): https://doi.org/10.18653/v1/2024.eacl-long.139
  - Schmidt et al. (EMNLP 2024): https://doi.org/10.18653/v1/2024.emnlp-main.40
  - Edman et al. CUTE (EMNLP 2024): https://doi.org/10.18653/v1/2024.emnlp-main.177
  - Cheng et al. ID-LLM-Abstraction (ICLR 2025 `2405.15471`): https://arxiv.org/abs/2405.15471
  - Huh et al. Platonic Rep (ICML 2024 `2405.07987`): https://arxiv.org/abs/2405.07987
  - Park et al. Geometry of Concepts (ICLR 2025 `2406.01506`): https://arxiv.org/abs/2406.01506
  - Feucht et al. Token Erasure (EMNLP 2024 `2406.20086`): https://arxiv.org/abs/2406.20086
  - Kaplan et al. Tokens2Words (ICLR 2025 `2410.05864`): https://arxiv.org/abs/2410.05864
  - Skean et al. Layer by Layer (ICML 2025 `2502.02013`): https://arxiv.org/abs/2502.02013
  - Sentence Smith (EMNLP 2025 `2502.14734`): https://arxiv.org/abs/2502.14734
  - Lotz et al. (ACL 2025): https://doi.org/10.18653/v1/2025.acl-long.1546
  - TokSuite (ICML 2026 `2512.20757`): https://arxiv.org/abs/2512.20757
  - Ben-Artzy & Schwartz (`2609.08692`): https://arxiv.org/abs/2609.08692
  - Lopardo et al. (Findings EMNLP 2026 `2610.21679`): https://arxiv.org/abs/2610.21679
  - Schaeffer & Koyejo (`2611.04215`): https://arxiv.org/abs/2611.04215
  - MoTo (NeurIPS 2026 `2611.11027`): https://arxiv.org/abs/2611.11027
  - Alignment without Transfer (`2611.27491`): https://arxiv.org/abs/2611.27491
