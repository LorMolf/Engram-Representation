# Standardized Data, Baselines, Open-Weight Checkpoints & Systems Profiling Specification

> **Purpose:** Ready-to-execute operational specification companion to [literature_grounding_report.md](literature_grounding_report.md).
> Covers **both token-level and byte-level** models, optimizes **both RAM and lookup bandwidth**, uses **zero custom benchmarks**, and centers on **upgrading existing open-weight models** against **all closest baselines**.

---

## 0. Frozen ACL 2027 Final Evaluation Suite (`frozen-acl-benchmark-suite`, Locked 2026-12-20)

> **Supersedes** earlier exploratory slices (`96–160` first-N slices, `NevIR`, `PopQA answer-BPB`, `PopQA template entity clouds`, triple-counted `6-task mean`, and unimplemented `CUTE` / `TokSuite` plans from Section 2B/2C below). Harmonized with `acl-form-meaning-audit`.

| Benchmark | Official HF Source & Split | Frozen $N$ | Scoring & Anti-Trap Rules | Models | Role / Claim |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **7-Stream Domain BPB** | `HuggingFaceFW/fineweb-edu`; `HuggingFaceFW/fineweb-2` `test` (`cmn_Hani`, `tur_Latn`, `arb_Arab`, `hin_Deva`); `mbpp` `test`; `gsm8k` `test` | `500` disjoint docs / stream | Identical scored text across models; BPB, realized rate, gathered rows/bytes, true $-\log p$ surprisal stratification | **Both** | Domain cost + unseen-language (`TR`) & unseen-script (`AR, HI`) router transfer |
| **Noisy HellaSwag** | `Rowan/hellaswag` `validation` | `1,000` seeded balanced (ActivityNet + WikiHow) | Length-normalized continuation NLL (`max_length>=320` Qwen4, `>=768B` BLT, 0 truncation); 5 context perturbations explicitly documented | **Both** | Orthographic noise robustness & healing |
| **ARC-Challenge** | `allenai/ai2_arc` `ARC-Challenge` `test` | Full `1,172` | Byte/length-normalized MC NLL; dynamic `3/4/5` choices & `choices.label` mapping (`22` numeric keys) | **Both** | Knowledge-heavy zero-shot reasoning |
| **XWinograd-ZH** | `Muennighoff/xwinograd` `zh` `test` | `483` clean primary + `504` official | `lm-eval` space-delimited suffix NLL with identical-suffix-token-ID assertion + longer-option baseline | **Both** | Non-spaced Hanzi task transfer |
| **BLiMP** | `nyu-mll/blimp` (`67` configs) | `67 x 200 = 13,400` nonidentical pairs | Summed log-prob with documented common conditioning prefix + `21,400`-pair equal-token-&-byte sensitivity | **Both** | Zero-shot grammaticality (above floor on BLT-1B) |
| **PopQA** | `akariasai/PopQA` `test` | `1,600` (`4x400` global `s_pop` quartiles, relation-proportional without replacement) | 15-shot generative (disjoint frozen demos); saved generations scored by both strict alias EM and GateRQ first-line match across all 4 quartiles | **Qwen4** | Factual end of Engram sensitivity axis + GateRQ 4/2-bit long-tail test |
| **MMLU-Redux 2.0** | `edinburgh-dawg/mmlu-redux-2.0` (`error_type=="ok"`) + `cais/mmlu` `dev` | Full `5,330` (`5,298` tuple clusters) | 5-shot subject-specific exemplars, `max_length=4096`, ` A`–` D` logits, tuple-clustered CIs | **Qwen4** | Mid-axis noise-controlled academic knowledge |
| **RACE-High** | `ehovy/race` `high` `test` | Full `3,498` (`1,045` passage clusters) | Zero-shot `A–D` MC (`max_length=2048`, 0 truncation; explicitly labeled zero-shot adaptation of Engram 5-shot Table 1), passage-clustered CIs | **Qwen4** | Reading-comprehension sensitivity control |
| **Few-NERD** | `DFKI-SLT/few-nerd` `supervised` `test` | `4,000` (`8x500` globally unique unambiguous strings) | Final entity token (Engram §6.1.2) + span mean; `2,072` multi-type strings excluded, same-sentence neighbors banned | **Qwen4** | Unconfounded entity-type representation geometry |
| **WiC** | `aps/super_glue` `wic` | Official `train 5,428 -> val 638` | Target-word span pooling, fixed layers (`L2,L12,L20,L28`), unsupervised cosine AUROC primary + train-fit probe secondary | **Qwen4** | Lexical polysemy resolution (Engram p. 4 & MoME) |
| **FLORES+ / FLORES-200** | Official `openlanguagedata/flores_plus` (`cmn_Hans`) or ungated Meta `FLORES-200` (`zho_Hans`) `devtest` | Full `1,012` x 4 pairs (`EN–ZH/TR/AR/HI`) | Raw R@1 (both directions), Mutual k-NN@10, `L2 vs. L20` language-silhouette crossover; exact release pinned | **Qwen4** | Multi-script cross-lingual meaning alignment |
| **RULER MQ-NIAH *(Cluster Long-Context)*** | `hsiehjackson/RULER` `niah_multiquery` (`4K`--`16K`) | `200` items per context length | Exact multi-needle retrieval EM isolating attention-capacity offloading on large context-gated tables | **Qwen4, Qwen3.8, DeepSeek-V4.1** | Long-context attention offloading (Engram Table 2) |
| **MAGPIE & PAWS *(Appendix)*** | Type-disjoint `hslh/magpie-corpus`; `google-research-datasets/paws` `train -> val 8,000` | All paired MWE types; `5,000 -> 8,000` | MAGPIE frozen in appendix pre-run (grouped CIs + surface baseline + native-gate null); PAWS optional fixed-layer appendix | **Qwen4, Qwen3.8, DeepSeek-V4.1** | Idiomaticity modulation & paraphrase word order |

> **4-Model Family Scope:** Core 5 benchmarks (`7-Stream BPB`, `Noisy HellaSwag`, `ARC-C`, `XWinograd-ZH`, `BLiMP`) run across all four families (`Qwen4-35B-A3B-FP8`, `Qwen3.8-Flash-Next-FP8`, `DeepSeek-V4.1-Flash`, and `Meta BLT-1B/7B`); the factual-to-comprehension axis (`PopQA 15s`, `MMLU-Redux 2.0`, `RACE-High`) runs on all three context-gated models plus `BLT-7B` (`BLT-1B` omitted due to near-floor knowledge accuracy); representation geometry (`Few-NERD`, `WiC`, `FLORES+`) runs across all four families (with relative-depth tap layers `L2/12/20/28` on 40L Qwen4, `L2/14/24/34` on 48L Qwen3.8, `L1/14/20/28` on dual-depth DeepSeek-V4.1, and global-transformer patch taps on BLT-1B/7B); and `RULER MQ-NIAH` runs on the three large context-gated models.

**Mandatory Controls & Inference:** Zero-training fixed-stride rate sweep (`100%/50%/33%/25%/17%/0%`), adapted fixed stride, count-matched uniform schedule, identical reconstruction control, 10,000-replicate paired cluster-bootstrap CIs with Holm correction, and raw scores + paired percentage-point deltas as primary (normalized retention $R$ only when `on - off` CI excludes zero).

---

## 1. Cross-Granularity Fairness Rules (Token vs. Byte)

Adopted directly from **H-Net** (`arXiv:2507.07955`), **BLT** (`arXiv:2412.09871`), **TokSuite** (`arXiv:2512.20757`), and **Bolmo** (`arXiv:2512.15586`):

1. **Byte-Matched Training Streams:** Match exact raw UTF-8 text consumed ($B_{\text{train}}$), never token count. On English web text, 100B GPT-2 tokens $\approx 460\text{–}480\text{B}$ UTF-8 bytes (~4.57 bytes/token; e.g., `8,192` bytes $\leftrightarrow$ `1,792` GPT-2 tokens).
2. **Tokenizer-Invariant LM Loss:** Report **Bits-Per-Byte (BPB)**:
   $$\text{BPB} = \frac{-\sum_{i=1}^{N} \log_2 P(x_i \mid x_{<i})}{B_{\text{utf8}}}$$
   *(Always paired with downstream & probing benchmarks — never use BPB alone to rank cross-tokenizer quality.)*
3. **Multiple-Choice Scoring:** Use `lm-evaluation-harness` **`acc_norm`** (byte/character-length normalized continuation log-likelihood) with identical prompt/continuation whitespace boundaries.
4. **Granularity-Invariant Systems Units:** Report throughput and lookup I/O in **both** *per-token* (`tok/s`, `KB/tok`) and *per-UTF-8-byte* (`UTF-8 bytes/s`, `KB fetched / UTF-8 byte`, `lookup rate 1/R`).

---

## 2. Exact Off-the-Shelf Data Suite

### 2A. Continual-Training / Retrofitting Corpora (Byte-Matched)

| Role | Corpus | Exact HuggingFace ID | Recommended Config / Split | Scale | License | Reference |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary English Web** | **FineWeb-Edu** | `HuggingFaceFW/fineweb-edu` | `sample-10BT` (ablations), `sample-100BT` (main); `train` | 10B tok (~46B B) / 100B tok (~460B B) | ODC-By v1.0 | H-Net, TokSuite |
| **Retrofitting / Byteification Mix** | **Bolmo Mix** | `allenai/bolmo_mix` | `train` (Web + StackEdu + Science + FineMath + arXiv + Wiki + char tasks) | ~138 GB (~172.7B tok; Bolmo uses 9.8B + 39.3B) | ODC-By v1.0 | Bolmo (`2512.15586`) |
| **Open General Pretraining** | **OLMo-Mix-1124** / **Dolma** | `allenai/olmo-mix-1124` / `allenai/dolma` | `train` (`v1_7` for Dolma) | 3.9T / 3T+ tokens | ODC-By v1.0 | OLMo 2 / OLMoE |
| **Multilingual Cross-Script** | **FineWeb2** | `HuggingFaceFW/fineweb-2` | `cmn_Hani`, `tur_Latn`, `ita_Latn`, `fas_Arab` *(matching TokSuite langs)* | ~8 TB total across 1,000+ langs | ODC-By v1.0 | Cross-script byte scaling |
| **Chinese Edu (H-Net match)** | **FineWeb-Edu-Chinese-V2.1** | `opencsg/Fineweb-Edu-Chinese-V2.1` | `4_5` (~70 GB / 46B tok) | ~2.2+ TB total | Apache-2.0 | H-Net Chinese |
| **Code** | **StarCoderData** | `bigcode/starcoderdata` | Python/multi-lang configs; `train` | 783 GB (~250B tok) | Permissive | Standard code CT |

### 2B. Representation-Diagnostic Datasets (Zero Custom Construction)

| Diagnostic Category | Dataset / Suite | Exact HF ID or Official GitHub Repo | Splits & Size | License | Protocol / Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Polysemy (same word, diff. sense)** | **WiC** | HF: `aps/super_glue` (`name="wic"`) | `train` 5,428 · `val` 638 · `test` 1,400 | CC BY-NC 4.0 | Layer-wise linear probe ($\Delta\mathcal{V}$-info over L0) + `lm-eval` (`wic`) |
| **Word-order / Bag-of-Words trap** | **PAWS** | HF: `google-research-datasets/paws` (`labeled_final`) | `train` 49,401 · `val` 8,000 · `test` 8,000 | CC0 1.0 | Layer-wise centered cosine separation + `paws_en` |
| **Negation sensitivity** | **NevIR** | HF: `orionweller/NevIR` | `test`: 2,766 rows (1,383 pairs) | MIT | Pairwise ranking accuracy (exposes surface $n$-gram blindness) |
| **Controlled semantic minimal pairs** | **Sentence Smith** *(EMNLP 2025)* | GitHub: `impresso/sentence-smith` (`filtered_data/`) | AMR-edited minimal pairs (negation, role swaps, quantifiers) | AGPL-3.0 | Minimal-pair similarity ranking accuracy |
| **Idiomatic vs. Literal MWEs (EN)** | **MAGPIE** | GitHub: `hslh/magpie-corpus` · HF: `gsarti/magpie` | 56,622 instances across 1,756 PIEs (`gsarti`: 44,451) | CC-BY-4.0 | Idiomatic vs. literal disambiguation + gate $\alpha_t$ / chunk boundary audit |
| **Idiomatic vs. Literal MWEs (Multilingual)** | **ID10M** | GitHub: `Babelscape/ID10M` | 10 langs (EN, DE, IT, ES, FR, PT, RU, ZH, FA, AR); gold test ~200/lang | CC BY-NC-SA 4.0 | Cross-script MWE span/idiomaticity probing |
| **Genuine Similarity vs. Co-occurrence** | **SimLex-999** | HF: `tasksource/simlex` | 999 word pairs | Academic | **EvalRank** (ACL 2022) & Spearman $\rho$ across layers |
| **Layer-wise General Embeddings** | **Skean 32-Task MTEB / MTEB-Lite** | GitHub: `OFSkean/information_flow` (`MTEB-Harness.py`); PyPI `mteb` | 32 tasks (Skean ICML 2025) / 10 tasks (`MTEB-Lite`) | Apache-2.0 (`mteb`) | Per-layer MTEB curve + effective rank & perturbation invariance |
| **Inner Lexicon / Detokenization** | **Tokens2Words** *(Kaplan ICLR 2025)* | GitHub: `schwartz-lab-NLP/Tokens2Words` | Multi-token words, typos, OOV splits | Open-source | Word-final Patchscopes / whole-word emergence across depth |
| **Token Erasure Footprint** | **Footprints** *(Feucht EMNLP 2024)* | GitHub & HF: `sfeucht/footprints` | 428k Pile tokens + ~5k CounterFact subsets | MIT | Linear token-erasure probes at final position of multi-token items/idioms |
| **Abstraction Phase (Effective Depth)** | **ID-LLM-Abstraction** *(Cheng ICLR 2025)* | GitHub: `chengemily1/id-llm-abstraction` (`dadapy`) | `pile-10k`, WikiText, BookCorpus (real vs. shuffled) | MIT | Layer-wise **GRIDE Intrinsic Dimension** onset + **Procrustes** & **mutual-$k$NN** |

### 2C. Downstream, Long-Tail, Long-Context & Surface-Perturbation Benchmarks

| Category | Benchmark | Exact HF ID / Repo | Size / Splits | License | Exact `lm-eval` Task / Harness |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Knowledge & Reasoning** | **MMLU** | `cais/mmlu` | 14,042 test (57 subjects) | MIT | `mmlu` (`acc`, 5-shot) |
| **Core Knowledge & Reasoning** | **ARC-Easy / ARC-Challenge** | `allenai/ai2_arc` | 2,376 / 1,172 test | CC-BY-SA-4.0 | `arc_easy`, `arc_challenge` (`acc_norm`) |
| **Core Knowledge & Reasoning** | **HellaSwag** | `Rowan/hellaswag` | 10,042 val | Academic | `hellaswag` (`acc_norm`) |
| **Core Knowledge & Reasoning** | **PIQA** | `baber/piqa` | 1,838 val | Academic | `piqa` (`acc_norm`) |
| **Core Knowledge & Reasoning** | **WinoGrande** | `allenai/winogrande` | 1,267 val | CC-BY-4.0 | `winogrande` (`acc`) |
| **Long-Tail Factual Recall** | **PopQA** | `akariasai/PopQA` | 14,267 test (w/ `s_pop`) | MIT | Substring EM stratified by Wikipedia popularity (`s_pop` quantiles) |
| **Computed Outputs** | **GSM8K** | `openai/gsm8k` (`main`) | 1,319 test | MIT | `gsm8k` (`exact_match`) |
| **Long-Context (Engram headline)** | **RULER / MQ-NIAH** | GitHub: `hsiehjackson/RULER` | 13 subtasks (4K–128K) | MIT | `niah_multiquery`, `ruler` |
| **Multilingual / Non-Spaced** | **XWinograd-zh** | `Muennighoff/xwinograd` (`zh`) | 504 test | CC-BY-4.0 | `xwinograd_zh` (`acc`) |
| **Code** | **HumanEval / MBPP** | `openai/openai_humaneval` / `google-research-datasets/mbpp` | 164 / 500 test | MIT / CC-BY-4.0 | `humaneval`, `mbpp` (`pass@1`, sandboxed) |
| **Surface Noise (Multilingual)** | **TokSuite Robustness** *(ICML 2026)* | HF: `toksuite/toksuite_{english,italian,farsi,turkish,chinese,stem,math}`; GitHub: `r-three/TokSuite` | **~4,941** test ex. across 5 langs + STEM/Math | CC-BY-4.0 / MIT | Official `r-three/TokSuite` harness (clean vs. perturbed $\Delta$) |
| **Surface Noise (BLT/H-Net 5-Suite)** | **Noisy HellaSwag** | Base: `Rowan/hellaswag` (`val`); Perturbations: `facebookresearch/blt` & `goombalab/hnet` | 10,042 × 5 corruptions (**AntSpeak, Drop 10%, RandomCase, Repeat 20%, UpperCase**) | Academic / Apache | `acc_norm` per perturbation + 5-suite mean |
| **Character Manipulation** | **CUTE** *(EMNLP 2024)* | HF: `leukas/cute`; GitHub: `Leukas/CUTE` | **14,000** rows (14 char/word tasks) | Open-source | Official `Leukas/CUTE` EM script |

```bash
# Standardized lm-eval baseline run (core + multilingual + surface-semantic)
lm_eval --model hf --model_args pretrained=<MODEL> \
  --tasks mmlu,arc_easy,arc_challenge,hellaswag,piqa,winogrande,gsm8k,xwinograd_zh,wic,paws_en \
  --batch_size auto

# Long-context RULER / Multi-Query NIAH
lm_eval --model hf --model_args pretrained=<MODEL>,max_length=32768 \
  --tasks niah_multiquery,ruler --batch_size auto
```

---

## 3. Verified Open-Weight Base Models to Upgrade / Retrofit

### 3A. Token-Level Open-Weight Models

| Model | HuggingFace Repo | License | Scale & Architecture | Native $N$-Gram Table | Role in Study |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** *(Dec 2026)* | `Qwen/Qwen4-35B-A3B` | Apache 2.0 | 40L (Gated DeltaNet + QSA), 35B MoE (**3B active**) + 20.5B Engram (~56.8B total) | **YES (Layer 2):** `160,003,584 × 128` (**20.5B params**, ~41 GB BF16 / 20.5 GB FP8; 8 bigram + 8 trigram = **16 lookups/tok**) | **Primary token-level compression & bandwidth target** (zero-pretrain upgrade of a live production table) |
| **OLMo-2-1B** *(+ OLMo-3-7B)* | `allenai/OLMo-2-0425-1B` (`OLMo-2-1124-7B`) | Apache 2.0 | Dense Transformer; 100% open data & training stack (`OLMo-core`) | No | **Direct token-level twin of `allenai/Bolmo-1B`** for clean cross-granularity retrofitting |
| **OLMoE-1B-7B** | `allenai/OLMoE-1B-7B-0924` | Apache 2.0 | 16L MoE, 7B total / **1.3B active**; 100% open Dolma data | No | Cleanest open-data MoE for token-level $n$-gram retrofitting without contamination ambiguity |
| **Qwen3 Dense (0.6B / 4B / 8B)** & **Qwen3-30B-A3B** | `Qwen/Qwen3-0.6B`, `Qwen3-4B`, `Qwen3-30B-A3B` | Apache 2.0 | Dense 28–36L / MoE 30.5B (3.3B active) | No | Matches exact backbones of **Incremental N-gram** (`2611.20415`) & **Engram Adapter** (`2608.29327`); clean no-table partner to Qwen4 |
| **DeepSeek-V2-Lite** *(optional)* | `deepseek-ai/DeepSeek-V2-Lite` | DeepSeek | 27L MLA+MoE, 15.7B total / 2.4B active | No | Donor backbone used in Memory Grafting (`2605.20948`) |

*(Note: `deepseek-ai/Engram` released demo code `engram_demo_v1.py` only, not standalone Engram-27B/40B checkpoints; `deepseek-ai/DeepSeek-V4.1-Flash` has a ~196B Engram table at Layers 1 & 14 but is 748B total, making `Qwen4-35B-A3B` far more tractable for academic post-training.)*

### 3B. Byte-Level / Dynamic-Chunking Open-Weight Models

| Model | HuggingFace / GitHub | License | Scale & Architecture | Native Byte $N$-Gram Table | Role in Study |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Meta BLT (1B / 7B)** | `facebook/blt-1b`, `facebook/blt-7b` (`itazap/blt-1b-hf`); `facebookresearch/blt` | BLT / Meta | Entropy-patched byte Transformer + local encoder/decoder | **YES (Local Encoder):** 6 orders ($n \in \{3..8\}$) × `500,002` rows × `dim_local_encoder` (1024–1280) = **~3.07B–3.84B params** (~6–7.7 GB BF16, **3× backbone size**, queried **every byte**!) | **Primary byte-level compression & bandwidth target** (byte twin of Qwen4-35B-A3B) |
| **Bolmo (1B / 7B)** | `allenai/Bolmo-1B`, `allenai/Bolmo-7B`; `allenai/bolmo-core` | Apache 2.0 | Byteified OLMo-2-1B / OLMo-3-7B (<1% cost, ~39.3B tok); 1L mLSTM encoder + boundary predictor + OLMo global + 4L mLSTM decoder | No | **Directly paired byte twin of `OLMo-2-1B`**; clean open-data byte retrofitting target |
| **H-Net (1-Stage & 2-Stage L / XL)** | `cartesia-ai/hnet_{1stage,2stage}_{L,XL}` (+ `_chinese`, `_code`); `goombalab/hnet` | Apache 2.0 | End-to-end learned dynamic chunking over raw bytes; pretrained on 100B FineWeb-Edu | No | **Primary learned-chunking retrofitting target** for chunk-boundary-only & chunk-span $n$-gram memory |
| **ByT5 (Small / Base / Large)** | `google/byt5-{small,base,large}` | Apache 2.0 | Pure UTF-8 byte encoder-decoder (no dynamic chunking) | No | Non-chunked byte control for ablating SpaceByte / fixed-stride lookups |

---

## 4. Complete Baseline Matrix (All Closest Methods to Run)

### 4A. Retrofitting & Continual-Training Baselines

| Baseline | Citation | Core Mechanism | Official Code? |
| :--- | :--- | :--- | :--- |
| **Incremental N-gram (Dual LR)** | Hu et al., Nov 2026 (`arXiv:2611.20415`) | Attach $n$-gram table to pretrained model; backbone LR `1e-6` vs. table LR `5e-5` (50× higher) | No (~30 LOC PyTorch param-group split) |
| **Engram Adapter ("When to Adapt")** | Hou & Wang, Findings EMNLP 2026 (`arXiv:2608.29327`) | Frozen backbone PEFT $n$-gram adapter + explicit occupancy tracking + scalar gate (99.4%–100.1% OOD retention) | No (simple to re-implement; cf. `fulvian/engraft-ngram`) |
| **Memory Grafting** | Cheng et al., May 2026 (`arXiv:2605.20948`) | Offline donor hidden states stored in exact longest-match suffix table + hashed Engram fallback | No (moderate offline extraction + trie) |
| **TF-Engram** | Ma et al., Jul 2026 (`arXiv:2607.07388`) | Train-free offline phrase memory across GPU–DRAM–SSD + early-exit predictive prefetching (+1.8 pts on Qwen3-0.6B, beating LoRA) | No (offline phrase memory + SSD offload) |
| **Deep Fusion Memory (DFM)** | Wei, Lin et al., Oct 2026 (`arXiv:2610.25100`) | Chunk-level causal parametric memory predictor + gated cross-attention on frozen Qwen3-4B/8B & Mistral-7B (distinct from hashed $n$-grams) | No (contrastive chunk-memory baseline) |
| **When Tokenizers Fail** | Kumar, Yamaguchi & Aletras, EMNLP 2026 (`arXiv:2608.27658`) | Adapts hierarchical byte chunking onto a frozen subword LLM via chunk-alignment loss (+13.3% POS on 6 low-resource langs) | No (byte-chunk retrofitting cousin to Bolmo) |
| **ConceptMoE CT Conversion** | Huang et al., ICML 2026 (`arXiv:2601.21420`) | Convert pretrained MoE to adaptive token-to-concept chunking via zero-init QKV projectors | **YES:** `github.com/ZihaoHuang-notabot/ConceptMoE` |
| **PolyHash-Engram** | Lim & Chieu, Jul 2026 (`arXiv:2607.29065`) | Rolling polynomial byte hashing in joint $n$-gram space enabling cross-tokenizer table transfer | No public repo found (`jararap/polyhash-engram` returned 404 on Dec 6, 2026; polynomial rolling byte hashing is available verbatim in `facebookresearch/blt`) |

### 4B. Table Optimization / Compression Baselines (RAM + Bandwidth)

| Baseline | Citation | Optimizes | Core Mechanism & Headline Number | Official Code? |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek Engram** | Cheng et al., Jan 2026 (`arXiv:2601.07372`) | Reference + Offload | Multi-head XOR 2/3-gram hashing + context gate + ShortConv (<3% DRAM offload overhead) | **YES (demo):** `github.com/deepseek-ai/Engram` |
| **Over-Encoding (OE)** | Huang et al., ICML 2025 (`arXiv:2501.16975`) | Input vocab scale | Modulo-hashed input multi-gram sum; log-linear loss scaling | No (trivial re-impl) |
| **SCONE** | Yu et al., NeurIPS 2025 (`arXiv:2502.01637`) | Off-accelerator RAM | Frequent $f$-grams trained via auxiliary encoder, frozen & offloaded | **YES:** `github.com/llmsresearch/scone` |
| **STEM** | Sadhukhan et al., Jan 2026 (`arXiv:2601.10639`) | FFN compute + offload | Token-indexed lookup replacing FFN up-projection | **YES:** `github.com/Infini-AI-Lab/STEM` |
| **X-GRAM** | Chen et al., Apr 2026 (`arXiv:2604.21724`) | **RAM** | Frequency-aware hybrid hashing + alias mixing + ShortConv (beats baseline at **50% size**) | **YES:** `github.com/Longyichen/X-gram` |
| **TN-gram** | Zhou et al., Jun 2026 (`arXiv:2606.08347`) | **RAM** | CP tensor decomposition sharing factors across $n$-gram orders (~27% fewer params at iso-BPB) | No (clean PyTorch CP lookup) |
| **MoME** | Li, Sigal & Liao, Sep 2026 (`arXiv:2609.15126`) | **Polysemy / Context Routing** | Replaces each token's single row with a mixture of $M$ slots selected by a hidden-state gate (beats STEM/Bigram) | **YES:** `github.com/jojo23333/Mixutre-Of-Memory-Embedding` |
| **FactorEngram** | Yang et al., Sep 2026 (`arXiv:2609.35578`) | **RAM** | Shared basis dictionary + basis-level contextual gating | **YES:** inside `github.com/dualverse-ai/chorus` |
| **Chorus** | Chung & Du, Nov 2026 (`arXiv:2611.23386`) | **RAM** | Single global table shared across layers + layer adaptation (**-87% RAM**) | **YES:** `github.com/dualverse-ai/chorus` |
| **4-bit N-gram Embeddings** | Chung & Du, Oct 2026 (`arXiv:2610.31646`) | **RAM + Transfer Bytes** | Lloyd-Max / normal-quantile 4-bit quantization (**-75% RAM**, >99% loss retained) | **YES:** `github.com/dualverse-ai/lowbit-ngram` |
| **2-bit Conditional Program** | Han et al., Oct 2026 (`arXiv:2610.21810`) | **RAM + Transfer Bytes** | Per-row 2-bit Gaussian trellis decode (**203 GB → 51 GB**, -87.5% vs BF16) | Partial (`dnotitia/Qwen3.8-Flash-Next-NGQ2`) |
| **GateRQ ("Let the Gate Decide")** | Chen, Li et al., Oct 2026 (`arXiv:2610.35985`) | **RAM + Per-Lookup Bits** | 1-bit residual code ladder; Level 1 in GPU computes gate $\alpha_t$, fetches deeper bits ONLY for high-gate (rare/long-tail) lookups (**7.8× GPU RAM cut**, +11–31% vLLM throughput, -0.2 PopQA at 2.10 bits/lookup). Proves frequency-based precision **backfires**! | No (clean residual-quantization baseline; key stacking partner!) |
| **Knowledge Boundary-Aware Router** | Bi et al., Aug 2026 (`arXiv:2608.23982`) | **Selective Activation** | Input-proxy router toggling memory activation & strength selectively for scientific reasoning (beats always-on & random routing) | No (selective activation comparator) |
| **Lngram v1 / v2** | Zheng et al., May/Sep 2026 (`2605.24869` / `2609.03426`) | **RAM + Latent routing** | v1: binary latent-symbol $n$-grams; v2 (*Balanced Binary Routing*): decoupled width & GQA readout | **YES:** `github.com/zyaaa-ux/Lngram` |

### 4C. Mandatory Non-Learned / Classical Control Baselines

| Control Baseline | Axis Controlled | Purpose |
| :--- | :--- | :--- |
| **ALBERT Factorized Width** (ICLR 2020) | RAM + Bytes/lookup | Uniform low-rank width $d \to E \ll d$ + linear projection (controls for pure dimension shrinkage) |
| **Adaptive Input Dim** (Baevski & Auli, ICLR 2019) | RAM + Bytes/lookup | Frequency-tiered widths ($d, d/2, d/4$) + projections (strongest non-learned width baseline) |
| **RTN INT8 / INT4 Quantization** | RAM + Bytes/lookup | Simple post-training per-row scalar quantization control |
| **Zipfian Top-$K$ Truncation (Zero-Fallback)** | RAM | Exact top-$K$ only, zero on tail (tests whether hashed tail collisions help or hurt) |
| **Fixed-Stride $1/R$ Lookup** (MegaByte-style) | **Lookup Bandwidth** | Query strictly every $R$-th token/byte — exact $R\times$ bandwidth cut without content awareness |
| **SpaceByte Word-Boundary Lookup** (NeurIPS 2024) | **Lookup Bandwidth (Byte)** | Query only on deterministic UTF-8 space/punctuation boundaries ($R \approx 4.5$–$5$) |
| **Circular-Shifted / Random Boundary Lookup** | **Causal Position Ablation** | Exact same lookup rate $1/R$ as H-Net router, but shifted to random positions (proves *where* you look up matters) |

---

## 5. Standardized RAM & Lookup Bandwidth Profiling Metrics

Report both **analytical capacity/traffic** and **empirical wall-clock offload latency** across every baseline and proposed variant (following DeepSeek Engram `2601.07372`, CXL-Engram `2603.10087`, SCONE `2502.01637`, ConceptMoE `2601.21420`, and Low-Bit N-Gram `2610.31646`):

| Metric | Formula | Units | What It Captures |
| :--- | :--- | :--- | :--- |
| **Table Memory Footprint** | $M_{\text{table}} = N_{\text{eng}} \cdot V_{\text{table}} \cdot d_{\text{emb}} \cdot (b/8)$ | **GB** | Total table RAM (report GPU-HBM vs. CPU-DRAM / NVMe split) |
| **Effective Bitwidth** | $b_{\text{eff}} = \text{total table bits} / N_{\text{params}}$ | **bits/param** | Includes scales, codebooks, projection overhead |
| **Lookup Rate (Chunking Factor)** | $r_{\text{lookup}} = 1 / R$ | **lookups / UTF-8 byte** | Direct H-Net / ConceptMoE bandwidth win ($R\times$ fewer queries) |
| **Payload per Lookup** | $S_{\text{layer}} = K_{\text{heads}} \cdot n_{\text{orders}} \cdot d_{\text{head}} \cdot (b_{\text{xfer}}/8)$ | **KB / lookup / layer** | Gather size per step (e.g., ~5 KB/tok/layer in Engram; 16 rows in Qwen4) |
| **I/O per Token & per UTF-8 Byte** | $\text{BPT} = N_{\text{eng}} \cdot S_{\text{layer}}$; $\quad \text{BPB}_{\text{io}} = \text{BPT} / R$ | **KB/tok** & **KB/UTF-8 byte** | Fair cross-granularity PCIe/DRAM transfer volume |
| **Aggregate Pool Bandwidth** | $B_{\text{pool}} = T \cdot S_{\text{layer}} \cdot N_{\text{eng}}$ | **GB/s** | Required memory-pool throughput at serving rate $T$ |
| **Prefetch Window & Stall** | $W_{\text{prefetch}} = \sum_{i=1}^{k-1} t_{\text{exec}}(i)$; $\quad \text{Stall} = \max(0, L_{\text{pool}} - W_{\text{prefetch}})$ | **layers** & **ms/step** | Whether async PCIe/DRAM prefetch stays hidden behind GPU compute |
| **End-to-End Throughput & Offload Penalty** | $T_{\text{prefill}}, T_{\text{decode}}$ & $\Delta T\% = (T_{\text{HBM}} - T_{\text{offload}})/T_{\text{HBM}}$ | **tok/s**, **UTF-8 KB/s**, **%** | Measured at prefill (4K/32K bytes) & decode (batch 1/32/128) across HBM, DDR5 async-prefetch, and `mmap` NVMe |
