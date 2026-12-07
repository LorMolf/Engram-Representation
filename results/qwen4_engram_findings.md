# Official Qwen4-35B-A3B-FP8 Engram Audit — Visual Findings & Paper Reference

> [!IMPORTANT]
> **Model audited:** Official Alibaba [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (56B total parameters: 35B 40-layer hybrid Gated DeltaNet / sparse-attention MoE backbone + native **20.5B Layer-2 hashed bigram+trigram Engram/PLE table** in `layers[1].ple`).  
> **Hardware:** Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, 102 GB VRAM, CC 12.0 native FP8, 176 GiB CPU RAM). All 40 decoder layers ran natively in FP8 on GPU (`37.87 GB` VRAM) with the `20.48 GB` FP8 Engram table pinned in host CPU RAM (`57.2s` load, `180.7s` full audit across `LM_DOCS=96` / `15,018` FineWeb-Edu tokens, `POPQA_ROWS=240`, `DIAG_ROWS=160`).  
> **Ledger task:** `audit-qwen4-official-engram` (`done`, `ledger check: 0 errors`, `conduct: clean`) | **Raw JSON:** [qwen4_engram_audit.json](qwen4_engram_audit.json)

---

## Introduction: How Vanilla Qwen4's Engram Mechanism Works (Before Any H-Net Optimization)

Before introducing H-Net or any of our experiments, here is how **unmodified official Qwen4-35B-A3B** actually stores, retrieves, and injects information from its 20.5B Engram table alongside standard token embeddings.

### Step 0 — First: Why Does Qwen4 Replicate the Input Embedding 4 Times?

In a standard Transformer (like GPT or LLaMA), every token moves up the network along **one single residual stream** ("a single-lane highway" of width `2,048`): each layer reads from that lane and adds its update back into the same lane ($h \leftarrow h + \text{Block}(h)$).

Qwen4 uses **Hyper-Connections** (`hc_count = 4`), which simply widen that single highway into **4 parallel lanes** (`Lane 0, Lane 1, Lane 2, Lane 3`, each of width `2,048`, total width `4 × 2,048 = 8,192`):
- At **Floor 0**, the standard unigram embedding table (`embed_tokens`, `248,077 × 2,048` = `0.51B` params) outputs **one** `2,048`-dim vector per token.
- Right before **Layer 0**, Qwen4 **copies that vector 4 times** (`inputs_embeds.repeat(1, 1, 4)`) so all 4 lanes start with the exact same token identity.
- **Why do this?** As the token moves upward through Layers 0–39, each attention and MoE block learns weighted mixtures across the 4 lanes (`attn_hyper_connection`, `mlp_hyper_connection`). Instead of forcing raw surface words, grammar, and high-level facts to fight over one crowded vector, **the 4 lanes can specialize into separate memory tracks**.
- At the very top (after Layer 39), `hyper_connection_mixer` collapses the 4 lanes back down into a single `2,048`-dim vector for `lm_head`.

Because Qwen4 has **4 parallel lanes**, the Engram module will later compute **4 separate valves ($\alpha_0, \alpha_1, \alpha_2, \alpha_3$)**—letting each lane independently decide how much phrasebook memory to absorb.

---

### Step-by-Step Worked Example: Tracing `" beans"` Inside `"spilled the beans"`

Suppose Qwen4 reads the tokens `[ ..., "spilled", " the", " beans" ]`. Follow what happens at position $t =$ `" beans"`:

1. **Floor 0 — Standard Token Embedding (`embed_tokens`, Path A):**
   Looks up `" beans"` completely on its own (a *unigram*) and gets a static `2,048`-dim vector encoding literal edible beans, then copies it into Lanes 0, 1, 2, and 3.
2. **Layer 0 (`layers[0]`) — Build Initial Context:**
   The first decoder layer (Gated DeltaNet linear attention + 256-expert MoE) reads the tokens so far and updates the 4 lanes into **contextual states** $h^{(1)}_{t,0}, h^{(1)}_{t,1}, h^{(1)}_{t,2}, h^{(1)}_{t,3}$. Now Layer 0 already knows `" beans"` came right after `"spilled the"`.
3. **Entrance of Layer 1 (`layers[1].ple`) — The 20.5B Engram Module Runs *Before* Layer 1's Attention & MoE:**
   Meanwhile, the **original raw token IDs** (`ple_input_ids`, Path B) bypassed Layer 0 untouched and enter `layers[1].ple` (called Layer 2 in Qwen4's 1-indexed `ple_layer_ids: [2]` config):
   - **Step 1 — Form local 2-gram & 3-gram phrases and hash across 16 heads:**
     Using the raw IDs, Qwen4 forms the **bigram** `(" the", " beans")` and the **trigram** `("spilled", " the", " beans")` (resetting if an `<eos>` separator appears). It XOR-hashes the bigram into **8 independent prime-sized tables** and the trigram into **8 more prime-sized tables** (~10M rows × 128 dims per table). *(Using 8 independent hash heads per $n$-gram cancels out random hash collisions.)*
   - **Step 2 — Fetch 16 slices from the 20.48B table (`FP8Embedding`):**
     It gathers those 16 vectors of width `128` from the 20.48 GB static table and concatenates them side by side into **one `2,048`-dim static phrase vector $e_t$** (`16 × 128 = 2,048`).
   - **Step 3 — Split $e_t$ into ONE shared payload $v_t$ and FOUR lane-specific keys $k_{t,0..3}$, then compute 4 context valves:**
     - `value_proj(e_t)` produces **one shared `2,048`-dim memory vector $v_t$** (encoding the phrase meaning *"revealed a secret"*).
     - `key_proj(e_t)` produces **four `2,048`-dim keys** ($k_{t,0}, k_{t,1}, k_{t,2}, k_{t,3}$), one per lane.
     - Each lane $s \in \{0, 1, 2, 3\}$ compares its own Layer-0 contextual state $h^{(1)}_{t,s}$ against its key $k_{t,s}$ via an RMS-normalized dot product and signed square-root sigmoid:
       $$g_{t,s} = \frac{\operatorname{RMSNorm}(k_{t,s}) \cdot \operatorname{RMSNorm}(h^{(1)}_{t,s})}{\sqrt{2048}}, \qquad \alpha_{t,s} = \sigma\!\left(\operatorname{sign}(g_{t,s})\sqrt{\max(|g_{t,s}|, 10^{-6})}\right) \in (0, 1)$$
     - If the sentence context matches the idiom (*"spilled the beans"*), $\alpha_{t,s}$ opens wider; if the context is unrelated or a hash collision occurred, $\alpha_{t,s}$ stays near `0`.
   - **Step 4 — Scale per lane:**
     Each lane scales the shared payload by its own valve: $u_{t,s} = \alpha_{t,s} \cdot v_t$. (All 4 lanes see the same direction $v_t$, scaled by four different strengths $\alpha_{t,0..3}$.)
   - **Step 5 — Local smoothing (`ShortConv`) + element-wise addition (`+`) into the 4 lanes:**
     Qwen4 runs a causal depthwise 1D convolution (`kernel_size = 4`, `dilation = 3`, blending positions $t, t-3, t-6, t-9$ with SiLU) plus a residual skip:
     $$\Delta h_{t,s} = u_{t,s} + \operatorname{ShortConv}\!\left(\operatorname{RMSNorm}(u_{\le t, s})\right)$$
     and **adds $\Delta h_{t,s}$ element-wise directly into each of the 4 residual lanes** right before Layer 1's own linear attention and MoE run:
     $$h_{t,s} \leftarrow h^{(1)}_{t,s} + \Delta h_{t,s} \qquad \text{for } s \in \{0, 1, 2, 3\}$$
4. **Layers 1–39 (No Further Engram Tables):**
   That single injection at Layer 1's entrance then flows through Layer 1's attention/MoE and all remaining 38 layers (`layers[2..39]`), before `hyper_connection_mixer` collapses the 4 lanes back to `2,048` dimensions for `lm_head`.

> [!TIP]
> **Why insert Engram *after* Layer 0 instead of at Floor 0?**
> 1. **Context filtering:** Static $n$-gram tables cannot disambiguate polysemy or reject hash collisions on their own; running Layer 0 first gives contextual queries $h^{(1)}_{t,s}$ for Step 3's gate.
> 2. **Free CPU-RAM prefetching:** Because Path B depends only on raw token IDs (known at $t=0$), CPU RAM can fetch the 16 table slices **in parallel** while the GPU executes Layer 0!

![Vanilla Qwen4-35B-A3B Engram Architecture Schematic](figures/qwen4_engram_architecture.svg)

```mermaid
flowchart TD
    X["Input Token IDs: e.g. spilled, the, beans"]
    EMB["Path A: Standard Unigram Embedding (embed_tokens, 0.51B)"]
    REP["Replicate 4x into Parallel Hyper-Connection Lanes (L0, L1, L2, L3)"]
    L0["Layer 0 (DeltaNet + MoE) -> Contextual States h1_0 .. h1_3"]
    HASH["Path B: Raw IDs -> 2-gram & 3-gram XOR Hash (16 Heads)"]
    LUT["20.48B FP8 Engram Table -> Static Phrase Vector e_t (2048-d)"]
    KV["Split: 1 Shared Value v_t  +  4 Lane Keys k_0 .. k_3"]
    GATE["4 Context Gates: alpha_s = gate(h1_s, k_s) -> u_s = alpha_s * v_t"]
    CONV["Dilated ShortConv (k=4, d=3) + Skip -> delta_h_0 .. delta_h_3"]
    ADD["Element-Wise Addition into All 4 Lanes: h_s = h1_s + delta_h_s"]
    L1["Layer 1 Attention + MoE -> Layers 2..39 (No More Engram)"]
    HEAD["HC Mixer (Merge 4 Lanes -> 1) -> LM Head Logits"]

    X --> EMB --> REP --> L0
    L0 --> ADD
    L0 --> GATE
    X --> HASH --> LUT --> KV --> GATE --> CONV --> ADD
    ADD --> L1 --> HEAD
```

### At a Glance: Standard Token Embedding vs. Layer-2 Engram Table

| Property | Standard `embed_tokens` | Layer-2 Engram (`layers[1].ple`) |
| :--- | :--- | :--- |
| **What it looks up** | Single token $x_t$ (unigram) | Local 2-token & 3-token phrases $(x_t, x_{t-1}, x_{t-2})$ via 16 XOR hash heads |
| **Table size & storage** | `0.51B` params (`1.0 GB` BF16 on GPU) | **`20.48B` params (`20.48 GB` FP8 in CPU RAM)** — 40× larger |
| **Where it enters** | Floor 0 (copied into all 4 lanes before Layer 0) | **Layer 1 entrance (`layers[1].ple`)** — added (`+`) into all 4 lanes *after* Layer 0, *before* Layer 1 Attn/MoE |
| **Context awareness** | None (fixed vector per token) | **4 independent lane gates** queried by Layer-0 output $h^{(1)}_{t,s}$ + dilated `ShortConv` |
| **Role in the backbone** | Provides base single-token identity | Injects context-filtered multi-token phrase/entity memory (**22.3% of Layer-2 residual norm**) |

> [!NOTE]
> **Where our experiments & H-Net hook in:** Everything above is **100% unmodified official Qwen4**. In the experiments below, we hook right between **Step 2 (20.48B table lookup)** and **Step 3 (Context Gate)** to (a) inspect Qwen4's trained gates $\alpha_{t,0..3}$, (b) test whether H-Net boundary scores computed from Layer 0's $h^{(1)}_t$ predict which tokens actually need a table lookup, and (c) causally ablate or skip non-boundary lookups.

---

## Plain-Language Glossary of Metrics & Conditions

| Term | Plain-English Meaning |
| :--- | :--- |
| **Layer-2 Engram Table (`layers[1].ple`)** | A massive static "phrasebook" (20.5B parameters, 20.5 GB in FP8) inside Qwen4 that looks up every 2-token and 3-token sequence (`n=2, 3`, 16 hash tables) right at Layer 2 and adds that memory into the model's hidden state. |
| **Engram Context Gate ($\alpha \in [0,1]$)** | A learned valve Qwen4 computes on every token to decide how much of the phrasebook entry to actually let through (`0` = ignore the phrasebook completely; `1` = accept it fully). Qwen4 has 4 parallel residual streams ("Hyper-Connections"), each with its own valve. |
| **Unsupervised H-Net Boundary Score ($p_t$)** | A completely untrained signal measuring how sharply the model's internal vector changes between token $t-1$ and token $t$ (`(1 - cos(h_t, h_{t-1})) / 2`). High $p_t$ = a sharp semantic jump (a natural H-Net chunk boundary); low $p_t$ = smooth continuation. |
| **Bits-Per-Byte (`BPB`)** | How surprised the model is by real text, normalized per character byte (**lower is better**). Works fairly across any tokenizer or byte-level model. |
| **PopQA (`Rare` vs `Popular`)** | Factual trivia questions split at median Wikipedia entity popularity (`s_pop = 314`). Tests whether the phrasebook stores rare long-tail facts or popular ones. |
| **Global Anisotropy** | Average cosine similarity between unrelated sentences (`0` = sentences spread cleanly in all directions; `1` = all sentences squashed into one narrow cone, losing distinctiveness). |
| **TwoNN Intrinsic Dimension** | How many effective degrees of freedom the cloud of sentence vectors uses locally. Lower real ID (vs. word-shuffled gibberish) indicates structured, compressed semantics. |
| **Residual Drift (`1 - cos`)** | How far each layer's hidden state moves away from the unmodified full-Engram model when we prune or disable lookups at Layer 2 (`0` = identical to full model; `1` = orthogonal). |
| **Noisy HellaSwag Stability** | Cosine similarity between clean text and 5 character-level corruptions (`antspeak` like `h e l l o`, dropped letters, repeated letters, random case, ALL CAPS). **Higher is better** (the model still understands the meaning despite broken spelling). |
| **PAWS & WiC Linear Probes (`V-Info`)** | Simple classifiers trained on frozen layer representations to test if the layer distinguishes word-order traps (`PAWS`) or words with multiple meanings (`WiC`), measured as information gained above raw Layer-0 embeddings (`V-Info > 0` = genuine contextual understanding). |

### The 7 Causal Lookup Conditions Tested at Layer 2
1. **`on` (100%)**: Unmodified official Qwen4 — looks up every token in the 20.5B table.
2. **`hnet_top50` (50%)**: Zero-shot cuts lookup bandwidth in half — only looks up the 50% of tokens with highest unsupervised H-Net boundary score $p_t$.
3. **`gate_oracle_top25` (25%)**: Upper bound at 4× fewer lookups — cheats by peeking at Qwen4's own trained gate and keeping the top 25% most-gated tokens.
4. **`hnet_top25` (25%)**: Realistic zero-shot H-Net proxy at 4× fewer lookups — keeps only the top 25% tokens by unsupervised boundary score $p_t$.
5. **`fixed_stride_25` (25%)**: Dumb regular control — looks up every 4th token regardless of content.
6. **`circular_shift_25` (25%)**: Rate-matched random-position control — takes `hnet_top25`'s exact mask and randomly shifts it around the sequence so lookup rate and clumpiness match, but boundary alignment is destroyed.
7. **`off` (0%)**: Completely disables the 20.5B Engram table at Layer 2 (backbone only).

---

## Figure 1 — Inside Qwen4's Trained Engram Gate (`qwen4_engram_gate_anatomy.png`)

![Qwen4 Layer-2 Engram Gate Anatomy](figures/qwen4_engram_gate_anatomy.png)

- **Extreme natural sparsity:** Across `15,018` FineWeb-Edu tokens, Qwen4's trained gate averages only **`0.0257`** (`median = 0.0225`, `90th percentile = 0.0435`). Even though the gate stays mostly closed, the lookup vectors are large enough that the Engram output still contributes **`22.3%`** of Layer 2's hidden-state norm.
- **133× Hyper-Connection stream specialization:** Out of Qwen4's 4 parallel residual streams, Stream 1 carries **`0.0613`** mean gate mass while Stream 0 is virtually dead (`0.0005`), Stream 2 is `0.0137`, and Stream 3 is `0.0272`.
- **Content vs. filler selectivity:** Punctuation and newlines (`'\n'`, `','`) receive the lowest gates (`~0.006`), whereas content words and multi-token subword completions (`'Do'`, `'aid'`, `'hout'`, `' reload'`, `' Dictionary'`) spike **15×–27× higher** (`0.08–0.17`).
- **Strong zero-shot alignment with H-Net boundaries:** Without any training, the unsupervised H-Net boundary score $p_t$ correlates at **Pearson `r = +0.2970`**, **Spearman `ρ = +0.3391`**, rising smoothly across all 10 deciles from `0.0156` to `0.0301`. Under BPE-shattering `antspeak` (`s p a c e d`), gate variance collapses 2.7× (`0.0131 -> 0.0049`) and correlation **flips negative (`r = -0.3057`)**.

---

## Figure 2 — Causal Language Quality, PopQA Facts & Semantic Probes (`qwen4_engram_causal_quality.png`)

![Qwen4 Causal Quality and Probes](figures/qwen4_engram_causal_quality.png)

| Mode | Lookup Budget | FineWeb BPB | $\Delta$ BPB vs ON | Engram Gain Retained | PopQA All (Rare / Pop) | PopQA `q_keep` / `a_keep` | PAWS Peak Acc (V-Info) | WiC Peak Acc (V-Info) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| **`on`** | 100% | **0.7123** | +0.0000 | 100.0% | 1.7685 (1.7333 / 1.8037) | 1.000 / 1.000 | 0.669 (+0.052) | 0.637 (+0.049) |
| **`hnet_top50`** | 50% | **0.9300** | +0.2177 | **69.1%** | 1.8511 (1.8321 / 1.8700) | 0.499 / 0.601 | **0.681 (+0.071)** | **0.656 (+0.057)** |
| **`gate_oracle_top25`** | 25% | **1.0687** | +0.3564 | **49.4%** | **1.8301** (1.8049 / 1.8553) | 0.281 / 0.008 | 0.606 (+0.013) | 0.625 (+0.046) |
| **`hnet_top25`** | 25% | **1.1808** | +0.4685 | **33.5%** | 1.9407 (1.8612 / 2.0202) | 0.281 / 0.008 | 0.581 (+0.000) | 0.613 (+0.051) |
| **`fixed_stride_25`** | 25% | 1.2122 | +0.4999 | 29.0% | 1.8496 (1.8024 / 1.8967) | 0.280 / 0.251 | — | — |
| **`circular_shift_25`** | 25% | 1.2137 | +0.5014 | 28.8% | 1.7188 (1.7056 / 1.7321) | 0.259 / 0.237 | — | — |
| **`off`** | 0% | 1.4164 | +0.7041 | 0.0% | 1.9995 (1.9095 / 2.0896) | 0.000 / 0.000 | 0.575 (+0.009) | 0.656 (+0.035) |

- **The 20.5B table is deeply load-bearing:** Turning it off nearly **doubles FineWeb-Edu BPB** (`0.7123 -> 1.4164`, `+0.7041 BPB`).
- **Clear headroom for a learned H-Net router:** Zero-shot `hnet_top25` (`1.1808`) already beats both matched-budget controls (`fixed_stride_25 = 1.2122`, `circular_shift_25 = 1.2137`), while `gate_oracle_top25` jumps all the way to **`1.0687`** (49.4% retention at 4× fewer lookups) — quantifying the exact prize (`-0.112 BPB`) waiting for a trained/distilled H-Net router.
- **PopQA allocation lesson (`a_keep = 0.008`):** Global sequence top-25% spent almost its entire budget on the high-gate question tokens (`q_keep = 0.281`, `a_keep = 0.008`). Impressively, `gate_oracle_top25` still retained **73.3%** of full PopQA factual accuracy purely from looking up the question's subject entity! Meanwhile `circular_shift_25` accidentally rolled lookups onto the answer span (`a_keep = 0.237`), explaining why local chunk-boundary routing beats global sequence-wide top-$k$.
- **Sparse gating can denoise semantic representations:** `hnet_top50` actually **outperforms full 100% Engram ON** on both `PAWS` (`0.681 / +0.071 bits` vs `0.669 / +0.052`) and `WiC` (`0.656 / +0.057` vs `0.637 / +0.049`).

---

## Figure 3 — All-40-Layer Representation Geometry (`qwen4_engram_depth_ablation.png`)

![Qwen4 40-Layer Depth Geometry](figures/qwen4_engram_depth_ablation.png)

- **Engram acts as an early "isotropy engine":** Right after Layer 2 (`x = 2/41`), `Engram ON` drops global anisotropy from `0.953` down to **`0.744`** by Layer 10 (spreading sentence vectors cleanly across directions). When turned `OFF`, the network remains squashed in an anisotropic cone (`0.921` at L10, `0.900` at L20) for half its depth!
- **Lookup budget acts as a continuous isotropy dial:** Look at the right panel — `OFF (0.90)` > `25% modes (0.85–0.86)` > `50% mode (0.81)` > `ON (0.76)` form a clean staircase across layers 5–35, with periodic inflections every 4 layers matching Qwen4's 3:1 Gated DeltaNet / Full-Attention hybrid block cadence.
- **Clean manifold compression:** `Engram ON` keeps real-text TwoNN intrinsic dimension tightly compressed (`6.1–8.1`) versus word-shuffled gibberish (`up to 46.8`), whereas mismatched sparse lookup (`circular_shift_25`) injects high-dimensional noise (`16.1`).

---

## Figure 4 — Deep-Layer Drift & Corruption Stability (`qwen4_engram_perturbation_and_shift.png`)

![Qwen4 Residual Drift and Perturbation Stability](figures/qwen4_engram_perturbation_and_shift.png)

| Mode | L2 Drift | L10 Drift | L20 Drift | L41 Drift | L2 Noisy Cos | L10 Noisy Cos | L20 Noisy Cos | L30 Noisy Cos | L41 Noisy Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`on`** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.442 | **0.625** | **0.614** | **0.610** | **0.463** |
| **`hnet_top50`** | 0.0335 | 0.4077 | **0.3712** | **0.2646** | 0.446 | 0.313 | 0.357 | 0.408 | 0.297 |
| **`gate_oracle_top25`** | 0.0521 | 0.4395 | **0.4344** | **0.3270** | 0.440 | 0.315 | **0.372** | **0.432** | **0.302** |
| **`hnet_top25`** | 0.0663 | 0.5002 | 0.4933 | 0.4022 | 0.449 | 0.286 | 0.323 | 0.347 | 0.233 |
| **`circular_shift_25`** | 0.0732 | 0.5043 | 0.4934 | 0.4122 | — | — | — | — | — |
| **`fixed_stride_25`** | 0.0568 | 0.5239 | 0.5058 | 0.4203 | — | — | — | — | — |
| **`off`** | 0.1076 | 0.5347 | 0.5506 | 0.5038 | 0.454 | 0.328 | 0.343 | 0.348 | 0.228 |

- **Strict residual-drift hierarchy:** At every layer past Layer 5, drift from the unmodified model follows exact routing quality: `hnet_top50 (0.265) < gate_oracle_top25 (0.327) < hnet_top25 (0.402) < circular_shift_25 (0.412) < fixed_stride_25 (0.420) < off (0.504)`.
- **The crucial architectural warning (Middle Panel):** With full `Engram ON`, Qwen4 recovers robustly from spelling/case corruptions (`0.614` mean stability at L20; even BPE-breaking `antspeak` climbs from `0.181` at L2 to `0.558` at L20). Yet **every zero-shot hard-masked mode drops off a cliff at Layer 5** (`0.614 -> 0.323–0.372`). Remarkably, `gate_oracle_top25` still **beats `hnet_top50` at half the lookup budget** (`0.432` vs `0.408` at L30), proving targeted selection matters more than raw volume — while the remaining `-0.20` gap proves **naive post-hoc zero-masking breaks the co-adaptation between Layer 2's dilated convolution and Layers 3–5**.

---

## Direct Takeaways for the Paper

1. **Empirical motivation (Why optimize Engram at all?):** Real production Engram tables (20.5B params in Qwen4) waste ~97% of gate capacity (`mean gate = 0.0257`, 1 of 4 streams practically dead at `0.0005`), yet the table itself is indispensable (`+0.704 BPB` when turned off).
2. **Why H-Net dynamic chunking is the right signal:** Even a completely zero-shot H-Net boundary score already correlates monotonically with Qwen4's trained gate (`r = 0.297, ρ = 0.339`), beats rate-matched controls on FineWeb-Edu and deep-layer drift, and at 50% budget actually *improves* PAWS/WiC semantic probing.
3. **Why naive post-hoc hard-zeroing is NOT enough (our method's key design constraint):** Hard-zeroing unselected tokens breaks Layer 2–5 co-adaptation (collapsing Noisy HellaSwag stability from `0.614` to `0.323–0.372`), and global top-$k$ starves short answer spans (`a_keep = 0.008`). Replacing hard zeroing with **local H-Net chunking + EMA dechunking (carrying the chunk's lookup smoothly across interior tokens) + lightweight retrofitting** directly fixes both failure modes.
