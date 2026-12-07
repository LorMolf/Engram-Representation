# Official Meta `facebook/blt-1b` Byte-Level Engram Audit & Cross-Granularity Synthesis (`Qwen4` vs. `BLT-1B`)

> [!IMPORTANT]
> **Live verified run on official Meta `facebook/blt-1b`** (`4.07B` total parameters: `1.0B` local/global transformer + **`3.072B` across 6 byte hash n-gram tables**, $n \in \{3, 4, 5, 6, 7, 8\}$, `500,002 × 1024` each = `6.14 GB` BF16). Executed on NVIDIA T4 via verbatim `third_party/blt` with bundled `entropy_model/consolidated.pth` (`2,109.6s` total wall time; raw JSON at [blt_engram_audit.json](blt_1b_engram_audit.json)).

![BLT-1B 6-Order Byte Hash Engram Overview](figures/blt_1b_engram_overview.png)

---

## 1. The Core ICML / ACL Thesis: Token-Level Gated Engram vs. Byte-Level Un-Gated Engram

Testing **two authentic first-party open-weight Engram LLMs** across opposite granularities — **token-level context-gated `Qwen/Qwen4-35B-A3B-FP8`** (Layer-2, `20.5B` bigram+trigram LUT) and **byte-level un-gated `facebook/blt-1b`** (Layer-0, `3.07B` 6-order byte hash LUT) — uncovers a unified architectural principle that neither model alone could prove:

| Dimension | Token-Level Gated Engram (`Qwen/Qwen4-35B-A3B-FP8`) | Byte-Level Un-Gated Engram (`facebook/blt-1b`) | Paper Takeaway |
| :--- | :--- | :--- | :--- |
| **Table Structure & RAM** | 16 heads (2–3-grams) at Layer 2 (`20.48 GB` FP8) | 6 tables ($n=3\dots 8$, `500,002 × 1024`) at Layer 0 (`6.14 GB` BF16) | Both carry >35–75% of total parameter count in static n-gram tables |
| **How Tables Enter Stream** | **Context-gated** 4-stream signed-$\sqrt{\cdot}$ sigmoid ($\bar{\alpha} = 0.0257$) + ShortConv | **Un-gated additive sum** directly onto raw byte embeddings at Layer 0 | **Gating controls zero-shot lookup-skipping tolerance** |
| **Effect of Turning Table OFF** | FineWeb BPB `0.712 → 1.416` (`+0.704`) | FineWeb BPB `0.821 → 3.775` (`+2.954`); 5-task acc **`49.2% → 32.4%` (`-16.8 pts`)** | Static n-gram memory is deeply load-bearing in both families |
| **4-Bit / 2-Bit Table Quantization** | `INT4` (`10.24 GB`): `+0.0016` EN BPB; `INT2`: `+0.0052` EN BPB | `INT4` (`1.54 GB`, 4× smaller): `+0.0020` EN BPB, **`49.2% == 49.2%`** 5-task parity (`ARC +1.0 pt`); `INT2` (`0.77 GB`, 8× smaller): `+0.0144` EN BPB & beats BF16 on GSM8K (`0.8511` vs `0.8529`) | **Extreme bit-width compressibility is universal across token & byte Engram tables** |
| **Zero-Shot 25% Sparse Lookup + Dechunking** | Trained 131K H-Net + EMA retains **~92% of gain** (`0.7625` EN BPB; beats `on` on PopQA `1.7418` vs `1.7748`) | Un-gated Layer-0 sum jumps to `2.56–2.92` BPB (though forward-fill rescues `-0.49` to `-0.68` BPB over hard zeroing) | **Dynamic boundary skipping works zero-shot ONLY when the table is context-gated; un-gated Layer-0 tables require explicit gating/adaptation or order pruning** |
| **Cross-Script Robustness (`Chinese ZH`)** | Trained EN H-Net router transfers zero-shot to Chinese (`r = +0.878`, `ZH 1.202` at 25% EMA) | `SpaceByte` collapses on Chinese (`3.5%` stream / `0.57%` XWinograd-ZH lookup, `4.25` BPB, `51.0%` XWinograd-ZH), while dynamic `BLT Patch EMA+INT4` holds **`59.0%` XWinograd-ZH** (`98.3%` of full `60.0%`) | **Delimiter heuristics fail catastrophically on non-space scripts; dynamic learned/entropy boundaries generalize** |

---

## 2. Headline Finding #1: Script-Dependent Byte N-Gram Order Physics ($n = 3 \dots 8$)

Each byte n-gram order table in `facebook/blt-1b` consumes **`1.02 GB`** BF16 (`512M` parameters) and **`2.0 KB / UTF-8 byte`** of lookup bandwidth. Activating orders cumulatively from `none` through $n \le 8$ reveals clean linguistic structure:

| Active Byte N-Gram Orders | Table RAM (BF16) | FineWeb EN BPB (% Gain) | Chinese ZH BPB (% Gain) | Python Code BPB (% Gain) |
| :--- | ---: | ---: | ---: | ---: |
| `none` (all 6 tables OFF) | 0.00 GB | 3.7999 (0.0%) | 4.2118 (0.0%) | 3.2331 (0.0%) |
| `n <= 3` (1 table) | 1.02 GB | 2.6184 (39.6%) | **2.1545 (76.2%)** | 2.0283 (46.7%) |
| `n <= 4` (2 tables) | 2.05 GB | 1.5498 (75.4%) | 1.7121 (92.6%) | **0.9149 (89.8%)** |
| `n <= 5` (3 tables) | 3.07 GB | 1.0406 (92.4%) | 1.5708 (97.9%) | 0.7325 (96.9%) |
| **`n <= 6` (4 tables)** | **4.10 GB** | **0.8840 (97.7%)** | **1.5299 (99.4%)** | **0.6859 (98.7%)** |
| `n <= 7` (5 tables) | 5.12 GB | 0.8310 (99.5%) | 1.5149 (99.9%) | 0.6667 (99.4%) |
| `n <= 8` (all 6 tables) | 6.14 GB | 0.8146 (100.0%) | 1.5132 (100.0%) | 0.6519 (100.0%) |

**Why the curves bend at different $n$ across scripts (direct ACL/NLP grounding):**
- **Chinese (`ZH`):** Every Hanzi character is encoded in **exactly 3 UTF-8 bytes**. The single `n=3` table therefore acts as a direct character-identity lookup table, capturing **76.2%** of the entire 3.07B parameter gain in `1.02 GB`, and `n <= 6` (character bigrams) captures **99.4%**.
- **Python Code (`MBPP`):** Indentation (`    `), short keywords (`def `, `for `, `if `), and punctuation delimiters are 3–4 bytes long, so `n <= 4` captures **89.8%** of total gain.
- **English Prose (`FineWeb-Edu`):** Average English stems/subwords span 4–6 bytes, driving steady gains through `n=5, 6` (**97.7%** at `n <= 6`).
- **Practical compression takeaway:** Dropping $n \in \{7, 8\}$ saves **33% of RAM & lookup bandwidth** (`6.14 → 4.10 GB`) for `< 0.017` BPB on Chinese and `< 0.034` BPB on Code — and stacked with **INT4 (`1.02 GB` total = 6× smaller)** requires zero retraining.

---

## 3. Headline Finding #2: Full 16-Mode Causal Routing, Quantization, & Downstream Accuracy

### Multi-Domain BPB & PopQA (`MAX_POPQA = 128`, `EN = 24,512` bytes, `ZH = 12,256` bytes, `CODE = 8,323` bytes, `MATH = 11,749` bytes)

| Mode | Table RAM | Lookup Rate (EN / ZH) | FineWeb EN | Chinese ZH | Python Code | GSM8K Math | PopQA All (Rare / Pop) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `on` (Full BF16) | 6.14 GB | 1.000 / 1.000 | **0.8209** | **1.5132** | **0.6519** | 0.8529 | **1.5000** (1.528 / 1.472) |
| **`int4_all` (4× smaller)** | **1.54 GB** | 1.000 / 1.000 | **0.8229** | **1.5178** | **0.6529** | 0.8536 | 1.5395 (1.572 / 1.507) |
| **`int2_all` (8× smaller)** | **0.77 GB** | 1.000 / 1.000 | 0.8353 | 1.5361 | 0.6553 | **0.8511** | 1.5432 (1.557 / 1.530) |
| `blt_patch_zero` | 6.14 GB | 0.258 / 0.656 | 3.3984 | 2.8125 | 2.9015 | 2.8924 | 3.9866 (3.953 / 4.020) |
| `blt_patch_ffill` / `ema` | 6.14 GB | 0.258 / 0.656 | 2.9090 | **2.5838** | 2.3125 | 2.5271 | 3.3032 (3.303 / 3.304) |
| `blt_patch_ema_int4` | 1.54 GB | 0.258 / 0.656 | 2.9218 | 2.5941 | 2.3359 | 2.5421 | **3.2995** (3.288 / 3.311) |
| `spacebyte_zero` | 6.14 GB | 0.191 / **0.035** | 3.4100 | 4.1736 | 2.3645 | 2.7715 | 4.3075 (4.318 / 4.297) |
| `spacebyte_ffill` | 6.14 GB | 0.191 / **0.035** | 2.8403 | 4.2656 | 2.1392 | 2.1997 | 3.6768 (3.563 / 3.791) |
| `spacebyte_ema_int4` | 1.54 GB | 0.191 / **0.035** | 2.8619 | 4.2526 | 2.1420 | 2.2125 | 3.6531 (3.524 / 3.782) |
| `hnet_zero_25` | 6.14 GB | 0.263 / 0.667 | 3.3947 | 3.6589 | 2.6159 | 2.8023 | 4.1738 (4.170 / 4.177) |
| `hnet_zero_ffill_25` | 6.14 GB | 0.263 / 0.667 | 2.7690 | 2.9208 | **1.8344** | 2.1916 | 3.4105 (3.507 / 3.314) |
| `hnet_zero_ema_25_int4` | 1.54 GB | 0.263 / 0.667 | 2.9639 | 4.0139 | 2.0856 | 2.3519 | 3.6212 (3.621 / 3.621) |
| `fixed_stride_ffill_25` | 6.14 GB | 0.250 / 0.250 | **2.5608** | 3.5296 | 2.0159 | **2.1532** | 3.5126 (3.436 / 3.589) |
| `random_causal_ffill_25` | 6.14 GB | 0.246 / 0.245 | 2.5876 | 3.7069 | 2.0289 | 2.2089 | 3.5255 (3.519 / 3.532) |
| `off` (0% tables) | 0.00 GB | 0.000 / 0.000 | 3.7747 | 4.2118 | 3.2331 | 3.1998 | 4.5890 (4.612 / 4.566) |

### Downstream Benchmark Transfer (`acc_norm`, `MAX_MC = 100` per task)

| Mode | Table RAM | HellaSwag Clean | Noisy HS (Drop) | Noisy HS (AntSpeak) | ARC-Challenge | XWinograd-ZH | 5-Task Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `on` (Full BF16) | 6.14 GB | **55.0%** | **50.0%** | **42.0%** | 39.0% | **60.0%** | **49.2%** |
| **`int4_all` (4× smaller)** | **1.54 GB** | **55.0%** | 49.0% | **42.0%** | **40.0%** | **60.0%** | **49.2%** |
| `fixed_stride_ffill_25` | 6.14 GB | 39.0% | 34.0% | 28.0% | 24.0% | 53.0% | 35.6% |
| `blt_patch_ema_int4` | 1.54 GB | 30.0% | 31.0% | 28.0% | 20.0% | **59.0%** | 33.6% |
| `hnet_zero_ema_25_int4` | 1.54 GB | 34.0% | 34.0% | **34.0%** | 14.0% | 51.0% | 33.4% |
| `blt_patch_zero` | 6.14 GB | 37.0% | 30.0% | 25.0% | 17.0% | 54.0% | 32.6% |
| `off` (all 6 tables OFF) | 0.00 GB | 35.0% | 35.0% | 24.0% | 16.0% | 52.0% | 32.4% |
| `spacebyte_ema_int4` | 1.54 GB | 30.0% | 27.0% | 32.0% | 15.0% | 51.0% | 31.0% |

### Live Wall-Clock CPU → GPU Sparse Gather Latency (`2,048` UTF-8 bytes × 6 BF16 tables)

| Byte Lookup Rate | Queried Bytes | Bandwidth (`KB / UTF-8 byte`) | Measured CPU Gather + PCIe Latency | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `100.0%` | 2,048 | 12.00 KB/B | 21.06 ms | 1.00× |
| `50.0%` | 1,024 | 6.00 KB/B | 10.58 ms | **1.99×** |
| `25.0%` | 512 | 3.00 KB/B | 5.89 ms | **3.58×** |
| `12.5%` | 256 | 1.50 KB/B | 3.05 ms | **6.90×** |
