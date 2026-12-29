# Memory Bridge Package (`src/memory/`)

| Command / Module | Purpose |
| :--- | :--- |
| `memory.hnet_engram_bridge` | Thin boundary-gating bridge coupling verbatim upstream `Engram` (`MultiHeadEmbedding`, `ShortConv`, signed-sqrt gate) with verbatim upstream `ConceptMoE` / `H-Net` dynamic chunking (`ChunkModule`, `DechunkModule`) plus non-learned rate-matched controls. |
| `memory.official_hnet` | Verbatim loader and helpers for official `goombalab/hnet` (`third_party/hnet`) `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, `load_balancing_loss`, and batched `step_dechunk_layer` for KV-cached stepwise decoding (`B >= 1`). |
