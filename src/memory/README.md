# Memory Bridge Package (`src/memory/`)

| Command / Module | Purpose |
| :--- | :--- |
| `memory.hnet_engram_bridge` | Thin boundary-gating bridge coupling verbatim upstream `Engram` (`MultiHeadEmbedding`, `ShortConv`, signed-sqrt gate) with verbatim upstream `ConceptMoE` / `H-Net` dynamic chunking (`ChunkModule`, `DechunkModule`) plus non-learned rate-matched controls. |
