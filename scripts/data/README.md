# Data Launchers (`scripts/data/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/data/prepare_streams.sh` | `data.prepare_streams` | Export byte-matched FineWeb-Edu stream and off-the-shelf diagnostic JSONL splits to `.cache/data`. |

Example:
```bash
STREAM_BYTES=5000000 MAX_EVAL_ROWS=500 bash scripts/data/prepare_streams.sh
```
