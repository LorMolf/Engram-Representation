# Setup Package (`src/setup/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m setup.fetch_baselines` | Clone pinned official upstream baseline repositories (`hnet`, `blt`, `Engram`) into `third_party/` verbatim. |
| `python -m setup.setup_uv_env` | Provision isolated per-model `uv` virtual environments under `.venvs/<env>` (`base`, `qwen4`, `blt`, or `all`). |
