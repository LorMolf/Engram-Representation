# Setup Launchers (`scripts/setup/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/setup/fetch_baselines.sh` | `setup.fetch_baselines` | Clone pinned upstream repositories (`hnet`, `blt`, `Engram`) into `third_party/`. |
| `scripts/setup/setup_uv_env.sh` | `setup.setup_uv_env` | Provision isolated per-model `uv` virtual environments under `.venvs/<UV_ENV>` (`base`, `qwen4`, `blt`, or `all`). |

Example:
```bash
UV_ENV=all bash scripts/setup/setup_uv_env.sh
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh
```
