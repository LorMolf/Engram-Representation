# Setup Launchers (`scripts/setup/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/setup/fetch_baselines.sh` | `setup.fetch_baselines` | Clone pinned upstream baseline repos into `third_party/`. |

Example:
```bash
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh
```
