# Pinned Upstream Baselines (`third_party/`)

Holds `baselines.json`, pinning exact GitHub URLs and verified commit SHAs for all 19 upstream baseline and evaluation repositories (`core`, `compression`, and `eval` groups).

- **Input:** `third_party/baselines.json`
- **Command:** `GROUPS=core bash scripts/setup/fetch_baselines.sh` (or `GROUPS=all`)
- **Output:** Verbatim upstream clones and configs under `third_party/<repo>/` (gitignored).
