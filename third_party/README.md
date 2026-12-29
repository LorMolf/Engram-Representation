# Pinned Upstream Repositories (`third_party/`)

Holds `baselines.json`, pinning exact GitHub URLs and commit SHAs for the three verbatim upstream repositories (`hnet`, `blt`, `Engram`).

- **Input:** `third_party/baselines.json`
- **Command:** `BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh`
- **Output:** Verbatim upstream clones under `third_party/<repo>/` (gitignored).
