# Launchers (`scripts/`)

Thin bash launchers mirroring `src/`. Every launcher sources `scripts/environment.sh`, exposes editable `NAME=${NAME:-default}` variables, and executes one Python module.

- [setup/](setup/README.md): Clone pinned upstream baseline repositories.
- [data/](data/README.md): Export byte-matched streams and diagnostic benchmarks.
- [evaluation/](evaluation/README.md): Run RAM and lookup-bandwidth profiling.
