# Colab Notebooks (`notebooks/`)

| Notebook | Purpose |
| :--- | :--- |
| `notebooks/engram_a100_lab.ipynb` | Single-A100 Colab lab notebook: clones/pulls the GitHub repo, fetches pinned upstream baseline repos into `third_party/`, exposes the core editable modules via `%%writefile src/...` cells for live debugging, runs `pytest`, prepares byte-matched data, and executes GPU RAM + lookup-bandwidth benchmarks. |
