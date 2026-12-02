# 1. One Python package, checked by uv, Ruff and mypy

**Decision:** training, inference and the API live in one package, `sentinelml`.
Dependencies are locked with uv. Ruff handles formatting and linting, and mypy
runs in strict mode.

**Why:** a shared package lets training and inference use the same feature code,
which reduces training/serving skew. A lock file makes installs reproducible.

**Trade-off:** container images could carry dependencies they do not need. When
the images are built, optional dependency groups can keep them separate.
