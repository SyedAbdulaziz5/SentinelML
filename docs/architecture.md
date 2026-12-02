# Architecture

This is the **planned** design. Only the parts marked "built" exist today.

```mermaid
flowchart LR
    subgraph Offline[Training]
        D[Synthetic or IEEE-CIS data] --> V[Validate and split by time]
        V --> F[Fit features on training data]
        F --> T[Train and compare models]
        T --> M[MLflow tracking and registry]
    end
    subgraph Online[Serving]
        UI[Next.js dashboard] --> API[FastAPI]
        API --> P[(PostgreSQL)]
        API --> Q[SQS queue]
        Q --> W[Worker]
        W --> P
    end
    M -- approved model --> API
    M -- approved model --> W
    P --> E[Evidently monitoring]
    E --> P
```

## Principles

- Training and inference share the same feature code and saved pipeline.
- Data is split by time, and preprocessing is fitted on training data only.
- Training a model never promotes it. Promotion needs evaluation gates and approval.
- Data drift is reported separately from performance, which needs real labels.
- PostgreSQL holds application state. Models and reports go to artifact storage.

## Repository layout

| Path | Purpose | Status |
|---|---|---|
| `src/sentinelml/` | Python package; configuration, logging, data and features so far | Built |
| `configs/` | Synthetic dataset settings | Built |
| `tests/` | Python tests | Built |
| `compose.yaml` | Local services; PostgreSQL so far | Built |
| `docs/decisions/` | Records of important choices | Built |
| `frontend/` | Next.js dashboard | Planned |
| `infra/` | Terraform for AWS | Planned |
