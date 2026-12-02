# SentinelML

[![CI](https://github.com/SyedAbdulaziz5/SentinelML/actions/workflows/ci.yml/badge.svg)](https://github.com/SyedAbdulaziz5/SentinelML/actions/workflows/ci.yml)

A transaction fraud detection platform covering the machine learning lifecycle:
data, training, evaluation, serving, monitoring and controlled model promotion.

> **Status: early development.** The foundation, data pipeline and feature
> engineering are in place. There is no trained
> model yet, so there are no results to report.

This is a demonstration and research project. It is not a real banking decision
system and must not be used with real customer financial data.

## Roadmap

- [x] Project foundation and CI
- [x] Data generation, ingestion and validation
- [x] Feature engineering
- [ ] Model training, comparison and MLflow tracking
- [ ] Evaluation, decision thresholds and SHAP explanations
- [ ] FastAPI inference service with PostgreSQL
- [ ] Asynchronous processing with SQS
- [ ] Risk operations dashboard
- [ ] Model registry, retraining, promotion and rollback
- [ ] Drift and performance monitoring with Evidently
- [ ] ML operations dashboard
- [ ] Full Docker stack and Terraform for AWS
- [ ] Hardening and end-to-end tests
- [ ] IEEE-CIS results and first release

The planned design is described in [docs/architecture.md](docs/architecture.md).

## Development

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env
uv sync
docker compose up -d --wait
```

Create a labeled synthetic dataset, checked and split by time:

```bash
uv run sentinelml-data prepare
```

See [docs/data-pipeline.md](docs/data-pipeline.md) for the individual steps, drift
scenarios and the IEEE-CIS dataset, and
[docs/feature-engineering.md](docs/feature-engineering.md) for the model inputs.

Run the same checks as CI:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

Stop the database with `docker compose down`. Add `-v` to delete its data too.

## License

[MIT](LICENSE)
