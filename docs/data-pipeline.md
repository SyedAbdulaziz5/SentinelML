# Data pipeline

```mermaid
flowchart LR
    S[Synthetic generator] --> C[Canonical schema]
    K[IEEE-CIS files] --> C
    C --> V[Validate] --> Q[Quality checks] --> P[Split by time] --> E[Explore training split]
```

## Commands

`prepare` runs every step. Each step also runs on its own:

```bash
uv run sentinelml-data prepare
uv run sentinelml-data ingest
uv run sentinelml-data validate data/datasets/<dataset-id>
uv run sentinelml-data quality data/datasets/<dataset-id>
uv run sentinelml-data split data/datasets/<dataset-id>
uv run sentinelml-data explore data/datasets/<dataset-id>
```

Each dataset is stored in `data/datasets/<source>-<fingerprint>/`. The fingerprint is
a SHA-256 hash of the content, so the same data always gets the same ID. Loading a
dataset or split checks the fingerprint and fails if the data was changed. Nothing in
`data/` is committed to Git.

## Schema

Both sources produce the columns defined in `src/sentinelml/data/schema.py`.
Validation reports every problem at once and never converts or repairs values.

| Column | Synthetic | IEEE-CIS |
|---|---|---|
| `transaction_id` | generated | `TransactionID` |
| `event_time` | generated | `TransactionDT` (see below) |
| `amount` | generated | `TransactionAmt` |
| `product_category` | readable names | `ProductCD` codes |
| `card_id` | one per card | `card1`, which may be shared by several cards |
| `card_network` | generated | `card4` |
| `card_type` | generated | `card6` |
| `billing_region` | generated | `addr1` |
| `email_domain` | generated | `P_emaildomain` |
| `device_type` | generated | `DeviceType`, often missing |
| `is_fraud` | generated | `isFraud` |

Category values differ between sources, so a model is trained for one source only.

## Splitting

The oldest 70% of rows is for training, the next 15% for validation and the newest
15% for testing. Transactions with the same timestamp stay together. A card can appear
in more than one split, as it would in production. Exploration reads only the training
split, so modeling choices are not influenced by later data.

## Synthetic data

**The patterns are invented. Results on this data say nothing about real fraud.**

Settings are in `configs/synthetic.toml`. Fraud follows three patterns: account
takeover, card testing in short bursts, and "stealth" fraud that copies the card's
normal behavior. Some legitimate purchases are made to look unusual. This overlap
means no model can be perfect.

Known simplifications: cards do not change over time, there are no weekly or seasonal
cycles, labels are always correct and available at once, and there are no merchants.

To create a drift scenario, set `drift` to `high_value_surge`, `shifted_hours`,
`device_change` or `unfamiliar_categories`. It affects the last 15% of days by default
and does not change labels.

Tests use `configs/ci.toml`, a 5,000-row dataset whose fingerprint is checked.

## IEEE-CIS data

**Not yet run on the real files.** The loader is tested on small handmade files with
the same layout.

1. Sign in to Kaggle, open the
   [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) competition,
   and read and accept its rules.
2. Download `train_transaction.csv` and `train_identity.csv`.
3. Put them in `data/raw/ieee-cis/`.
4. Run `uv run sentinelml-data prepare --source ieee-cis`.

Things to know:

- The Kaggle test files have no labels, so they are not used.
- `TransactionDT` counts seconds from an undisclosed moment. The loader adds an
  arbitrary start date. Order and daily cycles are kept, but dates and clock hours are
  not real.
- Most columns are anonymized and are left out. See
  [decision 2](decisions/0002-canonical-schema.md).
