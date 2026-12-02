# Feature engineering

Training and inference call the same function, `build_features`. Training passes many
rows. Live scoring will pass one row and that card's transactions from the previous 30
days. A test checks that both give exactly the same values.

```bash
uv run sentinelml-features data/datasets/<dataset-id>          # for tree models
uv run sentinelml-features data/datasets/<dataset-id> --scale  # for linear models
```

## Features (schema version 1.0.0)

| Feature | Meaning |
|---|---|
| `amount_log` | log(1 + amount) |
| `hour_sin`, `hour_cos` | Time of day in UTC, so that 23:59 is close to 00:00 |
| `card_count_1h`, `_24h`, `_30d` | The card's earlier transactions in each period |
| `hours_since_last` | Hours since the card's last transaction |
| `amount_vs_card_mean` | Amount compared with the card's 30-day mean, in logs |
| `new_device`, `new_email`, `new_region` | Value not seen on this card in 30 days |
| Six category columns | Product, network, card type, region, email domain, device |

Names, order, types and bounds are defined in `src/sentinelml/features/definitions.py`.
A test fails if they change without a new version number.

## Preventing leakage

- History uses only transactions **strictly earlier** than the one being scored.
- Labels are never used to build features.
- Medians, scales and categories are learned from the training split only.
- Tests change future transactions and labels, and check that features do not move.

Validation and test rows may use earlier splits as history, as production would.

## Preprocessing

- **Numbers:** missing values become the training median, plus a column that marks them
  as missing. Scaling is optional.
- **Categories:** one-hot encoded. A missing value is its own category. Values with
  fewer than 50 training rows are grouped together.
- **Unknown categories:** scored without failing, and named by `unknown_categories` so
  that callers can record them. The model has no knowledge of such values.

## Invalid input

Single transactions are checked by `TransactionRecord`. Missing or unexpected fields,
wrong types, invalid or timezone-free timestamps and out-of-range amounts are rejected.
Nothing is converted or filled in silently. Optional fields may be null but must be sent.

## Left out on purpose

- `card_id` as a model input: the model could memorize cards. It is used only to find history.
- The raw amount: `amount_log` carries the same order and suits linear models better.
- Day of week: synthetic data has no weekly cycle, and IEEE-CIS dates are not real.

## Limitations

- The first 30 days of a dataset have incomplete history, so counts there are too low.
- In IEEE-CIS, `card_id` may cover several cards, which makes history less precise.
- Card history needs a database lookup for each live transaction (Phase 6).

## Saved artifacts

Pipelines are saved with a checksum, the feature schema version and library versions.
Loading fails if any of these do not match. joblib files can run code when loaded, so
load only artifacts from storage you control.
