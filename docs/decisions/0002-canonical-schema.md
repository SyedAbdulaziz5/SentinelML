# 2. One small schema for both data sources

**Decision:** map synthetic and IEEE-CIS data to the same ten inputs and one label.
Leave out the anonymized IEEE-CIS columns (V, C, D, M and `id_*`).

**Why:** the model must score live requests. A caller cannot supply a column whose
meaning is unknown. A shared schema also gives both sources the same feature,
training and serving code.

**Trade-off:** results on IEEE-CIS will probably be well below competition scores,
which use the anonymized columns. They should not be compared with that leaderboard.
