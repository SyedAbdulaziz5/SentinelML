# 3. One implementation of card history features

**Decision:** calculate card history with one vectorized function, limited to 30 days
and to strictly earlier transactions. Both training and inference use it.

**Why:** separate training and serving code for such features is a common source of
silent errors. The 30-day limit means a live request needs only recent rows. Amounts are
added as whole thousandths, so totals are exact whichever other rows are present.

**Evidence:** on the default synthetic dataset, an untuned gradient boosting model had a
validation PR-AUC of about 0.21 without history features and 0.49 with them (three
seeds, fraud rate 0.029). This was an exploratory check on invented fraud patterns that
include card testing bursts, which favor such features. It is not a project result.

**Trade-off:** each live prediction needs the card's recent transactions.
