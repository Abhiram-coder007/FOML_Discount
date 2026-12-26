# Decision problem and assumptions (step 2)

These are assumed values, not facts from the data. Confirm or change them.

- Decision: for each session, offer 0%, 5%, 10% or 15% discount.
- Order value V = 100 (arbitrary units; only scales profit).
- Margin m = 0.30. Test 0.20 to 0.50.
- Lift: p_d = min(1, p + k_d * p * (1 - p)), with k = 0.15, 0.28, 0.38 for 5%, 10%, 15%.
- Expected profit: p_d * V * (m - d).
- Timing: the offer is made near the end of a session. Durations and page counts are
  full-session totals, so results are optimistic for an earlier offer.
- PageValues is excluded from the main model (leakage risk).
