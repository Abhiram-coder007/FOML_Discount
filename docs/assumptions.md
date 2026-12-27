# Decision problem and assumptions (step 2)

These are assumed values, not facts from the data. Retain them as the conservative scenario for step 8; stress-test alternative lift assumptions and margins in step 9.

- Decision: for each session, offer 0%, 5%, 10% or 15% discount.
- Order value V = 100 (arbitrary units; only scales profit).
- Margin m = 0.30. Test 0.20 to 0.50.
- Lift: p_d = min(1, p + k_d * p * (1 - p)), with k = 0.15, 0.28, 0.38 for 5%, 10%, 15%.
- Expected profit: p_d * V * (m - d).
- The personalized rule maximizes this assumed expected profit over the four discount levels. Ties favor the smaller discount. The observed Revenue label is not a factual outcome under alternative discounts, so the policy comparison uses simulated expected purchases and profit, not observed counterfactual outcomes. At the conservative margin and lift values, positive discounts cannot increase expected profit, so no discount is optimal (ties at p=0).
- Timing: the offer is made near the end of a session. Durations and page counts are
  full-session totals, so results are optimistic for an earlier offer.
- PageValues is excluded from the main model (leakage risk).

## Sensitivity analysis (step 9)

- Margins: 0.20, 0.30, 0.40, 0.50. Order values: 50, 100, 200 arbitrary units. With a constant order value across discounts, changing V scales absolute profit but cannot change the optimum or percentage gain.
- Lift scales: zero (0x), conservative (1x, the original k), moderate (2x), and strong (4x). These are hypothetical stress-test scenarios, not fitted or empirical discount effects.
- Response shapes: the original capped quadratic lift and an alternative odds-multiplier model, p_d = p(1+k_d)/(1+k_d*p). The latter multiplies baseline purchase odds by 1+k_d and remains bounded without clipping.
- Matched scenarios optimize and evaluate with the same assumptions. Personalized profit is then at least as high as any fixed policy by construction, not by empirical evidence.
- Mismatch scenarios choose discounts under one assumed strength/shape and evaluate the fixed choices under a different hypothetical response (at V=100). Compare to no discount, the best fixed policy under evaluation assumptions, and the hypothetical oracle optimizing under those assumptions. Report losses as well as wins; scenario counts do not represent real-world probabilities.
