"""Step 8: simulated discount policies on calibration out-of-fold probabilities."""
import numpy as np
import pandas as pd

from data import ROOT


# Conservative scenario from docs/assumptions.md, unchanged.
DISCOUNTS = np.array([0.00, 0.05, 0.10, 0.15])
ORDER_VALUE = 100.0
MARGIN = 0.30
LIFT = np.array([0.00, 0.15, 0.28, 0.38])


def load_oof():
    """Read the selected method's OOF probabilities; no purchase labels needed."""
    results = ROOT / "results"
    calibration = pd.read_csv(results / "calibration.csv")
    selected = calibration[calibration.selected.astype(str).str.lower() == "true"]
    if len(selected) != 1 or selected.iloc[0].model != "weighted RF":
        raise ValueError("Expected one selected calibration method for weighted RF")
    method = selected.iloc[0].method
    column = f"Weighted RF - {method}"
    oof = pd.read_csv(results / "calibration_oof.csv", usecols=["session_index", column])
    if oof.empty or oof.session_index.isna().any() or not oof.session_index.is_unique:
        raise ValueError("Expected nonempty OOF predictions with unique sessions")
    return oof.session_index.to_numpy(), oof[column].to_numpy(dtype=float), method


def purchase_probabilities(p, lift=LIFT):
    """One row per session, one column per discount: p_d = min(1, p+k_d*p*(1-p))."""
    p = np.asarray(p, dtype=float)
    lift = np.asarray(lift, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Purchase probabilities must be a nonempty 1D array in [0, 1]")
    if lift.shape != DISCOUNTS.shape or not np.isfinite(lift).all() or lift[0] != 0 or (lift < 0).any():
        raise ValueError("Expected four nonnegative lift coefficients with zero lift at 0%")
    p = p[:, None]
    return np.minimum(1.0, p + lift * p * (1 - p))


def expected_profits(p_discount, margin=MARGIN, order_value=ORDER_VALUE):
    """Expected profit per session: purchase probability times profit per order."""
    if not np.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("Margin must be between zero and one")
    if not np.isfinite(order_value) or order_value <= 0:
        raise ValueError("Order value must be positive")
    return p_discount * order_value * (margin - DISCOUNTS)


def choose_discounts(profits):
    """Return the best discount index per session; ties favor the smaller discount."""
    return np.argmax(profits, axis=1)


def policy_table(p_discount, profits, personalized, order_value=ORDER_VALUE):
    """Score fixed policies and supplied personalized choices under one scenario."""
    n = len(profits)
    sessions = np.arange(n)
    choices = {
        "No discount": np.full(n, 0, dtype=int),
        "Flat 5%": np.full(n, 1, dtype=int),
        "Flat 10%": np.full(n, 2, dtype=int),
        "Flat 15%": np.full(n, 3, dtype=int),
        "Personalized": personalized,
    }
    baseline_profit = profits[:, 0].sum()
    rows = []
    for name, choice in choices.items():
        pd_chosen = p_discount[sessions, choice]
        ep = profits[sessions, choice]
        d = DISCOUNTS[choice]
        total = ep.sum()
        gain = total - baseline_profit
        counts = np.bincount(choice, minlength=len(DISCOUNTS))
        rows.append({
            "policy": name,
            "expected_purchase_rate": pd_chosen.mean(),
            "expected_purchases": pd_chosen.sum(),
            "mean_offered_discount": d.mean(),
            "expected_discount_cost": (pd_chosen * order_value * d).sum(),
            "expected_profit_per_session": ep.mean(),
            "expected_total_profit": total,
            "profit_gain_vs_no_discount": gain,
            "profit_gain_pct_vs_no_discount": 100 * gain / baseline_profit if baseline_profit != 0 else np.nan,
            **{f"sessions_{int(round(t * 100))}pct": int(count) for t, count in zip(DISCOUNTS, counts)},
        })
    return pd.DataFrame(rows)


def main():
    session_ids, p, method = load_oof()
    p_discount = purchase_probabilities(p)
    profits = expected_profits(p_discount)
    personalized = choose_discounts(profits)
    out = policy_table(p_discount, profits, personalized)

    # The optimizer must be at least as good as every fixed policy under the
    # SAME simulated assumptions. This is a numerical check, not real evidence.
    chosen_profit = profits[np.arange(len(p)), personalized]
    if not np.all(chosen_profit[:, None] >= profits - 1e-10):
        raise AssertionError("Personalized policy did not maximize expected profit")

    detail = pd.DataFrame({"session_index": session_ids, "baseline_probability": p})
    for i, discount in enumerate(DISCOUNTS):
        pct = int(round(discount * 100))
        detail[f"purchase_probability_{pct}pct"] = p_discount[:, i]
        detail[f"expected_profit_{pct}pct"] = profits[:, i]
    detail["selected_discount"] = DISCOUNTS[personalized]
    detail["selected_expected_profit"] = chosen_profit

    results = ROOT / "results"
    out.to_csv(results / "profit.csv", index=False)
    detail.to_csv(results / "profit_sessions.csv", index=False)

    print(f"Calibration OOF sessions: {len(p)}, selected method: {method}")
    print(f"Conservative scenario: V={ORDER_VALUE}, margin={MARGIN}, lift={LIFT.tolist()}")
    print("\nSimulated policy comparison (profit in arbitrary units):")
    print(out.round(4).to_string(index=False))
    print("\nPersonalized discount allocation:")
    for discount, count in zip(DISCOUNTS, np.bincount(personalized, minlength=len(DISCOUNTS))):
        print(f"{discount:.0%}: {count} sessions ({count / len(p):.2%})")
    print("\nThese are model-based expected outcomes, not observed discount responses.")
    print("Saved results/profit.csv and results/profit_sessions.csv")


if __name__ == "__main__":
    main()
