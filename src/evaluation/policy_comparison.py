"""Compare ad policies: naive CTR vs. uplift-based targeting.

This is the core story of this project: showing *why* causal thinking matters
with concrete numbers. A recruiter or hiring manager seeing this understands
you know the difference between correlation-based and causation-based optimization.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class PolicyMetrics:
    name: str
    total_spend: float
    total_conversions: int
    incremental_conversions: int    # conversions caused by the ad
    wasted_spend: float             # spend on "sure things" and "lost causes"
    roi: float                      # incremental_conversions / total_spend
    cost_per_incremental: float


def evaluate_policies(
    data: list[dict],
    policy_scores: dict[str, np.ndarray],
    budget: float,
    bid_floor: float = 1.0,
) -> list[PolicyMetrics]:
    """
    Compare multiple policies by how they allocate a fixed budget.

    data: auction records with ground truth lift values
    policy_scores: {policy_name: array of scores for ranking users}
    budget: total spend limit
    """
    results = []
    outcomes = np.array([r["outcome"] for r in data])
    counterfactuals = np.array([r["counterfactual_outcome"] for r in data])
    clearing_prices = np.array([r["clearing_price"] for r in data])
    won = np.array([r["won"] for r in data], dtype=bool)

    incremental = outcomes & ~counterfactuals.astype(bool)

    for policy_name, scores in policy_scores.items():
        order = np.argsort(-scores)
        spend = 0.0
        conversions = 0
        incremental_conv = 0
        wasted = 0.0

        for idx in order:
            if not won[idx]:
                continue
            price = max(clearing_prices[idx], bid_floor)
            if spend + price > budget:
                break

            spend += price
            conversions += int(outcomes[idx])
            incremental_conv += int(incremental[idx])

            if outcomes[idx] and not incremental[idx]:
                wasted += price

        roi = incremental_conv / spend if spend > 0 else 0.0
        cpi = spend / incremental_conv if incremental_conv > 0 else float("inf")

        results.append(PolicyMetrics(
            name=policy_name,
            total_spend=spend,
            total_conversions=conversions,
            incremental_conversions=incremental_conv,
            wasted_spend=wasted,
            roi=roi,
            cost_per_incremental=cpi,
        ))

    return results


def print_comparison(metrics: list[PolicyMetrics]) -> None:
    print("\n" + "=" * 70)
    print(f"{'Policy':<20} {'Conversions':>12} {'Incremental':>12} {'ROI':>8} {'CPI':>10}")
    print("-" * 70)
    for m in sorted(metrics, key=lambda x: x.roi, reverse=True):
        print(
            f"{m.name:<20} {m.total_conversions:>12d} {m.incremental_conversions:>12d} "
            f"{m.roi:>8.4f} {m.cost_per_incremental:>10.2f}"
        )
    print("=" * 70)

    best = max(metrics, key=lambda x: x.roi)
    worst = min(metrics, key=lambda x: x.roi)
    if worst.roi > 0:
        lift_pct = (best.roi / worst.roi - 1) * 100
        print(f"\n{best.name} achieves {lift_pct:.1f}% better ROI than {worst.name}")
    print()
