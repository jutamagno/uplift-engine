"""Real-Time Bidding (RTB) auction simulator with Vickrey second-price auctions.

Simulates the environment in which an ad bidding policy operates.
Key distinction: optimizing for CTR (what most tutorials teach) is NOT the
same as optimizing for incremental conversions (what actually grows revenue).

A user who would have bought anyway has CTR=1 but incremental lift=0.
Showing them an ad wastes budget. Uplift modeling finds users for whom
the ad *causes* a purchase — this is the actual business objective.
"""

from __future__ import annotations

import random
import math
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class AuctionContext:
    """Features available at auction time (before showing the ad)."""
    user_id: str
    user_segment: str           # young_adult | parent | professional
    device: str                 # mobile | desktop
    hour_of_day: int
    day_of_week: int
    category: str
    floor_price: float
    competing_bids: list[float] = field(default_factory=list)


@dataclass
class AuctionOutcome:
    won: bool
    clearing_price: float       # second-highest bid (Vickrey)
    showed_ad: bool
    converted_with_ad: bool     # did user convert after seeing ad?
    converted_without_ad: bool  # counterfactual: would they have converted anyway?
    incremental_conversion: bool  # = converted_with_ad AND NOT converted_without_ad
    ctr: float                  # probability of click (not the same as lift!)


# Ground truth conversion probabilities (never observable in production — used for evaluation)
BASE_CONVERSION_RATES = {
    "young_adult": {"eletrônicos": 0.04, "moda": 0.06, "casa": 0.02},
    "parent":      {"eletrônicos": 0.03, "moda": 0.05, "casa": 0.08},
    "professional":{"eletrônicos": 0.07, "moda": 0.03, "esportes": 0.05},
}

AD_LIFT = {
    "young_adult": {"eletrônicos": 0.05, "moda": 0.02, "casa": 0.01},
    "parent":      {"eletrônicos": 0.01, "moda": 0.03, "casa": 0.04},
    "professional":{"eletrônicos": 0.04, "moda": 0.01, "esportes": 0.03},
}


def _get_base_rate(ctx: AuctionContext) -> float:
    return BASE_CONVERSION_RATES.get(ctx.user_segment, {}).get(ctx.category, 0.02)


def _get_lift(ctx: AuctionContext) -> float:
    """Incremental conversion probability caused by the ad."""
    return AD_LIFT.get(ctx.user_segment, {}).get(ctx.category, 0.01)


class RTBSimulator:
    """Simulates a sequence of auctions and generates observational data.

    Key feature: tracks both factual and counterfactual outcomes,
    enabling offline evaluation of causal models.
    """

    def __init__(self, n_competitors: int = 5, seed: int = 42):
        self.n_competitors = n_competitors
        self.rng = random.Random(seed)

    def run_auction(
        self,
        ctx: AuctionContext,
        bid_fn: Callable[[AuctionContext], float],
    ) -> AuctionOutcome:
        our_bid = bid_fn(ctx)

        # Competitors bid around floor price with some noise
        competitor_bids = [
            max(0, ctx.floor_price * self.rng.gauss(1.0, 0.3))
            for _ in range(self.n_competitors)
        ]
        all_bids = sorted(competitor_bids, reverse=True)
        highest_competitor = all_bids[0] if all_bids else 0.0

        won = our_bid > highest_competitor
        clearing_price = highest_competitor if won else 0.0

        base_rate = _get_base_rate(ctx)
        lift = _get_lift(ctx)
        ctr = base_rate + (lift * 0.3)  # noisy proxy for click probability

        # Counterfactual: would they have converted without the ad?
        converted_without = self.rng.random() < base_rate

        # With ad: base rate + causal lift
        converted_with = self.rng.random() < (base_rate + lift) if won else converted_without

        return AuctionOutcome(
            won=won,
            clearing_price=clearing_price,
            showed_ad=won,
            converted_with_ad=converted_with,
            converted_without_ad=converted_without,
            incremental_conversion=converted_with and not converted_without,
            ctr=ctr,
        )

    def generate_dataset(
        self,
        n_auctions: int,
        bid_fn: Callable[[AuctionContext], float],
    ) -> list[dict]:
        """Generate training data from simulated auctions.

        Note: converted_without_ad is NEVER observable in production.
        Including it here to enable ground-truth evaluation of uplift models.
        """
        segments = list(BASE_CONVERSION_RATES.keys())
        categories = list(BASE_CONVERSION_RATES[segments[0]].keys())

        records = []
        for i in range(n_auctions):
            ctx = AuctionContext(
                user_id=f"u_{self.rng.randint(0, 9999):05d}",
                user_segment=self.rng.choice(segments),
                device=self.rng.choice(["mobile", "desktop"]),
                hour_of_day=self.rng.randint(0, 23),
                day_of_week=self.rng.randint(0, 6),
                category=self.rng.choice(categories),
                floor_price=self.rng.uniform(0.5, 5.0),
            )
            outcome = self.run_auction(ctx, bid_fn)
            records.append({
                "auction_id": f"auc_{i:08d}",
                "user_id": ctx.user_id,
                "user_segment": ctx.user_segment,
                "device": ctx.device,
                "hour_of_day": ctx.hour_of_day,
                "day_of_week": ctx.day_of_week,
                "category": ctx.category,
                "floor_price": ctx.floor_price,
                "our_bid": bid_fn(ctx),
                "won": outcome.won,
                "clearing_price": outcome.clearing_price,
                "treatment": int(outcome.showed_ad),
                "outcome": int(outcome.converted_with_ad),
                "counterfactual_outcome": int(outcome.converted_without_ad),
                "true_lift": _get_lift(ctx),
                "ctr": outcome.ctr,
            })

        return records


def naive_ctr_bidder(ctx: AuctionContext) -> float:
    """Bids based on expected CTR — the common but wrong approach."""
    base = _get_base_rate(ctx) + _get_lift(ctx) * 0.3
    cpm_value = base * 10.0
    return cpm_value * ctx.floor_price


def random_bidder(ctx: AuctionContext) -> float:
    return random.uniform(0, ctx.floor_price * 2)
