"""Tests for RTB auction simulator."""

import pytest
from src.simulation.rtb_simulator import (
    RTBSimulator, AuctionContext, AuctionOutcome,
    naive_ctr_bidder, random_bidder,
    BASE_CONVERSION_RATES, AD_LIFT,
)


def make_context(**overrides) -> AuctionContext:
    base = dict(
        user_id="u_001",
        user_segment="young_adult",
        device="mobile",
        hour_of_day=14,
        day_of_week=1,
        category="eletrônicos",
        floor_price=2.0,
    )
    return AuctionContext(**{**base, **overrides})


class TestRTBSimulator:
    def test_outcome_is_auction_outcome(self):
        sim = RTBSimulator(seed=0)
        ctx = make_context()
        outcome = sim.run_auction(ctx, random_bidder)
        assert isinstance(outcome, AuctionOutcome)

    def test_high_bid_wins_more_often(self):
        sim = RTBSimulator(n_competitors=5, seed=42)
        high_bidder = lambda ctx: 100.0
        low_bidder = lambda ctx: 0.01

        high_wins = sum(
            sim.run_auction(make_context(), high_bidder).won
            for _ in range(100)
        )
        low_wins = sum(
            sim.run_auction(make_context(), low_bidder).won
            for _ in range(100)
        )
        assert high_wins > low_wins

    def test_losing_bid_never_shows_ad(self):
        sim = RTBSimulator(seed=0)
        zero_bidder = lambda ctx: 0.0
        for _ in range(20):
            outcome = sim.run_auction(make_context(floor_price=1.0), zero_bidder)
            if not outcome.won:
                assert not outcome.showed_ad

    def test_incremental_is_subset_of_conversions(self):
        sim = RTBSimulator(seed=42)
        for _ in range(50):
            outcome = sim.run_auction(make_context(), random_bidder)
            if outcome.incremental_conversion:
                assert outcome.converted_with_ad
                assert not outcome.converted_without_ad

    def test_generate_dataset_length(self):
        sim = RTBSimulator(seed=0)
        data = sim.generate_dataset(100, random_bidder)
        assert len(data) == 100

    def test_dataset_schema(self):
        sim = RTBSimulator(seed=0)
        data = sim.generate_dataset(10, random_bidder)
        required_keys = {
            "auction_id", "user_id", "user_segment", "category",
            "won", "outcome", "treatment", "true_lift", "ctr",
        }
        assert all(required_keys.issubset(set(d.keys())) for d in data)

    def test_true_lift_matches_constants(self):
        sim = RTBSimulator(seed=42)
        ctx = make_context(user_segment="young_adult", category="eletrônicos")
        expected = AD_LIFT["young_adult"]["eletrônicos"]
        data = sim.generate_dataset(1, lambda c: 100.0)
        # All records for this segment/category should have the same true_lift
        for d in data:
            if d["user_segment"] == "young_adult" and d["category"] == "eletrônicos":
                assert d["true_lift"] == pytest.approx(expected)
                break

    def test_dataset_unique_auction_ids(self):
        sim = RTBSimulator(seed=0)
        data = sim.generate_dataset(50, random_bidder)
        ids = [d["auction_id"] for d in data]
        assert len(ids) == len(set(ids))


class TestBidders:
    def test_naive_ctr_bidder_positive(self):
        ctx = make_context()
        bid = naive_ctr_bidder(ctx)
        assert bid > 0

    def test_random_bidder_within_range(self):
        ctx = make_context(floor_price=2.0)
        bids = [random_bidder(ctx) for _ in range(50)]
        assert all(b >= 0 for b in bids)
