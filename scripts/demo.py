"""End-to-end demo: simulate auctions, train uplift models, compare policies."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.simulation.rtb_simulator import RTBSimulator, naive_ctr_bidder, random_bidder
from src.models.uplift_models import TLearner, XLearner, qini_coefficient
from src.evaluation.policy_comparison import evaluate_policies, print_comparison


def main():
    print("Simulating RTB auctions...")
    sim = RTBSimulator(n_competitors=5, seed=42)

    # Generate data with random policy (exploration phase)
    data = sim.generate_dataset(n_auctions=20_000, bid_fn=random_bidder)
    print(f"Generated {len(data)} auction records")
    print(f"  Win rate: {sum(d['won'] for d in data) / len(data):.2%}")
    print(f"  Overall CVR: {sum(d['outcome'] for d in data) / len(data):.4f}")
    print(f"  Incremental CVR: {sum(d['true_lift'] for d in data) / len(data):.4f}")

    # Split train/test
    split = int(len(data) * 0.7)
    train_data = data[:split]
    test_data = data[split:]

    print("\nTraining uplift models...")
    t_learner = TLearner()
    t_learner.fit(train_data)

    x_learner = XLearner()
    x_learner.fit(train_data)

    print("Predicting uplift on test set...")
    t_scores = t_learner.predict_uplift(test_data)
    x_scores = x_learner.predict_uplift(test_data)

    # Qini coefficients
    y_test = np.array([r["outcome"] for r in test_data])
    t_test = np.array([r["treatment"] for r in test_data])

    t_qini = qini_coefficient(y_test, t_scores.uplift, t_test)
    x_qini = qini_coefficient(y_test, x_scores.uplift, t_test)

    print(f"\nModel evaluation (Qini coefficient, higher = better):")
    print(f"  T-Learner: {t_qini:.4f}")
    print(f"  X-Learner: {x_qini:.4f}")

    print("\nComparing policies with $10,000 budget...")
    policy_scores = {
        "Random":     np.random.rand(len(test_data)),
        "CTR (naive)": np.array([r["ctr"] for r in test_data]),
        "T-Learner uplift": t_scores.uplift,
        "X-Learner uplift": x_scores.uplift,
        "Oracle (true lift)": np.array([r["true_lift"] for r in test_data]),
    }

    metrics = evaluate_policies(test_data, policy_scores, budget=10_000)
    print_comparison(metrics)


if __name__ == "__main__":
    main()
