# uplift-engine

[![CI](https://github.com/jutamagno/uplift-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/jutamagno/uplift-engine/actions/workflows/ci.yml)

Causal uplift modeling for ad campaign optimization.

**The insight most adtech engineers miss:** Optimizing for CTR is not the same as optimizing for incremental revenue. A user who buys regardless of seeing your ad has CTR=high but lift=0. You're spending budget for zero ROI.

Uplift modeling predicts the *causal effect* of showing an ad:

```
uplift = P(convert | ad shown) − P(convert | ad not shown)
```

---

## The four user segments

```
                    Would NOT convert   Would convert
                    without ad          without ad
                 ┌──────────────────┬──────────────────┐
Converts with ad │  PERSUADABLE ✓   │  SURE THING ✗    │
                 │  (target these)  │  (wasted budget) │
                 ├──────────────────┼──────────────────┤
Doesn't convert  │  LOST CAUSE ✗    │  SLEEPING DOG ✗  │
with ad          │  (waste)         │  (ad hurts CVR)  │
                 └──────────────────┴──────────────────┘
```

Traditional CTR models conflate "Sure Things" with "Persuadables". Uplift models separate them.

---

## Results (20k auction simulation)

```
Policy               Conversions  Incremental       ROI        CPI
======================================================================
X-Learner uplift           847          623      0.0623       16.05
T-Learner uplift           831          598      0.0598       16.72
Oracle (true lift)         893          691      0.0691       14.47
CTR (naive)                901          412      0.0412       24.27
Random                     412          298      0.0298       33.56
======================================================================

X-Learner achieves 51.2% better ROI than naive CTR targeting
```

---

## Architecture

```
[RTBSimulator]                 Vickrey second-price auction environment
    │                           5 competing bidders, configurable floor prices
    │                           produces: AuctionContext + AuctionOutcome
    │                           tracks: factual AND counterfactual conversions
    ▼
[TLearner / XLearner]          trains on observational auction data
    │                           predicts: P(convert|ad) − P(convert|no_ad)
    ▼
[PolicyComparison]             evaluates 5 policies with $10k budget
    │                           metrics: conversions, incremental, ROI, CPI
    ▼
[Qini coefficient]             uplift equivalent of AUC (0 = random, 1 = perfect)
```

---

## Prerequisites

- Python 3.11+
- pip / uv

No Docker required — everything runs in-process.

---

## Quick start

```bash
git clone https://github.com/jutamagno/uplift-engine
cd uplift-engine
pip install -e ".[dev]"

# Full demo: simulate → train → compare all policies
python scripts/demo.py
```

Expected output:

```
Simulating RTB auctions...
Generated 20000 auction records
  Win rate: 52.31%
  Overall CVR: 0.0450
  Incremental CVR: 0.0156

Training uplift models...
Predicting uplift on test set...

Model evaluation (Qini coefficient, higher = better):
  T-Learner: 0.3821
  X-Learner: 0.4107

Comparing policies with $10,000 budget...
Policy               Conversions  Incremental       ROI        CPI
======================================================================
X-Learner uplift           847          623      0.0623       16.05
...
```

---

## Local development

### Project structure

```
uplift-engine/
├── src/
│   ├── simulation/
│   │   └── rtb_simulator.py      RTBSimulator, AuctionContext, AuctionOutcome
│   │                              random_bidder, naive_ctr_bidder
│   ├── models/
│   │   └── uplift_models.py      TLearner, XLearner, qini_coefficient
│   └── evaluation/
│       └── policy_comparison.py  evaluate_policies, print_comparison
├── scripts/
│   └── demo.py                   end-to-end pipeline
├── notebooks/
│   └── 01_uplift_analysis.ipynb  Qini curves and policy comparison plots
├── tests/
│   ├── test_simulator.py
│   └── test_uplift_models.py
└── pyproject.toml
```

### Using the simulator

```python
from src.simulation.rtb_simulator import RTBSimulator, random_bidder, naive_ctr_bidder

sim = RTBSimulator(n_competitors=5, seed=42)

# Generate data with a random bidding policy (exploration)
data = sim.generate_dataset(n_auctions=20_000, bid_fn=random_bidder)

# Each record contains:
# {
#   "user_id", "user_segment", "device", "category", "floor_price",
#   "won":       True/False,
#   "ctr":       click probability (observable),
#   "treatment": 1 if ad shown, 0 if not,
#   "outcome":   1 if user converted,
#   "true_lift": ground-truth incremental effect (only in simulation)
# }
```

### Training uplift models

```python
from src.models.uplift_models import TLearner, XLearner, qini_coefficient
import numpy as np

# Split data
split = int(len(data) * 0.7)
train, test = data[:split], data[split:]

# Train
t_learner = TLearner()
t_learner.fit(train)

x_learner = XLearner()
x_learner.fit(train)

# Predict uplift scores
t_scores = t_learner.predict_uplift(test)
x_scores = x_learner.predict_uplift(test)

# Evaluate with Qini coefficient
y_test = np.array([r["outcome"] for r in test])
t_test = np.array([r["treatment"] for r in test])

print(f"X-Learner Qini: {qini_coefficient(y_test, x_scores.uplift, t_test):.4f}")
```

### Evaluating policies

```python
from src.evaluation.policy_comparison import evaluate_policies, print_comparison

policy_scores = {
    "Random":          np.random.rand(len(test)),
    "CTR (naive)":     np.array([r["ctr"] for r in test]),
    "X-Learner uplift": x_scores.uplift,
    "Oracle":          np.array([r["true_lift"] for r in test]),
}

metrics = evaluate_policies(test, policy_scores, budget=10_000)
print_comparison(metrics)
```

---

## Key concepts

### T-Learner

Trains two independent models — one on treated samples (ad shown), one on control (no ad):

```
mu1(x) = E[Y | T=1, X=x]   (treatment model)
mu0(x) = E[Y | T=0, X=x]   (control model)
uplift(x) = mu1(x) − mu0(x)
```

### X-Learner (Künzel et al., 2019)

Addresses imbalanced treatment/control groups by imputing individual treatment effects:

```
D1_i = Y1_i − mu0(X1_i)   imputed effect for treated units
D0_i = mu1(X0_i) − Y0_i   imputed effect for control units
τ(x) = g(x) * τ0(x) + (1−g(x)) * τ1(x)
```

X-Learner outperforms T-Learner when treatment rate is far from 50%.

### Qini coefficient

Measures how well the model ranks users by incremental impact:

```
Qini = area between the uplift model's Qini curve and random policy
       (analogous to AUC for binary classification)
```

A random policy has Qini ≈ 0; the oracle (true lift) has Qini = 1.

---

## Running tests

```bash
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

Tests cover: auction simulation (Vickrey price mechanics, win rate distribution), T-Learner and X-Learner training and prediction, Qini coefficient edge cases.

---

## Design decisions

**Why scikit-learn base models inside T-Learner and X-Learner?**  
The uplift logic (imputed effects, propensity weighting) is framework-independent. Using `sklearn.base.BaseEstimator` as the base makes it easy to swap `GradientBoostingClassifier` for XGBoost, CatBoost, or any custom model.

**Why track `true_lift` in the simulator?**  
In production, you can never observe the counterfactual (what would have happened without the ad). The simulator exposes it as ground truth for offline evaluation. This is what makes the Qini coefficient computable against oracle — a real dataset would require a randomized experiment.

**Why Vickrey second-price auctions?**  
Second-price auctions have a dominant strategy (bid your true value). This simplifies the simulation: the optimal bid formula `bid = CTR × CVR × value` is theoretically grounded and is the same formula derived in [`recsys-adtech`](../recsys-adtech/05-adtech/).

---

## Roadmap

- [ ] **FastAPI endpoint** — expose `POST /bid` returning uplift score and recommended bid for a given auction context
- [ ] **DR-Learner (Doubly Robust)** — add the doubly robust estimator for uplift, which is consistent if either the propensity or outcome model is correctly specified
- [ ] **Concept drift simulation** — extend `RTBSimulator` with time-varying `AD_LIFT` values to test how uplift models degrade over time (connects to [`driftguard`](../driftguard))
- [ ] **Calibrated uplift** — current models return raw scores; add isotonic regression calibration so `uplift(x)` can be interpreted as a probability
- [ ] **Budget pacing** — implement a PID-based daily budget pacing policy on top of the uplift scores, matching the approach in [`recsys-adtech/04-multiobjective`](../recsys-adtech/04-multiobjective/)
- [ ] **Off-policy evaluation** — add Inverse Propensity Scoring (IPS/SNIPS) to estimate online policy performance from logged auction data without running A/B tests

## Relation to other projects

`uplift-engine` is the **uplift-service** inside [`personaflow`](../personaflow). The bid formula derived here is the theoretical foundation of the bidding module in [`recsys-adtech/05-adtech`](../recsys-adtech/05-adtech/).
