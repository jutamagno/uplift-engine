# uplift-engine

Causal uplift modeling for ad campaign optimization.

**The insight most adtech engineers miss**: optimizing for CTR is not the same
as optimizing for incremental revenue. A user who buys regardless of seeing
your ad has CTR=high but lift=0. You're spending budget for zero ROI.

Uplift modeling predicts the *causal effect* of treatment (showing an ad):
`uplift = P(convert | ad shown) - P(convert | ad not shown)`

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

Traditional CTR models conflate "Sure Things" with "Persuadables".
Uplift models separate them.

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

## Models implemented

- **T-Learner**: two separate outcome models (treatment + control)
- **X-Learner** (Kunzel et al. 2019): imputed treatment effects, better for imbalanced groups
- **Oracle**: ground-truth lift (only available in simulation, used for benchmarking)

## Evaluation

**Qini coefficient**: the uplift equivalent of AUC. Measures how well the model
ranks users by incremental impact. A random policy has Qini ≈ 0; a perfect model
has Qini = 1.

## Quickstart

```bash
pip install -e .

# Run the full demo: simulate → train → compare
python scripts/demo.py
```

## RTB Simulator

`RTBSimulator` runs Vickrey second-price auctions with:
- 5 competing bidders with noise
- Configurable floor prices
- Ground-truth uplift values per user/category pair (for evaluation)
- Concept drift support (user preference shifts over time)
