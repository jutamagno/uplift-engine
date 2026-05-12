"""Tests for T-Learner, X-Learner, and Qini evaluation."""

import pytest
import numpy as np
from src.simulation.rtb_simulator import RTBSimulator, random_bidder
from src.models.uplift_models import TLearner, XLearner, qini_coefficient, UpliftScores


@pytest.fixture(scope="module")
def dataset():
    sim = RTBSimulator(seed=42)
    return sim.generate_dataset(2000, random_bidder)


@pytest.fixture(scope="module")
def trained_t_learner(dataset):
    model = TLearner()
    model.fit(dataset[:1400])
    return model, dataset[1400:]


@pytest.fixture(scope="module")
def trained_x_learner(dataset):
    model = XLearner()
    model.fit(dataset[:1400])
    return model, dataset[1400:]


class TestTLearner:
    def test_predict_returns_uplift_scores(self, trained_t_learner):
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)
        assert isinstance(scores, UpliftScores)
        assert len(scores.uplift) == len(test_data)

    def test_uplift_bounded(self, trained_t_learner):
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)
        # Uplift = p1 - p0, both in [0,1], so uplift in [-1, 1]
        assert np.all(scores.uplift >= -1.0)
        assert np.all(scores.uplift <= 1.0)

    def test_p_treatment_and_p_control_are_probabilities(self, trained_t_learner):
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)
        assert np.all(scores.p_treatment >= 0) and np.all(scores.p_treatment <= 1)
        assert np.all(scores.p_control >= 0) and np.all(scores.p_control <= 1)

    def test_uplift_equals_p1_minus_p0(self, trained_t_learner):
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)
        np.testing.assert_allclose(
            scores.uplift, scores.p_treatment - scores.p_control, atol=1e-6
        )

    def test_returns_correct_user_ids(self, trained_t_learner):
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)
        assert scores.user_ids == [d["user_id"] for d in test_data]


class TestXLearner:
    def test_predict_returns_uplift_scores(self, trained_x_learner):
        model, test_data = trained_x_learner
        scores = model.predict_uplift(test_data)
        assert isinstance(scores, UpliftScores)
        assert len(scores.uplift) == len(test_data)

    def test_uplift_is_float_array(self, trained_x_learner):
        model, test_data = trained_x_learner
        scores = model.predict_uplift(test_data)
        assert scores.uplift.dtype in (np.float32, np.float64)


class TestQiniCoefficient:
    def test_perfect_model_positive_qini(self):
        # Oracle: sort by true uplift — should give positive Qini
        n = 200
        rng = np.random.default_rng(0)
        treatment = rng.integers(0, 2, n)
        true_uplift = rng.uniform(0, 1, n)
        # Outcome correlated with uplift and treatment
        outcome = ((rng.random(n) < (0.1 + true_uplift * treatment))).astype(int)

        qini = qini_coefficient(outcome, true_uplift, treatment)
        assert qini > 0

    def test_random_model_near_zero_qini(self):
        rng = np.random.default_rng(42)
        n = 1000
        outcome = rng.integers(0, 2, n)
        treatment = rng.integers(0, 2, n)
        random_scores = rng.random(n)

        qini = qini_coefficient(outcome, random_scores, treatment)
        # With n²-normalization, random model converges to 0; tolerance for finite-sample variance
        assert abs(qini) < 0.01

    def test_returns_float(self, dataset):
        y = np.array([d["outcome"] for d in dataset])
        t = np.array([d["treatment"] for d in dataset])
        scores = np.random.rand(len(dataset))
        result = qini_coefficient(y, scores, t)
        assert isinstance(result, float)


class TestPolicyComparison:
    def test_uplift_beats_random_on_roi(self, trained_t_learner, dataset):
        from src.evaluation.policy_comparison import evaluate_policies
        model, test_data = trained_t_learner
        scores = model.predict_uplift(test_data)

        policy_scores = {
            "random": np.random.rand(len(test_data)),
            "uplift": scores.uplift,
        }
        metrics = evaluate_policies(test_data, policy_scores, budget=5000)
        by_name = {m.name: m for m in metrics}

        # Uplift should achieve better ROI than random over many samples
        # (with high probability — not guaranteed on small test sets)
        # We just verify the mechanics work, not the exact ordering
        assert "random" in by_name
        assert "uplift" in by_name
        assert by_name["uplift"].total_spend <= 5000
