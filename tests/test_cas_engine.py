import numpy as np

from core import (
    UtilityParams,
    DynamicParams,
    utility_transform,
    expected_utilities_matrix,
    update_mix,
    normalized,
    apply_misperception,
    softmax,
)


def test_utility_transform_positive_negative():
    u = UtilityParams(gamma=1.0, lambda_loss=2.0)
    x = np.array([2.0, -3.0])
    out = utility_transform(x, u)
    assert out[0] == 2.0
    assert out[1] == -6.0


def test_expected_utilities_matrix_shape():
    payoff = np.array([[1, 2], [3, 4]])
    opp = np.array([0.4, 0.6])
    EU = expected_utilities_matrix(payoff, opp, UtilityParams())
    assert EU.shape == (2,)
    assert isinstance(EU, np.ndarray)


def test_update_mix_replicator_simplex():
    x = np.array([0.5, 0.5])
    EU = np.array([1.0, 2.0])
    nx_ = update_mix(x, EU, DynamicParams(method="replicator", eta=0.1))
    assert np.isclose(np.sum(nx_), 1.0)
    assert np.all(nx_ >= 0)


def test_update_mix_logit_simplex():
    x = np.array([0.5, 0.5])
    EU = np.array([1.0, 2.0])
    nx_ = update_mix(x, EU, DynamicParams(method="smoothed_best_response", eta=0.3, beta=2.0))
    assert np.isclose(np.sum(nx_), 1.0)


def test_normalized_vector():
    assert np.allclose(normalized(np.array([1.0, 1.0])), np.array([0.5, 0.5]))


def test_softmax_sums_to_one():
    assert np.isclose(np.sum(softmax(np.array([0.0, 1.0, 2.0]), beta=2.0)), 1.0)


def test_apply_misperception_valid_probability():
    mix = np.array([0.3, 0.4, 0.3])
    C = 0.9 * np.eye(3) + 0.05 * (np.ones((3, 3)) - np.eye(3))
    out = apply_misperception(mix, C, confidence=0.7)
    assert np.isclose(np.sum(out), 1.0)
