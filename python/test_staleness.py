"""Unit tests for the staleness minimization module."""

import numpy as np
import pytest
from scipy.integrate import quad

from staleness import expected_penalty, optimize_observations, triangular_pdf


def test_triangular_pdf_integral_is_one() -> None:
    """PDF integral over [0, 1] should be close to 1."""
    integral, _ = quad(lambda x: triangular_pdf(x, a=0.0, b=1.0, c=0.5), 0.0, 1.0, points=[0.5])
    assert integral == pytest.approx(1.0, rel=1e-6, abs=1e-6)


def test_triangular_pdf_symmetry() -> None:
    """When c=0.5 on [0, 1], the PDF should be symmetric around 0.5."""
    offsets = np.linspace(0.0, 0.5, 50)
    left_vals = triangular_pdf(0.5 - offsets, a=0.0, b=1.0, c=0.5)
    right_vals = triangular_pdf(0.5 + offsets, a=0.0, b=1.0, c=0.5)
    assert np.allclose(left_vals, right_vals, atol=1e-12)


def test_expected_penalty_positive() -> None:
    """Expected penalty should always be strictly positive for valid t1 < t2."""
    for t1, t2 in [(0.1, 0.2), (0.25, 0.75), (0.33, 0.67), (0.4, 0.9)]:
        penalty = expected_penalty(t1, t2, a=0.0, b=1.0, c=0.5)
        assert penalty > 0.0
        assert np.isfinite(penalty)


def test_expected_penalty_ordering() -> None:
    """Expected penalty should return inf when t1 < t2 ordering is violated."""
    assert np.isinf(expected_penalty(0.5, 0.5))
    assert np.isinf(expected_penalty(0.7, 0.3))
    assert np.isinf(expected_penalty(0.0, 0.5))
    assert np.isinf(expected_penalty(0.5, 1.0))
    assert np.isinf(expected_penalty(-0.1, 0.5))


def test_optimization_returns_valid_points() -> None:
    """Optimized observation times must satisfy 0 < t1* < t2* < 1."""
    t1_opt, t2_opt, min_penalty = optimize_observations(a=0.0, b=1.0, c=0.5)
    assert 0.0 < t1_opt < t2_opt < 1.0
    assert np.isfinite(min_penalty)


def test_optimization_reduces_penalty() -> None:
    """Optimal penalty must be less than or equal to the initial guess penalty."""
    t1_init, t2_init = 1.0 / 3.0, 2.0 / 3.0
    init_penalty = expected_penalty(t1_init, t2_init, a=0.0, b=1.0, c=0.5)
    _, _, opt_penalty = optimize_observations(a=0.0, b=1.0, c=0.5)
    assert opt_penalty < init_penalty
