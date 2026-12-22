"""The trained networks on fresh firms that were in neither the training nor the test sets.

The firms are drawn here from simple ranges for ordinary issuers, not from the project's own realistic
distribution, so this checks the headline result without reusing the sampling code behind it.
"""

import numpy as np
import pytest

from crm.pricing import term_structure
from crm.surrogate import load_model

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def ordinary_firms() -> tuple[np.ndarray, np.ndarray]:
    rng, n = np.random.default_rng(123), 3000
    theta = np.column_stack([
        rng.uniform(0.15, 0.75, n),    # leverage
        rng.uniform(0.10, 0.35, n),    # asset volatility
        rng.uniform(0.05, 0.40, n),    # jumps per year
        rng.uniform(-0.35, -0.08, n),  # mean log jump
        rng.uniform(0.08, 0.30, n),    # jump volatility
    ])
    return theta, term_structure(theta)


def _errors(sampling: int, firms) -> np.ndarray:
    """Relative errors on spreads of at least 1 bp, pooled over the three training seeds."""
    theta, exact = firms
    keep = exact >= 1e-4
    return np.concatenate([
        (np.abs(load_model(f"sampling{sampling}_seed{s}_2x100")[0].spreads(theta) - exact) / exact)[keep] for s in SEEDS
    ])


def test_realistic_sampling_is_accurate(ordinary_firms) -> None:
    e = _errors(2, ordinary_firms)
    assert np.median(e) < 0.015
    assert np.percentile(e, 95) < 0.06


def test_realistic_sampling_beats_uniform_sampling(ordinary_firms) -> None:
    uniform, realistic = _errors(1, ordinary_firms), _errors(2, ordinary_firms)
    assert np.median(uniform) > 2 * np.median(realistic)
    assert np.percentile(uniform, 95) > 2 * np.percentile(realistic, 95)
