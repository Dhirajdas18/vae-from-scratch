import numpy as np
import torch

from vae import latent, models


def test_sample_matches_moments():
    mean = np.array([3.0, -2.0])
    cov = np.array([[4.0, 1.5], [1.5, 1.0]])
    Z = latent.sample(100_000, mean, cov, np.random.default_rng(0))
    m, c = latent.fit(Z)
    np.testing.assert_allclose(m, mean, atol=0.02)
    np.testing.assert_allclose(c, cov, atol=0.05)


def test_sample_singular_cov():
    # codes squeezed onto the line z2 = 2 z1: covariance has rank 1 (eigh may give ~ -1e-16)
    t = np.random.default_rng(1).standard_normal(500)
    mean, cov = latent.fit(np.stack([t, 2 * t], 1))
    Z = latent.sample(1000, mean, cov, np.random.default_rng(2))
    assert np.isfinite(Z).all()
    np.testing.assert_allclose(Z[:, 1] - mean[1], 2 * (Z[:, 0] - mean[0]), atol=1e-6)


def test_decode_in_unit_range():
    torch.manual_seed(0)
    X = latent.decode(models.AE(), np.array([[0.0, 0.0], [1e4, -1e4]]))
    assert X.shape == (2, 784) and X.dtype == np.float32
    assert np.isfinite(X).all() and X.min() >= 0 and X.max() <= 1
