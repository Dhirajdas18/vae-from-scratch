import numpy as np
import pytest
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


def test_grid_points():
    G = latent.grid()
    assert G.shape == (144, 2)
    q = G[:12, 0]  # first row: z1 left to right
    np.testing.assert_allclose(q[0], -1.6448536, atol=1e-6)  # Phi^-1(0.05)
    np.testing.assert_allclose(q, -q[::-1], atol=1e-12)
    assert (np.diff(q) > 0).all()
    assert (G[:12, 1] == G[0, 1]).all() and G[0, 1] == q.max()  # top row = largest z2
    assert G[-1, 1] == q.min() and G[-1, 0] == q.max()


def test_nearest_matches_brute():
    rng = np.random.default_rng(0)
    A, B = rng.random((37, 784)), rng.random((503, 784))
    idx, dist = latent.nearest(A, B, chunk=100)
    D = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    np.testing.assert_array_equal(idx, D.argmin(1))
    np.testing.assert_allclose(dist, D.min(1), rtol=1e-10)


def test_nearest_exact_copy():
    B = np.random.default_rng(1).random((50, 784), dtype=np.float32)
    idx, dist = latent.nearest(B[[7, 3]], B)
    assert idx.tolist() == [7, 3] and (dist >= 0).all() and dist.max() < 1e-3


def test_walk():
    a, b = np.array([1.0, -2.0]), np.array([3.0, 4.0])
    W = latent.walk(a, b, 5)
    assert W.shape == (5, 2)
    np.testing.assert_array_equal(W[0], a)
    np.testing.assert_array_equal(W[-1], b)
    np.testing.assert_allclose(W[2], (a + b) / 2)
    assert latent.jump_share(W) == pytest.approx(1 / 4)  # even steps: 1 / (K - 1)


def test_jump_share():
    still, moved = np.zeros(784), np.ones(784)
    assert latent.jump_share(np.stack([still, still, still, moved, moved])) == pytest.approx(1.0)
    assert latent.jump_share(np.stack([still, still])) == 0.0  # no change at all: no jump
