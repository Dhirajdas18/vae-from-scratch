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


def _manual_ll(model, X, k, seed):
    """log p(x) by importance sampling, written with torch.distributions (the answer key)."""
    from torch.distributions import Bernoulli, Normal
    x = torch.from_numpy(X)
    with torch.no_grad():
        mu, lv = model.stats(x)
        std = (0.5 * lv).exp()
        eps = torch.randn(k, *mu.shape, generator=torch.Generator().manual_seed(seed))
        z = mu + eps * std
        lpx = Bernoulli(logits=model.decode(z), validate_args=False).log_prob(x).sum(-1)
        lpz = Normal(0.0, 1.0).log_prob(z).sum(-1)
        lqz = Normal(mu, std).log_prob(z).sum(-1)
        return (torch.logsumexp((lpx + lpz - lqz).double(), 0) - np.log(k)).numpy()


@pytest.mark.parametrize("d", [2, 8])
def test_log_likelihood_matches_distributions(d):
    torch.manual_seed(0)
    m = models.VAE(d).eval()
    X = np.random.default_rng(0).random((20, 784), dtype=np.float32)
    got = latent.log_likelihood(m, X, 7, torch.Generator().manual_seed(5), chunk=50)
    np.testing.assert_allclose(got, _manual_ll(m, X, 7, 5), rtol=1e-5)


def test_log_likelihood_chunks():
    """Several chunks: each chunk draws its eps next from the same generator."""
    torch.manual_seed(0)
    m = models.VAE(3).eval()
    X = np.random.default_rng(2).random((20, 784), dtype=np.float32)
    got = latent.log_likelihood(m, X, 4, torch.Generator().manual_seed(9), chunk=7)
    gen = torch.Generator().manual_seed(9)
    want = np.concatenate([latent.log_likelihood(m, X[s:s + 7], 4, gen, chunk=7)
                           for s in (0, 7, 14)])
    np.testing.assert_array_equal(got, want)
    assert got.shape == (20,) and np.isfinite(got).all()


def test_used_axes():
    rng = np.random.default_rng(0)
    mu = rng.standard_normal((100, 4))
    mu[:, 1] = 0.7          # constant: same code for every picture
    mu[:, 3] *= 0.05        # variance 0.0025: below the floor
    assert latent.used_axes(mu) == 2


def test_log_likelihood_beats_one_sample_bound():
    torch.manual_seed(0)
    m = models.VAE(2).eval()
    X = np.random.default_rng(1).random((64, 784), dtype=np.float32)
    k1 = latent.log_likelihood(m, X, 1, torch.Generator().manual_seed(0))
    k50 = latent.log_likelihood(m, X, 50, torch.Generator().manual_seed(1))
    assert k50.mean() > k1.mean()  # more samples: a tighter (higher) bound on log p(x)


def test_pca2():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 5)) * np.array([5.0, 3.0, 0.5, 0.2, 0.1])
    P, share = latent.pca2(Z)
    assert P.shape == (500, 2)
    w = np.sort(np.linalg.eigvalsh(np.cov(Z, rowvar=False)))[::-1]
    np.testing.assert_allclose(P.var(0, ddof=1), w[:2], rtol=1e-8)
    assert share == pytest.approx(w[:2].sum() / w.sum())
    V = np.linalg.lstsq(Z - Z.mean(0), P, rcond=None)[0]  # the directions used
    for j in range(2):
        assert V[np.abs(V[:, j]).argmax(), j] > 0  # sign rule: largest weight positive
