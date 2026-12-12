import numpy as np
import torch
import torch.nn.functional as F

from vae import models, numpy_ae, numpy_vae


def _setup(n, seed=0, scale=1.0):
    torch.manual_seed(seed)
    m = models.AE().double()
    rng = np.random.default_rng(seed)
    x = rng.random((n, 784))
    if scale != 1.0:  # very sure decoder: logits around ±1e3
        with torch.no_grad():
            m.decoder[2].weight.mul_(scale)
            m.decoder[2].bias.mul_(scale)
    return m, x


def _torch(m, x):
    m.zero_grad()
    loss = m.loss(torch.from_numpy(x))
    loss.backward()
    return loss.item(), {k: v.grad.numpy() for k, v in m.named_parameters()}


def test_param_count():
    assert models.n_params(models.AE()) == 806_674


def test_loss_matches_torch():
    for scale in (1.0, 1e4):
        m, x = _setup(6, scale=scale)
        p = numpy_ae.params(m)
        ours, _ = numpy_ae.loss_grads(p, x)
        theirs, _ = _torch(m, x)
        assert np.isfinite(ours)
        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-10)
    big = numpy_ae.forward(p, x)[1]
    assert np.abs(big).max() > 1e2  # the scaled case really has huge logits


def test_grads_match_torch():
    m, x = _setup(88, seed=1)  # the last, short mini-batch of an epoch (55,000 = 429*128 + 88)
    loss, g = numpy_ae.loss_grads(numpy_ae.params(m), x)
    tl, tg = _torch(m, x)
    assert g.keys() == tg.keys()
    for k in g:
        np.testing.assert_allclose(g[k], tg[k], atol=1e-10)


def test_finite_difference():
    m, x = _setup(5, seed=2)
    p = numpy_ae.params(m)
    _, g = numpy_ae.loss_grads(p, x)
    rng = np.random.default_rng(3)
    for _ in range(20):
        k = list(p)[rng.integers(len(p))]
        i = tuple(rng.integers(s) for s in p[k].shape)
        h = 1e-6
        p[k][i] += h
        up = numpy_ae.loss_grads(p, x)[0]
        p[k][i] -= 2 * h
        down = numpy_ae.loss_grads(p, x)[0]
        p[k][i] += h
        num = (up - down) / (2 * h)
        assert abs(num - g[k][i]) <= 1e-6 * max(1.0, abs(num)), (k, i, num, g[k][i])


# ---- VAE ----


def _vae_setup(n, seed=0):
    torch.manual_seed(seed)
    m = models.VAE().double()
    rng = np.random.default_rng(seed)
    return m, rng.random((n, 784)), rng.standard_normal((n, 2))


def _vae_torch(m, x, eps):
    m.zero_grad()
    loss = m.loss(torch.from_numpy(x), torch.from_numpy(eps))
    loss.backward()
    return loss.item(), {k: v.grad.numpy() for k, v in m.named_parameters()}


def test_vae_param_count():
    assert models.n_params(models.VAE()) == 807_700


def test_vae_loss_matches_torch():
    m, x, eps = _vae_setup(6)
    ours, _ = numpy_vae.loss_grads(numpy_ae.params(m), x, eps)
    theirs, _ = _vae_torch(m, x, eps)
    np.testing.assert_allclose(ours, theirs, rtol=1e-12)
    rec, kl = m.parts(torch.from_numpy(x), torch.from_numpy(eps))
    np.testing.assert_allclose(rec.item() + kl.item(), theirs, rtol=1e-12)


def test_vae_grads_match_torch():
    m, x, eps = _vae_setup(88, seed=1)  # same eps on both sides; short last batch
    _, g = numpy_vae.loss_grads(numpy_ae.params(m), x, eps)
    _, tg = _vae_torch(m, x, eps)
    assert g.keys() == tg.keys()
    for k in g:
        np.testing.assert_allclose(g[k], tg[k], atol=1e-10, err_msg=k)


def test_vae_finite_difference():
    m, x, eps = _vae_setup(5, seed=2)
    p = numpy_ae.params(m)
    _, g = numpy_vae.loss_grads(p, x, eps)
    rng = np.random.default_rng(3)
    for k in ("mu.weight", "logvar.weight", "logvar.bias", "encoder.0.weight", "decoder.0.weight"):
        for _ in range(4):
            i = tuple(rng.integers(s) for s in p[k].shape)
            h = 1e-6
            p[k][i] += h
            up = numpy_vae.loss_grads(p, x, eps)[0]
            p[k][i] -= 2 * h
            down = numpy_vae.loss_grads(p, x, eps)[0]
            p[k][i] += h
            num = (up - down) / (2 * h)
            assert abs(num - g[k][i]) <= 1e-6 * max(1.0, abs(num)), (k, i, num, g[k][i])


def test_kl_zero_at_prior():
    assert numpy_vae.kl(np.zeros((3, 2)), np.zeros((3, 2))).tolist() == [0.0, 0.0, 0.0]
    assert models.kl(torch.zeros(3, 2), torch.zeros(3, 2)).tolist() == [0.0, 0.0, 0.0]


def test_kl_matches_monte_carlo():
    """Closed form vs the average of log q(z) - log p(z) over draws z ~ q."""
    mu, lv = np.array([[1.5, -0.4]]), np.array([[-1.2, 0.7]])
    rng = np.random.default_rng(4)
    s = np.exp(0.5 * lv)
    eps = rng.standard_normal((200_000, 2))
    z = mu + eps * s
    log_q = (-0.5 * eps**2 - np.log(s) - 0.5 * np.log(2 * np.pi)).sum(1)
    log_p = (-0.5 * z**2 - 0.5 * np.log(2 * np.pi)).sum(1)
    d = log_q - log_p
    se = d.std() / np.sqrt(len(d))
    closed = numpy_vae.kl(mu, lv)[0]
    assert abs(d.mean() - closed) < 4 * se, (d.mean(), closed, se)
    np.testing.assert_allclose(models.kl(torch.from_numpy(mu), torch.from_numpy(lv)).item(), closed)


def test_extreme_logvar():
    m, x, eps = _vae_setup(4, seed=5)
    for b in (30.0, -30.0):
        with torch.no_grad():
            m.logvar.bias.fill_(b)
        loss, g = numpy_vae.loss_grads(numpy_ae.params(m), x, eps)
        tl, tg = _vae_torch(m, x, eps)
        assert np.isfinite(loss) and np.isfinite(tl)
        assert all(np.isfinite(v).all() for v in g.values())
        assert all(np.isfinite(v).all() for v in tg.values())


def test_beta_loss():
    torch.manual_seed(0)
    m = models.VAE(beta=2.0)
    x = torch.rand(5, 784)
    eps = torch.randn(5, 2)
    rec, k = m.parts(x, eps)
    assert torch.allclose(m.loss(x, eps), rec + 2.0 * k)
    assert models.VAE().beta == 1.0


def test_cvae_shapes_and_loss():
    torch.manual_seed(0)
    m = models.CVAE()
    assert models.n_params(m) == (794 * 512 + 512) + 2 * (512 * 2 + 2) + (12 * 512 + 512) \
        + (512 * 784 + 784)
    x, y = torch.rand(6, 784), torch.tensor([0, 1, 2, 3, 8, 9])
    mu, lv = m.stats(x, y)
    assert mu.shape == lv.shape == (6, 2)
    assert m.decode(mu, y).shape == (6, 784)
    eps = torch.randn(6, 2)
    z = mu + eps * (0.5 * lv).exp()
    rec = F.binary_cross_entropy_with_logits(m.decode(z, y), x, reduction="sum") / 6
    assert torch.allclose(m.loss(x, y, eps), rec + models.kl(mu, lv).mean())
    # the class changes the picture drawn from the same code
    assert not torch.allclose(m.decode(mu, y), m.decode(mu, (y + 1) % 10))
