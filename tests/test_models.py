import numpy as np
import torch

from vae import models, numpy_ae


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
