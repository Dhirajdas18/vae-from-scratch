import numpy as np
import pytest
import torch

from vae import data, models, train

needs_data = pytest.mark.skipif(
    not data.available(), reason="Fashion-MNIST not cached; set VAE_DOWNLOAD=1 to fetch it")


def test_cache_key_changes():
    base = train.cache_key("ae", **train.SETTINGS)
    assert len(base) == 8
    assert train.cache_key("ae", **train.SETTINGS) == base
    for k, v in (("epochs", 16), ("batch", 64), ("lr", 2e-3), ("latent", 3)):
        assert train.cache_key("ae", **{**train.SETTINGS, k: v}) != base
    assert train.cache_key("judge", **train.SETTINGS) != base


@needs_data
def test_train_small_runs():
    _, hist = train.train("ae", seed=0, epochs=2, limit=512)
    assert len(hist["val"]) == 2 and np.isfinite(hist["val"]).all()
    assert hist["val"][1] < hist["val"][0]


@needs_data
def test_same_seed_same_weights():
    a, _ = train.train("ae", seed=3, epochs=1, limit=512)
    b, _ = train.train("ae", seed=3, epochs=1, limit=512)
    for (k, v), w in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(v, w), k


def test_ae_key_unchanged():
    assert train.cache_key("ae", **train.SETTINGS) == "3ed28a23"  # topic 1's run files stay valid
    assert train.cache_key("vae", **train.SETTINGS) != "3ed28a23"


@needs_data
def test_vae_small_runs():
    model, hist = train.train("vae", seed=0, epochs=2, limit=512)
    assert isinstance(model, models.VAE)
    assert len(hist["val"]) == 2 and np.isfinite(hist["val"]).all()
    assert hist["val"][1] < hist["val"][0]


@needs_data
def test_vae_same_seed_same_weights():
    a, _ = train.train("vae", seed=3, epochs=1, limit=512)
    b, _ = train.train("vae", seed=3, epochs=1, limit=512)
    for (k, v), w in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(v, w), k


def test_beta_key():
    vae1 = train.cache_key("vae", **train.SETTINGS)
    assert vae1 == "4c0235e8"  # topic 2's VAE runs stay valid: beta 1 is not in the key
    assert train.run_key("vae", 15, 1.0) == vae1
    keys = {train.run_key("vae", 15, b) for b in (0.5, 1.0, 2.0, 4.0)}
    assert len(keys) == 4


def test_latent_key():
    assert train.run_key("vae", 15, 1.0, 2) == "4c0235e8"  # latent 2: topic 2's runs stay valid
    assert len({train.run_key("vae", 15, 1.0, d) for d in (2, 8, 32)}) == 3


@needs_data
def test_cvae_small_runs_and_repeats():
    a, hist = train.train("cvae", seed=3, epochs=2, limit=512)
    assert isinstance(a, models.CVAE) and hist["val"][1] < hist["val"][0]
    b, _ = train.train("cvae", seed=3, epochs=2, limit=512)
    for (k, v), w in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(v, w), k
