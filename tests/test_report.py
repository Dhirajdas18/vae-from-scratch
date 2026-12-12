import json

import numpy as np
import torch

from vae import data, judge, models, report, train


def test_report_topic1_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), rng.integers(0, 10, n)

    monkeypatch.setattr(data, "splits", lambda: {"train": fake(200), "val": fake(50),
                                                 "test": fake(100)})

    def get(kind, seed):
        torch.manual_seed(seed)
        return models.AE().eval(), {"train": [1.0], "val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    torch.manual_seed(0)
    monkeypatch.setattr(judge, "get", lambda: judge.build().eval())
    drawn = []
    real_rng = np.random.default_rng
    monkeypatch.setattr(report.np.random, "default_rng",
                        lambda s=None: drawn.append(s) or real_rng(s))

    report.topic1(tmp_path, seeds=range(2), charts=False)
    t1 = json.loads((tmp_path / "data" / "t1.json").read_text())
    assert 0 <= t1["judge_acc"] <= 1
    for row in ("real", "recon", "prior", "fitted"):
        for m in ("sure", "spread"):
            assert set(t1["judge"][row][m]) == {"mean", "min", "max"}
    assert set(t1["recon_loss"]) == {"mean", "min", "max"}
    assert t1["seeds"] == [0, 1]
    assert drawn == [2000, 2001]  # samples come from default_rng(seed + 2000)


def test_report_topic2_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), rng.integers(0, 10, n)

    fixed = {"train": fake(200), "val": fake(50), "test": fake(100)}
    monkeypatch.setattr(data, "splits", lambda: fixed)

    def get(kind, seed, epochs=15):
        torch.manual_seed(seed)
        hist = {"train": list(range(epochs, 0, -1)), "val": list(range(epochs, 0, -1))}
        return train.MODELS[kind]().eval(), hist

    monkeypatch.setattr(train, "get", get)
    report.topic2(tmp_path, seeds=range(1), charts=False)
    t2 = json.loads((tmp_path / "data" / "t2.json").read_text())
    for k in ("elbo", "rec", "kl", "sigma", "code_std"):
        assert set(t2["vae"][k]) == {"mean", "min", "max"}
    for k in ("rec", "code_std"):
        assert set(t2["ae"][k]) == {"mean", "min", "max"}
    # eps for the test ELBO comes from torch.Generator(seed + 3000)
    model, _ = get("vae", 0)
    eps = torch.randn(100, 2, generator=torch.Generator().manual_seed(3000))
    with torch.no_grad():
        rec, kl = model.parts(torch.from_numpy(data.splits()["test"][0]), eps)
    assert abs(t2["vae"]["rec"]["mean"] - rec.item()) < 1e-3
    assert abs(t2["vae"]["kl"]["mean"] - kl.item()) < 1e-6
    assert t2["curve"]["val_at_15"] == 16 and t2["curve"]["best_epoch"] == 30


def test_report_topic3_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), rng.integers(0, 10, n)

    fixed = {"train": fake(300), "val": fake(50), "test": fake(120)}
    monkeypatch.setattr(data, "splits", lambda: fixed)

    def get(kind, seed, epochs=15):
        torch.manual_seed(seed)
        return train.MODELS[kind]().eval(), {"train": [1.0], "val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    torch.manual_seed(0)
    monkeypatch.setattr(judge, "get", lambda: judge.build().eval())
    drawn = []
    real_rng = np.random.default_rng
    monkeypatch.setattr(report.np.random, "default_rng",
                        lambda s=None: drawn.append(s) or real_rng(s))

    report.topic3(tmp_path, seeds=range(2), charts=False)
    t3 = json.loads((tmp_path / "data" / "t3.json").read_text())
    for row in ("vae_recon", "vae_prior", "vae_grid", "ae_grid"):
        for m in ("sure", "spread"):
            assert set(t3["judge"][row][m]) == {"mean", "min", "max"}
    assert set(t3["copies"]["reference"]) == {"median", "p5", "min"}
    for row in ("vae_recon", "vae_grid", "vae_prior"):  # rebuilt test pictures: the blur control
        for m in ("median", "close", "min"):
            assert set(t3["copies"][row][m]) == {"mean", "min", "max"}
            assert 0 <= t3["copies"][row]["close"]["min"] <= 1
    assert drawn == [2000, 2001]  # the same N(0, I) draws as topic 1's prior row


def test_report_topic4_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), np.arange(n) % 10

    fixed = {"train": fake(300), "val": fake(50), "test": fake(120)}
    monkeypatch.setattr(data, "splits", lambda: fixed)
    asked = []

    def get(kind, seed, epochs=15, beta=1.0):
        asked.append((kind, seed, beta))
        torch.manual_seed(seed + int(10 * beta))
        model = models.AE() if kind == "ae" else models.VAE(beta=beta)
        return model.eval(), {"train": [1.0], "val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    torch.manual_seed(0)
    monkeypatch.setattr(judge, "get", lambda: judge.build().eval())
    drawn = []
    real_rng = np.random.default_rng
    monkeypatch.setattr(report.np.random, "default_rng",
                        lambda s=None: drawn.append(s) or real_rng(s))

    report.topic4(tmp_path, seeds=range(2), charts=False)
    t4 = json.loads((tmp_path / "data" / "t4.json").read_text())
    assert t4["betas"] == [0.5, 1.0, 2.0, 4.0] and t4["walk_k"] == 48 and t4["pairs"] == 45
    for b in ("0.5", "1.0", "2.0", "4.0"):
        for k in ("elbo", "rec", "kl", "code_std", "sure", "spread", "walk_sure", "walk_jump"):
            assert set(t4["vae"][b][k]) == {"mean", "min", "max"}
        assert len(t4["vae"][b]["kl_axis"]) == 2
    for k in ("walk_sure", "walk_jump"):
        assert set(t4["ae"][k]) == {"mean", "min", "max"}
    assert 0 <= t4["crossfade_sure"] <= 1
    assert 0 <= t4["vae_more_even_seeds"] <= 2 and 0 <= t4["ae_surer_seeds"] <= 2
    assert drawn == [2000, 2001] * 4  # the same N(0, I) draws for every beta
    assert {b for k, _, b in asked if k == "vae"} == {0.5, 1.0, 2.0, 4.0}
    # the test ELBO is scored at beta 1 (rebuild + KL), whatever beta trained the network
    model, _ = get("vae", 0, beta=4.0)
    eps = torch.randn(120, 2, generator=torch.Generator().manual_seed(3000))
    with torch.no_grad():
        rec, kl = model.parts(torch.from_numpy(fixed["test"][0]), eps)
    assert abs(t4["vae"]["4.0"]["elbo"]["min"] - (rec + kl).item()) < 1e-3 or \
        abs(t4["vae"]["4.0"]["elbo"]["max"] - (rec + kl).item()) < 1e-3


def test_report_topic5_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), np.arange(n) % 10

    fixed = {"train": fake(300), "val": fake(50), "test": fake(60)}
    monkeypatch.setattr(data, "splits", lambda: fixed)

    def get(kind, seed, epochs=15, beta=1.0, latent=2):
        torch.manual_seed(seed + latent)
        return models.VAE(latent).eval(), {"train": [1.0], "val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    torch.manual_seed(0)
    monkeypatch.setattr(judge, "get", lambda: judge.build().eval())
    drawn = []
    real_rng = np.random.default_rng
    monkeypatch.setattr(report.np.random, "default_rng",
                        lambda s=None: drawn.append(s) or real_rng(s))

    report.topic5(tmp_path, seeds=range(2), charts=False, k=3)
    t5 = json.loads((tmp_path / "data" / "t5.json").read_text())
    assert t5["sizes"] == [2, 8, 32] and t5["k"] == 3
    for d in ("2", "8", "32"):
        for key in ("nll", "elbo", "rec", "kl", "used", "sure", "spread", "params"):
            assert set(t5["vae"][d][key]) == {"mean", "min", "max"}
        assert t5["vae"][d]["used"]["max"] <= int(d)
        assert t5["vae"][d]["nll"]["mean"] <= t5["vae"][d]["elbo"]["mean"] + 50  # loose: k = 3
    assert drawn == [2000, 2001] * 3
    assert 0 < t5["pca_share"] <= 1
    # the log-likelihood uses eps from Generator(seed + 4000)
    from vae import latent
    m, _ = get("vae", 1, latent=8)
    ll = latent.log_likelihood(m, fixed["test"][0], 3, torch.Generator().manual_seed(4001))
    vals = [t5["vae"]["8"]["nll"]["min"], t5["vae"]["8"]["nll"]["max"]]
    assert min(abs(v + ll.mean()) for v in vals) < 1e-6


def test_report_topic6_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), np.arange(n) % 10

    fixed = {"train": fake(300), "val": fake(50), "test": fake(80)}
    monkeypatch.setattr(data, "splits", lambda: fixed)

    def get(kind, seed, epochs=15, beta=1.0, latent=2):
        torch.manual_seed(seed + 7 * (kind == "cvae"))
        return train.MODELS[kind]().eval(), {"train": [1.0], "val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    torch.manual_seed(0)
    jm = judge.build().eval()
    monkeypatch.setattr(judge, "get", lambda: jm)
    drawn = []
    real_rng = np.random.default_rng
    monkeypatch.setattr(report.np.random, "default_rng",
                        lambda s=None: drawn.append(s) or real_rng(s))

    report.topic6(tmp_path, seeds=range(2), charts=False)
    t6 = json.loads((tmp_path / "data" / "t6.json").read_text())
    assert len(t6["real_acc"]) == 10
    for k in ("hit", "sure_hit", "vae_share"):
        assert len(t6["per_class"][k]) == 10
        assert set(t6["overall"][k]) == {"mean", "min", "max"}
        assert all(0 <= r["min"] <= r["max"] <= 1 for r in t6["per_class"][k])
    for k in ("elbo", "rec", "kl", "sure", "spread"):
        assert set(t6["cvae"][k]) == {"mean", "min", "max"}
    assert drawn == [2000, 2001]
    # hits on class c: the judge's top call on the CVAE's decodes of the 1,000 draws asked for c
    from vae import latent
    m, _ = get("cvae", 0)
    Z = real_rng(2000).standard_normal((1000, 2))
    P = judge.probs(latent.decode(m, Z, 3), judge.get())
    hits = [t6["per_class"]["hit"][3]["min"], t6["per_class"]["hit"][3]["max"]]
    assert min(abs(h - (P.argmax(1) == 3).mean()) for h in hits) < 1e-9
