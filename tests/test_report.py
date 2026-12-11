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
