import json
from pathlib import Path

import numpy as np
import pytest

from vae import site_data

SITE = Path(__file__).parents[1] / "site"


def test_weights_roundtrip():
    import torch

    from vae import models
    torch.manual_seed(0)
    m = models.AE()
    back = site_data.decoder_state(site_data.decoder_json(m))
    for k, v in m.decoder.state_dict().items():
        assert back[k].shape == v.shape
        np.testing.assert_allclose(back[k].numpy(), v.numpy(), atol=2e-3)


@pytest.mark.parametrize("kind", [n for n, _, _ in site_data.LAB_MODELS])
def test_site_files(kind):
    w = json.loads((SITE / "weights" / f"{kind}-s0.json").read_text())
    assert set(w) == {"0.weight", "0.bias", "2.weight", "2.bias"}
    m = json.loads((SITE / "data" / f"map-{kind}.json").read_text())
    assert len(m["z"]) == len(m["label"]) == 2000
    assert np.bincount(m["label"], minlength=10).tolist() == [200] * 10
    (x0, x1), (y0, y1) = m["range"]
    assert x0 < x1 and y0 < y1


def test_grid_file_matches_rule():
    from vae import latent
    g = json.loads((SITE / "data" / "grid.json").read_text())
    np.testing.assert_allclose(np.array(g["z"]), latent.grid(), atol=1e-6)
    assert g["n"] == 12
