"""decoder.js (the browser lab) must decode like PyTorch with the same (shipped float16) weights."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from vae import latent, models, site_data

SITE = Path(__file__).parents[1] / "site"
DECODER_JS = SITE / "decoder.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _js(weights: dict, Z: np.ndarray, tmp_path) -> np.ndarray:
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": weights, "Z": Z.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, decode }} from {json.dumps(DECODER_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
console.log(JSON.stringify(d.Z.map((z) => Array.from(decode(p, z)))));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    return np.array(json.loads(res.stdout))


@pytest.mark.parametrize("kind", ["ae", "vae"])
def test_decoder_js_matches_torch(kind, tmp_path):
    w = json.loads((SITE / "weights" / f"{kind}-s0.json").read_text())
    m = models.AE()  # same decoder shape and keys as the VAE's
    m.decoder.load_state_dict(site_data.decoder_state(w))
    Z = np.random.default_rng(0).normal(0, 4, (50, 2))
    assert np.abs(_js(w, Z, tmp_path) - latent.decode(m, Z)).max() < 1e-3


def test_decoder_js_far_point(tmp_path):
    torch.manual_seed(0)
    w = site_data.decoder_json(models.AE())
    X = _js(w, np.array([[1e4, 1e4], [-1e4, 1e4], [1e4, -1e4], [-1e4, -1e4]]), tmp_path)
    assert np.isfinite(X).all() and X.min() >= 0 and X.max() <= 1


def test_decoder_js_cvae(tmp_path):
    """The conditional decoder takes [z1, z2, one-hot class]: decoder.js needs no change."""
    w = json.loads((SITE / "weights" / "cvae-s0.json").read_text())
    m = models.CVAE()
    m.decoder.load_state_dict(site_data.decoder_state(w))
    rng = np.random.default_rng(0)
    Z, y = rng.normal(0, 2, (40, 2)), np.arange(40) % 10
    inputs = np.concatenate([Z, np.eye(10)[y]], 1)
    assert np.abs(_js(w, inputs, tmp_path) - latent.decode(m, Z, y)).max() < 1e-3
