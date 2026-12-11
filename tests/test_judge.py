import numpy as np

from vae import judge


def test_summary_boundary_and_spread():
    sure = np.full((4, 10), 0.1 / 9)
    sure[:, 0] = 0.9  # exactly 90% sure counts as sure
    out = judge.summary(sure)
    assert out["sure"] == 1.0 and out["spread"] == 0.0 and out["counts"][0] == 4

    flat = np.eye(10) * 0.5 + 0.05  # one call per class, each only 55% sure
    out = judge.summary(flat)
    assert out["sure"] == 0.0
    np.testing.assert_allclose(out["spread"], np.log(10))
    assert out["counts"] == [1] * 10
