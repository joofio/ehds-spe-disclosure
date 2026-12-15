import numpy as np
import funnel_w0 as fw
from peerbench.central import kpi_release as kr


def fixture():
    rng = np.random.default_rng(3)
    H = 9
    V = rng.uniform(150, 900, H); E = V * rng.uniform(2.5, 4.5, H)
    W = V * rng.uniform(-0.3, 0.3, H)
    X = V * rng.normal(0, 0.06, H) + rng.normal(0, 1, H) * np.sqrt(V)
    peers = {0: [1, 2], 1: [0, 2], 2: [0, 1], 3: [4, 5], 4: [3, 5], 5: [3, 4], 6: [7, 8], 7: [6, 8], 8: [6, 7]}
    return X, E, V, W, peers


def test_w0_imported_not_copied_and_z_contrast_matches_batch_and_formula():
    assert "w0_funnel" in fw.__file__
    X, E, V, W, peers = fixture()
    z, t2 = fw.z_contrast(X, E, V, W, peers)
    zb, tb = fw.z_contrast_batch(X[None], E, V, W, kr.peer_matrix(peers, 9))
    assert np.abs(z - zb[0]).max() < 1e-10 and abs(t2 - tb[0]) < 1e-12
    r = fw.oe_ref(X, E, V, W, peers)
    y, v = fw.u_hat(X, V)
    t2m = fw.tau2_dl(y, v)
    manual = (r["oe"] - 1) / np.sqrt(r["s"] ** 2 + r["c"] ** 2 * t2m * (1 + r["q"]) + r["c"] ** 2 / r["VP"])
    assert np.abs(z - manual).max() < 1e-10
