import numpy as np
import pytest

from approx.classic import AffineApprox, BilinearGridApprox


def test_affine_recovers_affine_map():
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1000, size=(200, 2))
    A = np.array([[1.5, 0.3], [-0.2, 2.1]])
    b = np.array([10.0, -5.0])
    y = x @ A + b

    approx = AffineApprox().fit(x, y)
    pred = approx.predict(x)

    err = float(np.max(np.abs(pred - y)))
    assert err < 1e-9, f"Ошибка восстановления аффинного отображения: {err:.3e}"


def test_bilinear_exact_at_nodes():
    def fake_chain(m, n):
        m_out = 1.3 * m + 0.2 * n + 1e-3 * m * n + 5.0
        n_out = -0.1 * m + 0.9 * n + 2e-4 * m ** 2 - 3.0
        return np.column_stack([m_out, n_out])

    width_tr, height_tr = 100, 80
    bg = BilinearGridApprox(step=20, width_tr=width_tr,
                            height_tr=height_tr, chain=fake_chain)

    for i, m in enumerate(bg.m_nodes):
        for j, n in enumerate(bg.n_nodes):
            pred = bg.predict(np.array([[m, n]]))[0]
            expected = bg.values[i, j]
            assert np.allclose(pred, expected, atol=1e-12), \
                f"Узел ({m}, {n}): pred={pred}, expected={expected}"