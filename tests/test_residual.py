import numpy as np
import torch

from approx.classic import AffineApprox
from approx.residual import ResidualMLPApprox


def test_residual_not_worse_than_affine_on_affine_map():
    """Если отображение аффинное, остаток нулевой и сеть его не портит."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1000, size=(500, 2))
    A = np.array([[1.5, 0.3], [-0.2, 2.1]])
    b = np.array([10.0, -5.0])
    y = x @ A + b

    affine = AffineApprox().fit(x, y)
    residual = ResidualMLPApprox([8, 8], dtype=torch.float64, device='cpu')
    residual.fit(x, y, epochs=300, batch_size=64, patience=20, log_every=10)

    def max_err(model):
        pred = model.predict(x)
        return float(np.hypot(pred[:, 0] - y[:, 0], pred[:, 1] - y[:, 1]).max())

    err_affine = max_err(affine)
    err_residual = max_err(residual)

    # Малый допуск: сеть не должна ухудшать аффинное приближение.
    assert err_residual <= err_affine + 1e-9, (
        f"Residual={err_residual:.3e} > Affine={err_affine:.3e}")


def test_residual_is_affine_plus_mlp():
    """predict = affine.predict + mlp.predict, остаток мал по сравнению с y."""
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 500, size=(200, 2))
    y = np.column_stack([2.0 * x[:, 0] - 0.5 * x[:, 1] + 3.0,
                         0.25 * x[:, 0] + 1.5 * x[:, 1] - 7.0])
    # небольшая плавная нелинейность
    y[:, 1] += 0.05 * np.sin(x[:, 0] / 70.0)

    model = ResidualMLPApprox([8, 8], dtype=torch.float64, device='cpu')
    model.fit(x, y, epochs=300, batch_size=64, patience=20, log_every=10,
              fast_loader=True)

    pred_composed = (model.affine.predict(x) + model.mlp.predict(x))
    np.testing.assert_allclose(model.predict(x), pred_composed, rtol=0, atol=1e-10)

    rng_model = model.residual_range()
    assert rng_model is not None
    assert rng_model.max() < 1.0, f"остаток должен быть мал: {rng_model}"
