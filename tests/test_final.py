import numpy as np

from approx.final import (_brightness_diff, _fmt_err, _remap_image,
                          _us_per_point)


def test_remap_identity():
    """При тождественной карте cv2.remap возвращает исходный снимок."""
    img = np.arange(30, dtype=np.uint8).reshape(5, 6)
    rows, cols = np.meshgrid(np.arange(5), np.arange(6), indexing='ij')
    maps = np.column_stack([cols.ravel(), rows.ravel()])
    out = _remap_image(img, maps, 6, 5)
    assert out.shape == img.shape
    np.testing.assert_array_equal(out, img)


def test_brightness_diff():
    a = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    b = np.array([[13, 18], [30, 36]], dtype=np.uint8)
    d = _brightness_diff(a, b)
    assert d['max'] == 4
    assert abs(d['mean'] - (3 + 2 + 0 + 4) / 4) < 1e-12


def test_format_helpers():
    assert _fmt_err(0) == '0'
    assert _fmt_err(1e-6).endswith('e-06')
    assert _us_per_point(1.0, 1_000_000) == 1.0
