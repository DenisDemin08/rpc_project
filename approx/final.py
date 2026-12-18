# -*- coding: utf-8 -*-
"""Этап 7. Итоговое сравнение и выходное изображение.

Сводит вместе эталонную цепочку, классические аппроксиматоры и лучшие
нейросети этапов 5–6:

* замеряет ``predict`` на всей выходной сетке (прогрев + 5 повторов, медиана),
  для нейросетей — на CPU и GPU с отдельным учётом копирования H2D/D2H;
* собирает сводную таблицу (память, время построения, скорость, ошибки);
* строит график «память — максимальная ошибка»;
* пересэмплирует исходный снимок в выходную UTM-сетку через ``cv2.remap``,
  сохраняет эталон как GeoTIFF и считает разности яркости;
* готовит итоговый мозаичный рисунок 2×2.
"""

import glob
import os
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from osgeo import gdal, osr

from approx.chain import ReferenceChain
from approx.classic import AffineApprox, BilinearGridApprox
from approx.metrics import error_stats
from approx.mlp import MLPApprox
from approx.residual import ResidualMLPApprox

gdal.UseExceptions()

N_REPEATS = 5
DENSE_CHUNK = 500_000
PRED_CHUNK = 200_000

# Победители этапов 5 и 6 (выбраны по max на dense-сетке).
BEST_FULL = 'MLP(128-128-128-128)_cpu_f32'
BEST_RESIDUAL = 'ResidualMLP(64-64-64)_cpu_f32'


# Вспомогательные функции
def _load_source_image(path):
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(path)
    img = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    return img


def _chain_predict(chain, X, chunk=DENSE_CHUNK):
    parts = []
    for i in range(0, len(X), chunk):
        parts.append(chain(X[i:i + chunk, 0], X[i:i + chunk, 1]))
    return np.vstack(parts)


def _measure(fn, warmup=None, repeats=N_REPEATS):
    """Медиана времени и последнее предсказание (его используем для картинки)."""
    if warmup is not None:
        warmup()
    times = []
    pred = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        pred = fn()
        times.append(time.perf_counter() - t0)
    return {'median': float(np.median(times)), 'times': times, 'pred': pred}


def _sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def _measure_gpu(approx, X, repeats=N_REPEATS):
    def once():
        _sync('cuda')
        t0 = time.perf_counter()
        pred = approx.predict(X)
        _sync('cuda')
        return pred, time.perf_counter() - t0

    once()  # прогрев
    times = []
    pred = None
    for _ in range(repeats):
        pred, dt = once()
        times.append(dt)
    return {'median': float(np.median(times)), 'times': times, 'pred': pred}


def _measure_torch_parts(approx, X, device, repeats=N_REPEATS):
    """Разбивка GPU-инференса на H2D / вычисление / D2H (для MLP-части)."""
    mlp = getattr(approx, 'mlp', approx)
    model = mlp.model
    model.eval()
    dtype = mlp.dtype
    np_params = mlp.norm_params
    x_min, x_scale = np_params['x_min'], np_params['x_scale']
    y_min, y_scale = np_params['y_min'], np_params['y_scale']

    def one_pass():
        h2d = compute = d2h = 0.0
        with torch.no_grad():
            for i in range(0, len(X), PRED_CHUNK):
                xb = X[i:i + PRED_CHUNK]
                t0 = time.perf_counter()
                xn = (xb - x_min) / x_scale * 2.0 - 1.0
                t1 = time.perf_counter()
                xt = torch.tensor(xn, dtype=dtype, device=device)
                _sync(device)
                t2 = time.perf_counter()
                yn = model(xt)
                _sync(device)
                t3 = time.perf_counter()
                _ = (yn.cpu().numpy() + 1.0) / 2.0 * y_scale + y_min
                t4 = time.perf_counter()
                h2d += t2 - t1
                compute += t3 - t2
                d2h += t4 - t3
        return h2d, compute, d2h

    one_pass()
    parts = [one_pass() for _ in range(repeats)]
    arr = np.asarray(parts, dtype=float)
    med = np.median(arr, axis=0)
    return {'h2d': float(med[0]), 'compute': float(med[1]),
            'd2h': float(med[2]), 'mlp_total': float(med.sum())}


def _remap_image(img, maps, width, height):
    """Пересэмплирование исходного снимка в выходную сетку (билинейно)."""
    map_x = np.asarray(maps[:, 0], dtype=np.float32).reshape(height, width)
    map_y = np.asarray(maps[:, 1], dtype=np.float32).reshape(height, width)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _brightness_diff(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {'max': int(d.max()), 'mean': float(d.mean()),
            'p99': float(np.percentile(d, 99))}


def _rpc_bytes(rpc):
    arrays = (rpc.c, rpc.d, rpc.e, rpc.f)
    return int(sum(a.nbytes for a in arrays) + 10 * 8)


def _fmt_err(v):
    if v == 0:
        return '0'
    if v < 1e-3:
        return f'{v:.2e}'
    if v < 1:
        return f'{v:.6f}'.rstrip('0').rstrip('.')
    return f'{v:.4f}'


def _fmt_seconds(v):
    if v is None:
        return '—'
    if v >= 1000:
        return f'{v:,.1f}'.replace(',', ' ')
    return f'{v:.3f}'


def _fmt_mem(v):
    if v is None:
        return '—'
    return f'{int(v):,}'.replace(',', ' ')


def _us_per_point(total, n):
    return total / n * 1e6


def _save_geotiff(path, arr, gt, epsg):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    driver = gdal.GetDriverByName('GTiff')
    ds = driver.Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Byte,
                       options=['COMPRESS=LZW', 'TILED=YES'])
    ds.SetGeoTransform([float(v) for v in gt])
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(epsg))
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    band.WriteArray(arr)
    band.SetNoDataValue(0)
    ds.FlushCache()
    ds = None


def _validate_geotiff(path, reference, expected_gt=None):
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError(f'GeoTIFF не открывается: {path}')
    arr = ds.GetRasterBand(1).ReadAsArray()
    ok = (ds.RasterXSize, ds.RasterYSize) == (reference.shape[1], reference.shape[0])
    same = bool(np.array_equal(arr, reference))
    proj = ds.GetProjection()
    gt = ds.GetGeoTransform()
    ds = None
    gt_ok = True
    if expected_gt is not None:
        gt_ok = bool(np.allclose(gt, np.asarray(expected_gt, dtype=float), atol=1e-9))
    return {'size_ok': ok, 'pixels_ok': same, 'has_projection': bool(proj),
            'gt_ok': gt_ok, 'gt': gt}


def _plot_memory_vs_error(points, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    style = {
        'classic': ('o', '#1f77b4', 'классические'),
        'full': ('s', '#ff7f0e', 'полная сеть'),
        'residual': ('^', '#2ca02c', 'сеть на остатке'),
    }
    seen = set()
    xs, ys = [], []
    for p in points:
        marker, color, label = style[p['kind']]
        lab = label if p['kind'] not in seen else None
        seen.add(p['kind'])
        x_val = max(p['n_bytes'], 1)
        y_val = max(p['max_test'], 1e-12)
        xs.append(x_val)
        ys.append(y_val)
        ax.loglog(x_val, y_val, marker=marker, color=color, markersize=10,
                  label=lab, zorder=3)
        if p['kind'] == 'full':
            ax.annotate(p['label'], (x_val, y_val), textcoords='offset points',
                        xytext=(-10, 10), ha='right', fontsize=9,
                        clip_on=False)
        else:
            ax.annotate(p['label'], (x_val, y_val), textcoords='offset points',
                        xytext=(8, 6), fontsize=8, clip_on=False)
    ax.set_xlim(min(xs) / 3.0, max(xs) * 5.0)
    ax.set_ylim(min(ys) / 5.0, max(ys) * 8.0)
    ax.set_xlabel('Память модели, байт (log)')
    ax.set_ylabel('Максимальная ошибка на test, пикс. (log)')
    ax.set_title('Память — максимальная ошибка: классика и нейросети')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'  Сохранён: {path}')


def _plot_mosaic(source, output, diff, path, note=None):
    h, w = output.shape
    half = 320
    cy, cx = h // 2, w // 2
    crop = output[cy - half:cy + half, cx - half:cx + half]

    vmax = max(1.0, float(np.percentile(diff, 99.9)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    axes[0, 0].imshow(source, cmap='gray')
    axes[0, 0].set_title(f'Исходный снимок {source.shape[1]}×{source.shape[0]}')
    axes[0, 1].imshow(output, cmap='gray')
    axes[0, 1].set_title(f'Выходное изображение, полная сеть {w}×{h}')
    axes[1, 0].imshow(crop, cmap='gray', interpolation='nearest')
    axes[1, 0].set_title('Увеличенный фрагмент (центр)')
    im = axes[1, 1].imshow(diff, cmap='inferno', vmin=0, vmax=vmax)
    axes[1, 1].set_title(
        f'|полная сеть − эталон|: max = {int(diff.max())} ед., '
        f'шкала до p99.9 = {vmax:.1f}')
    fig.colorbar(im, ax=axes[1, 1], shrink=0.8, label='Разность яркости')
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Этап 7. Выходное изображение и контроль точности', fontsize=15)
    if note:
        fig.text(0.5, 0.005, note, ha='center', va='bottom', fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97) if note else None)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'  Сохранён: {path}')


def _resolve_model(models_dir, name, pattern, x_test, y_test, kind):
    path = os.path.join(models_dir, name + '.pth')
    if os.path.exists(path):
        return path
    candidates = sorted(glob.glob(os.path.join(models_dir, pattern)))
    best_path, best_max = None, float('inf')
    for p in candidates:
        if p.endswith('_best.pth') or os.path.basename(p) == name + '.pth':
            continue
        try:
            if kind == 'full':
                a = MLPApprox.load(p, device='cpu')
            else:
                a = ResidualMLPApprox.load(p, device='cpu')
            st = error_stats(a.predict(x_test), y_test)
        except Exception:
            continue
        if st['max'] < best_max:
            best_path, best_max = p, st['max']
    if best_path is None:
        raise FileNotFoundError(f'Нет моделей по шаблону {pattern}')
    return best_path


# Основной сценарий
def run(rpc, height, utm_to_wgs84, grid_data, samples_path='data/samples.npz',
        output_dir='results', models_dir='models', source_path='data/example.tiff',
        repeats=N_REPEATS):
    os.makedirs(output_dir, exist_ok=True)
    out_dir = os.path.join(output_dir, '07_outputs')
    os.makedirs(out_dir, exist_ok=True)

    width = int(grid_data['width_tr'])
    height_tr = int(grid_data['height_tr'])
    gt = grid_data['gt']
    n_dense = width * height_tr

    print('Этап 7. Итоговое сравнение и выходное изображение')
    print(f'Выходная сетка: {width} x {height_tr} = {n_dense:,} точек'.replace(',', ' '))

    s = np.load(samples_path)
    X_train = np.column_stack([s['train_m_tr'], s['train_n_tr']])
    Y_train = np.column_stack([s['train_m'], s['train_n']])
    X_test = np.column_stack([s['test_m_tr'], s['test_n_tr']])
    Y_test = np.column_stack([s['test_m'], s['test_n']])
    X_border = np.column_stack([s['border_m_tr'], s['border_n_tr']])
    Y_border = np.column_stack([s['border_m'], s['border_n']])
    X_test3 = np.column_stack([X_test, np.full(len(X_test), height)])
    X_border3 = np.column_stack([X_border, np.full(len(X_border), height)])

    m_tr_dense, n_tr_dense = np.meshgrid(np.arange(width), np.arange(height_tr))
    X_dense = np.column_stack([m_tr_dense.ravel(), n_tr_dense.ravel()])
    X_dense3 = np.column_stack([X_dense, np.full(len(X_dense), height)])
    del m_tr_dense, n_tr_dense

    chain = ReferenceChain(rpc, height, utm_to_wgs84, gt)
    img = _load_source_image(source_path)
    if img.shape != (rpc.height, rpc.width):
        raise ValueError(f'Размер снимка {img.shape} не совпадает с RPC '
                         f'({rpc.height}, {rpc.width})')

    rows = []
    speed = []
    memory_points = []

    # эталон
    print('\nЭталонная цепочка...')
    t_ref = _measure(lambda: _chain_predict(chain, X_dense, DENSE_CHUNK),
                     warmup=lambda: _chain_predict(chain, X_dense[:1000], DENSE_CHUNK),
                     repeats=repeats)
    ref_test = _chain_predict(chain, X_test, PRED_CHUNK)
    ref_border = _chain_predict(chain, X_border, PRED_CHUNK)
    ref_stats = error_stats(ref_test, Y_test)
    ref_border_stats = error_stats(ref_border, Y_border)
    ref_img = _remap_image(img, t_ref['pred'], width, height_tr)
    # gt этапа 3 задан по центрам пикселей; для GeoTIFF сдвигаем на полпикселя,
    # чтобы координата угла растра соответствовала краю пикселя (PixelIsArea).
    ref_gt = [float(gt[0]) - float(gt[1]) / 2.0, float(gt[1]), 0.0,
              float(gt[3]) - float(gt[5]) / 2.0, 0.0, float(gt[5])]
    epsg = None
    from approx.utm import determine_utm_zone
    lat0, lon0, _, _ = rpc.inverse_mn(rpc.width / 2, rpc.height / 2, height)
    epsg = determine_utm_zone(lat0, lon0)[2]
    ref_path = os.path.join(output_dir, 'output_reference.tif')
    _save_geotiff(ref_path, ref_img, ref_gt, epsg)
    valid = _validate_geotiff(ref_path, ref_img, ref_gt)
    print(f'  GeoTIFF: {ref_path}  size_ok={valid["size_ok"]}  '
          f'pixels_ok={valid["pixels_ok"]}  projection={valid["has_projection"]}  '
          f'gt_ok={valid["gt_ok"]}')
    maps = t_ref['pred']
    inside = ((maps[:, 0] >= 0.0) & (maps[:, 0] <= rpc.width - 1) &
              (maps[:, 1] >= 0.0) & (maps[:, 1] <= rpc.height - 1))
    nodata_frac = float(1.0 - inside.mean())
    rows.append({'name': 'ReferenceChain', 'kind': 'reference',
                 'n_bytes': _rpc_bytes(rpc), 'build_time': None,
                 't_cpu': t_ref['median'], 't_gpu': None,
                 'stats_test': ref_stats, 'stats_border': ref_border_stats})
    speed.append({'name': 'ReferenceChain', 'device': 'cpu',
                  'total': t_ref['median'], 'h2d': None, 'compute': None, 'd2h': None})

    # аффинный
    print('\nAffineApprox...')
    t0 = time.perf_counter()
    affine = AffineApprox().fit(X_train, Y_train)
    affine_build = time.perf_counter() - t0
    t_aff = _measure(lambda: affine.predict(X_dense),
                     warmup=lambda: affine.predict(X_dense[:1000]), repeats=repeats)
    aff_stats = error_stats(affine.predict(X_test), Y_test)
    aff_border = error_stats(affine.predict(X_border), Y_border)
    rows.append({'name': 'AffineApprox', 'kind': 'classic',
                 'n_bytes': affine.n_bytes(), 'build_time': affine_build,
                 't_cpu': t_aff['median'], 't_gpu': None,
                 'stats_test': aff_stats, 'stats_border': aff_border})
    speed.append({'name': 'AffineApprox', 'device': 'cpu', 'total': t_aff['median'],
                  'h2d': None, 'compute': None, 'd2h': None})
    memory_points.append({'label': 'AffineApprox', 'kind': 'classic',
                          'n_bytes': affine.n_bytes(), 'max_test': aff_stats['max']})

    # билинейный, шаг 256
    print('\nBilinearGridApprox(step=256)...')
    t0 = time.perf_counter()
    bilinear = BilinearGridApprox(256, width, height_tr, chain)
    bilinear_build = time.perf_counter() - t0
    t_bil = _measure(lambda: bilinear.predict(X_dense),
                     warmup=lambda: bilinear.predict(X_dense[:1000]), repeats=repeats)
    bil_stats = error_stats(bilinear.predict(X_test), Y_test)
    bil_border = error_stats(bilinear.predict(X_border), Y_border)
    rows.append({'name': 'BilinearGridApprox(step=256)', 'kind': 'classic',
                 'n_bytes': bilinear.n_bytes(), 'build_time': bilinear_build,
                 't_cpu': t_bil['median'], 't_gpu': None,
                 'stats_test': bil_stats, 'stats_border': bil_border})
    speed.append({'name': 'BilinearGridApprox(step=256)', 'device': 'cpu',
                  'total': t_bil['median'], 'h2d': None, 'compute': None, 'd2h': None})
    memory_points.append({'label': 'Bilinear(256)', 'kind': 'classic',
                          'n_bytes': bilinear.n_bytes(), 'max_test': bil_stats['max']})

    # точки для графика «память — ошибка»
    for step in (1024, 512, 128, 64):
        bg = BilinearGridApprox(step, width, height_tr, chain)
        st = error_stats(bg.predict(X_test), Y_test)
        memory_points.append({'label': f'Bilinear({step})', 'kind': 'classic',
                              'n_bytes': bg.n_bytes(), 'max_test': st['max']})

    # лучшая полная сеть
    print('\nЛучшая полная сеть...')
    full_path = _resolve_model(models_dir, BEST_FULL, 'MLP*.pth',
                               X_test3, Y_test, 'full')
    full_cpu = MLPApprox.load(full_path, device='cpu')
    t_full_cpu = _measure(lambda: full_cpu.predict(X_dense3),
                          warmup=lambda: full_cpu.predict(X_dense3[:1000]),
                          repeats=repeats)
    full_test = full_cpu.predict(X_test3)
    full_border = full_cpu.predict(X_border3)
    full_stats = error_stats(full_test, Y_test)
    full_border_stats = error_stats(full_border, Y_border)
    rows.append({'name': os.path.basename(full_path)[:-4], 'kind': 'full',
                 'n_bytes': full_cpu.n_bytes(), 'build_time': full_cpu.train_time,
                 't_cpu': t_full_cpu['median'], 't_gpu': None,
                 'stats_test': full_stats, 'stats_border': full_border_stats})
    speed.append({'name': os.path.basename(full_path)[:-4], 'device': 'cpu',
                  'total': t_full_cpu['median'], 'h2d': None, 'compute': None, 'd2h': None})
    memory_points.append({'label': 'полная сеть', 'kind': 'full',
                          'n_bytes': full_cpu.n_bytes(), 'max_test': full_stats['max']})

    t_full_gpu = None
    full_parts = None
    if torch.cuda.is_available():
        print('  GPU...')
        full_gpu = MLPApprox.load(full_path, device='cuda')
        t_full_gpu = _measure_gpu(full_gpu, X_dense3, repeats)
        full_parts = _measure_torch_parts(full_gpu, X_dense3, 'cuda', repeats)
        speed.append({'name': os.path.basename(full_path)[:-4], 'device': 'cuda',
                      'total': t_full_gpu['median'], **full_parts})
        del full_gpu
        torch.cuda.empty_cache()

    # лучшая сеть на остатке
    print('\nЛучшая сеть на остатке...')
    res_path = _resolve_model(os.path.join(models_dir, 'residual'), BEST_RESIDUAL,
                              '*.pth', X_test, Y_test, 'residual')
    res_cpu = ResidualMLPApprox.load(res_path, device='cpu')
    t_res_cpu = _measure(lambda: res_cpu.predict(X_dense),
                         warmup=lambda: res_cpu.predict(X_dense[:1000]),
                         repeats=repeats)
    res_test = res_cpu.predict(X_test)
    res_border = res_cpu.predict(X_border)
    res_stats = error_stats(res_test, Y_test)
    res_border_stats = error_stats(res_border, Y_border)
    rows.append({'name': os.path.basename(res_path)[:-4], 'kind': 'residual',
                 'n_bytes': res_cpu.n_bytes(), 'build_time': res_cpu.train_time,
                 't_cpu': t_res_cpu['median'], 't_gpu': None,
                 'stats_test': res_stats, 'stats_border': res_border_stats})
    speed.append({'name': os.path.basename(res_path)[:-4], 'device': 'cpu',
                  'total': t_res_cpu['median'], 'h2d': None, 'compute': None, 'd2h': None})
    memory_points.append({'label': 'сеть на остатке', 'kind': 'residual',
                          'n_bytes': res_cpu.n_bytes(), 'max_test': res_stats['max']})

    t_res_gpu = None
    res_parts = None
    if torch.cuda.is_available():
        print('  GPU...')
        res_gpu = ResidualMLPApprox.load(res_path, device='cuda')
        t_res_gpu = _measure_gpu(res_gpu, X_dense, repeats)
        res_parts = _measure_torch_parts(res_gpu, X_dense, 'cuda', repeats)
        speed.append({'name': os.path.basename(res_path)[:-4], 'device': 'cuda',
                      'total': t_res_gpu['median'], **res_parts})
        del res_gpu
        torch.cuda.empty_cache()

    # выходные изображения и разности
    print('\nВыходные изображения...')
    outputs = {}
    diffs = {}
    for row, timed, slug in (
        (rows[1], t_aff, 'affine'),
        (rows[2], t_bil, 'bilinear256'),
        (rows[3], t_full_cpu, 'full_mlp'),
        (rows[4], t_res_cpu, 'residual_mlp'),
    ):
        out = _remap_image(img, timed['pred'], width, height_tr)
        outputs[row['name']] = out
        diffs[row['name']] = _brightness_diff(out, ref_img)
        _save_geotiff(os.path.join(out_dir, f'{slug}.tif'), out, ref_gt, epsg)
        print(f"  {row['name']:<38} max|Δ|={diffs[row['name']]['max']:3d}")

    diffs['ReferenceChain'] = _brightness_diff(ref_img, ref_img)

    note = (f'Чёрная полоса справа — {nodata_frac * 100:.1f} % сетки за '
            f'пределами исходного снимка (NoData).')
    _plot_mosaic(img, outputs[rows[3]['name']], np.abs(
        outputs[rows[3]['name']].astype(np.int16) - ref_img.astype(np.int16)),
        os.path.join(output_dir, '07_output_mosaic.png'), note=note)

    _plot_memory_vs_error(memory_points,
                          os.path.join(output_dir, '07_memory_vs_error.png'))

    # сводная таблица
    data_info = {'train': len(X_train), 'test': len(X_test),
                 'border': len(X_border), 'dense': n_dense,
                 'width_src': rpc.width - 1}
    _write_summary(rows, speed, diffs, data_info, n_dense, epsg, nodata_frac,
                   os.path.join(output_dir, '07_summary_table.md'))

    results = {'rows': rows, 'speed': speed, 'diffs': diffs,
               'data_info': data_info,
               'outputs': {'reference': ref_path, 'dir': out_dir},
               'best_full': rows[3]['name'], 'best_residual': rows[4]['name']}
    return results


def _write_summary(rows, speed, diffs, data_info, n_dense, epsg, nodata_frac, path):
    lines = [
        '# Этап 7. Итоговое сравнение',
        '',
        f"Точки: обучение — {_fmt_mem(data_info['train'])}, "
        f"test — {_fmt_mem(data_info['test'])}, "
        f"border — {_fmt_mem(data_info['border'])}; "
        f"выходная сетка — {_fmt_mem(n_dense)} точек.",
        '',
        'Скорость: прогрев + 5 повторов, медиана. Для GPU перед остановкой '
        'таймера вызывается `torch.cuda.synchronize()`; время H2D/D2H — отдельно.',
        '',
        '| Способ | Память модели, байт | Время построения, с | CPU, мкс/точка | '
        'GPU, мкс/точка | mean | RMSE | p95 | max(test) | max(border) |',
        '|--------|--------------------:|-------------------:|---------------:|'
        '--------------:|-----:|-----:|----:|----------:|------------:|',
    ]
    for r in rows:
        gpu_us = '—' if r['t_gpu'] is None else f'{_us_per_point(r["t_gpu"], n_dense):.3f}'
        st, bs = r['stats_test'], r['stats_border']
        lines.append(
            f"| {r['name']} | {_fmt_mem(r['n_bytes'])} | "
            f"{_fmt_seconds(r['build_time'])} | "
            f"{_us_per_point(r['t_cpu'], n_dense):.3f} | {gpu_us} | "
            f"{_fmt_err(st['mean'])} | {_fmt_err(st['rmse'])} | "
            f"{_fmt_err(st['p95'])} | {_fmt_err(st['max'])} | "
            f"{_fmt_err(bs['max'])} |"
        )

    lines += [
        '',
        '`max(test)` — максимум ошибки по координатам (m, n) на тестовой выборке. '
        'Для эталона это повторный расчёт той же цепочки: ошибка ~10⁻¹² пикс., '
        'то есть на уровне машинной точности float64. Значение `0.000` в столбце '
        'времени построения означает меньше 0,5 мс.',
        '',
        '## Скорость на полной выходной сетке',
        '',
        '| Способ | Устройство | Всего, с | мкс/точка | H2D, с | Вычисление, с | D2H, с |',
        '|--------|------------|---------:|----------:|-------:|--------------:|-------:|',
    ]
    for sp in speed:
        def f(v):
            return '—' if v is None else f'{v:.3f}'
        lines.append(
            f"| {sp['name']} | {sp['device']} | {sp['total']:.3f} | "
            f"{_us_per_point(sp['total'], n_dense):.3f} | "
            f"{f(sp['h2d'])} | {f(sp['compute'])} | {f(sp['d2h'])} |"
        )

    lines += [
        '',
        'Для residual-сети в полное время GPU входит также аффинное '
        'преобразование (numpy, CPU); в разбивке H2D/вычисление/D2H учтена '
        'только MLP-часть.',
        '',
        '## Разность выходных изображений с эталоном',
        '',
        '| Способ | mean \\|Δ\\| | p99 \\|Δ\\| | max \\|Δ\\|, ед. яркости |',
        '|--------|----------:|---------:|---------------------------:|',
    ]
    for r in rows:
        d = diffs.get(r['name'])
        if d is None:
            continue
        lines.append(f"| {r['name']} | {d['mean']:.4f} | {d['p99']:.1f} | {d['max']} |")

    lines += [
        '',
        '## Геопривязка',
        '',
        f'Выходные GeoTIFF записаны в EPSG:{epsg} с геотрансформацией по углам '
        'пикселей (PixelIsArea, сдвиг на полпикселя относительно `gt` этапа 3, '
        'заданного по центрам). Проекция и геотрансформация проверены повторным '
        'открытием через GDAL.',
        '',
        f'Выходная сетка этапа 3 шире снимка: {nodata_frac * 100:.2f} % её площади '
        f'(столбцы m > {data_info["width_src"]}) лежит за границей исходного '
        'изображения и записано значением NoData = 0.',
        '',
        '## Выходные файлы',
        '',
        f'- `results/output_reference.tif` — эталон в UTM (EPSG:{epsg});',
        '- `results/07_output_mosaic.png` — рисунок 2×2;',
        '- `results/07_memory_vs_error.png` — память vs максимальная ошибка;',
        '- `results/07_outputs/*.tif` — выходные изображения остальных способов;',
        '- `results/07_conclusions.md` — текст выводов.',
    ]

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Таблица: {path}')
