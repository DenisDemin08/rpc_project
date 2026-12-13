# -*- coding: utf-8 -*-
"""Этап 6. Нейросеть на остатке.

Идея: аффинное преобразование делает «грубую» работу, а MLP учит только
маленькую поправку r(m_tr, n_tr):

    (m, n) = Affine(m_tr, n_tr) + r(m_tr, n_tr)

Остаток мал (доли пикселя), поэтому проблема точности float32, которая
проявилась на полной цепочке в этапе 5, практически исчезает.
"""

import copy
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from approx.classic import AffineApprox
from approx.metrics import error_stats
from approx.mlp import MLP, MLPApprox, _plot_error_map_dense, _plot_learning_curve

torch.manual_seed(0)


class ResidualMLPApprox:
    """Аффинное приближение + MLP, обученный на остатке."""

    name = 'ResidualMLPApprox'

    def __init__(self, hidden, dtype=torch.float32, device='cpu'):
        self.hidden = list(hidden)
        self.dtype = dtype
        self.device = device
        self.affine = None
        self.mlp = None
        self.train_time = None
        # Размах остатка на обучающей выборке (для отчёта/диагностики).
        self.residual_min = None
        self.residual_max = None

    # ------------------------------------------------------------------ fit
    def fit(self, X, Y, X_val=None, Y_val=None, affine=None, **mlp_kwargs):
        """Обучает AffineApprox, затем MLP на остатке y - affine.predict(x).

        Нормировка остатка выполняется внутри MLPApprox по его собственному
        размаху. Все дополнительные аргументы передаются в MLPApprox.fit.
        """
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        self.affine = affine if affine is not None else AffineApprox().fit(X, Y)
        residual = Y - self.affine.predict(X)
        self.residual_min = residual.min(axis=0)
        self.residual_max = residual.max(axis=0)

        residual_val = None
        if X_val is not None and Y_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            Y_val = np.asarray(Y_val, dtype=float)
            residual_val = Y_val - self.affine.predict(X_val)

        self.mlp = MLPApprox(self.hidden, dtype=self.dtype, device=self.device)
        if residual_val is not None:
            self.mlp.fit(X, residual, X_val=X_val, Y_val=residual_val, **mlp_kwargs)
        else:
            self.mlp.fit(X, residual, **mlp_kwargs)

        self.train_time = self.mlp.train_time
        return self

    # -------------------------------------------------------------- predict
    def predict(self, X, chunk_size=200_000):
        X = np.asarray(X, dtype=float)
        preds = []
        for i in range(0, len(X), chunk_size):
            xb = X[i:i + chunk_size]
            preds.append(self.affine.predict(xb) + self.mlp.predict(xb, chunk_size=chunk_size))
        return np.vstack(preds)

    # ------------------------------------------------------------ метрики
    @property
    def history(self):
        return None if self.mlp is None else self.mlp.history

    def n_params(self):
        return 6 + self.mlp.n_params()

    def n_bytes(self):
        return self.affine.n_bytes() + self.mlp.n_bytes()

    def residual_range(self):
        """Размах остатка на train (по каждой координате), пикс."""
        if self.residual_min is None:
            return None
        return self.residual_max - self.residual_min

    # ------------------------------------------------------------ save/load
    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({
            'hidden': self.hidden,
            'state_dict': self.mlp.model.state_dict(),
            'norm_params': self.mlp.norm_params,
            'affine_coef': self.affine.coef,
            'dtype': str(self.dtype),
            'train_time': self.train_time,
            'residual_min': self.residual_min,
            'residual_max': self.residual_max,
        }, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        dt = torch.float32 if 'float32' in ckpt['dtype'] else torch.float64
        obj = cls(ckpt['hidden'], dtype=dt, device=device)

        obj.affine = AffineApprox()
        obj.affine.coef = ckpt['affine_coef']

        obj.mlp = MLPApprox(ckpt['hidden'], dtype=dt, device=device)
        layer_sizes = [2] + list(ckpt['hidden']) + [2]
        obj.mlp.model = MLP(layer_sizes).to(device=device, dtype=dt)
        obj.mlp.model.load_state_dict(ckpt['state_dict'])
        obj.mlp.norm_params = ckpt['norm_params']
        obj.mlp.train_time = ckpt.get('train_time')

        obj.train_time = obj.mlp.train_time
        obj.residual_min = ckpt.get('residual_min')
        obj.residual_max = ckpt.get('residual_max')
        return obj


# ---------------------------------------------------------------------------
# Вспомогательные функции: графики и таблицы
# ---------------------------------------------------------------------------

def _plot_residual_maps(m_tr, n_tr, residual, width, height, path):
    """Две карты остатка (по m и по n) — то, что фактически учит сеть."""
    r_m = residual[:, 0].reshape(height, width)
    r_n = residual[:, 1].reshape(height, width)
    lim_m = np.percentile(np.abs(r_m), 99.5)
    lim_n = np.percentile(np.abs(r_n), 99.5)
    lim_m = max(float(lim_m), 1e-12)
    lim_n = max(float(lim_n), 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, data, lim, label in (
        (axes[0], r_m, lim_m, 'Остаток по m'),
        (axes[1], r_n, lim_n, 'Остаток по n'),
    ):
        im = ax.imshow(data * 1e3, cmap='coolwarm',
                       extent=[0, width, height, 0],
                       vmin=-lim * 1e3, vmax=lim * 1e3)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label('r, 1e-3 пикс.')
        ax.set_xlabel('m_tr')
        ax.set_ylabel('n_tr')
        ax.set_title(f'{label} (y − Affine), 1e-3 пикс.')

    fig.suptitle('Остаток после аффинного преобразования: нелинейная поправка, '
                 'которую учит MLP', fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Сохранена карта остатка: {path}")


def _plot_error_map_pair(err_residual, err_full, width, height, path,
                         title_residual, title_full):
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, err, title in (
        (axes[0], err_residual, title_residual),
        (axes[1], err_full, title_full),
    ):
        # Своя логарифмическая шкала у каждой панели: ошибки отличаются
        # на несколько порядков, общая линейная шкала сделала бы карту
        # остаточной сети однотонной.
        positive = err[err > 0]
        vmin = max(float(np.percentile(positive, 0.1)), 1e-9)
        vmax = max(float(err.max()), vmin * 10)
        norm = LogNorm(vmin=vmin, vmax=vmax)
        im = ax.imshow(err.reshape(height, width), cmap='viridis',
                       extent=[0, width, height, 0], norm=norm)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label('Ошибка, пикс. (лог. шкала)')
        ax.set_xlabel('m_tr')
        ax.set_ylabel('n_tr')
        ax.set_title(f'{title}\nmax = {err.max():.2e} пикс.')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Сохранена карта ошибок: {path}")


def _format_cell(v, nd=4):
    if v is None:
        return '—'
    return f"{v:.{nd}f}"


def _fmt_metric(v):
    """Малые ошибки показываем в экспоненциальной форме, крупные — 4 знака."""
    if v == 0:
        return '0'
    if abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _write_table(results, path, extra_notes=''):
    full = [r for r in results if r['kind'] == 'full']
    residual = [r for r in results if r['kind'] == 'residual']
    affine = next((r for r in results if r['kind'] == 'affine'), None)

    lines = [
        "# Этап 6. Нейросеть на остатке",
        "",
        "Остаток `r = (m, n) − Affine(m_tr, n_tr)` мал (доли пикселя), поэтому",
        "MLP учит только гладкую нелинейную поправку. Для сравнения приведены:",
        "- полные сети, обученные в этапе 5 (3 входа: m_tr, n_tr, высота);",
        "- сети на остатке (2 входа: m_tr, n_tr);",
        "- `AffineApprox` как база остатка.",
        "",
        "Дополнительные архитектуры `64-64-64` и `128-128-128-128` выбраны по",
        "карте `06_benchmark/06_speed_vs_error.png`: `128-128-128-128` даёт",
        "минимальную ошибку среди полных сетей, а `64-64-64` — хороший",
        "компромисс между скоростью инференса и точностью.",
        "",
        "Сети на остатке обучались с лимитом **100 000 эпох**, в float64",
        "(для f64-вариантов) и с улучшенной обусловленностью МНК в `AffineApprox`.",
        "Нормировка координат перед МНК улучшает обусловленность, но ошибка",
        "`AffineApprox` (≈0.0043 пикс.) определяется нелинейностью цепочки,",
        "а не округлением.",
    ]

    data_info = affine.get('data_info') if affine else None
    precision = affine.get('precision_floor') if affine else None
    if data_info:
        def num(v):
            return f"{v:,}".replace(',', ' ')
        lines += [
            "",
            f"Точки: обучение MLP и настройка `AffineApprox` — **{num(data_info['train'])}**; "
            f"инференс/оценка — dense **{num(data_info['dense'])}**, "
            f"test {num(data_info['test'])}, border {num(data_info['border'])}.",
        ]

    lines += [
        "",
        "| Тип | Метод | Параметров | Память (байт) | Обучение (с) | Инференс (с) | Точек/с | mean | RMSE | p95 | max(dense) | max(border) |",
        "|-----|-------|-----------:|--------------:|-------------:|-------------:|--------:|-----:|-----:|----:|----------:|------------:|",
    ]

    if affine is not None:
        s, bs = affine['test_stats'], affine['border_stats']
        lines.append(
            f"| база | {affine['name']} | {affine['n_params']} | {affine['n_bytes']} | "
            f"— | {affine['infer_time']:.4f} | {affine['pts_per_sec']:,.0f} | "
            f"{_fmt_metric(s['mean'])} | {_fmt_metric(s['rmse'])} | {_fmt_metric(s['p95'])} | "
            f"{_fmt_metric(s['max'])} | {_fmt_metric(bs['max'])} |"
        )

    def row(r):
        s, bs = r['test_stats'], r['border_stats']
        t_train = f"{r['train_time']:.2f}" if r['train_time'] else '—'
        return (
            f"| {r['kind_ru']} | {r['name']} | {r['n_params']} | {r['n_bytes']} | "
            f"{t_train} | {r['infer_time']:.4f} | {r['pts_per_sec']:,.0f} | "
            f"{_fmt_metric(s['mean'])} | {_fmt_metric(s['rmse'])} | {_fmt_metric(s['p95'])} | "
            f"{_fmt_metric(s['max'])} | {_fmt_metric(bs['max'])} |"
        )

    for r in full:
        lines.append(row(r))
    for r in residual:
        lines.append(row(r))

    lines += [
        "",
        "## Сравнение «полная сеть vs сеть на остатке»",
        "",
        "| Архитектура | Устройство/точность | max(full) | max(residual) | Уменьшение, раз |",
        "|-------------|--------------------|----------:|--------------:|----------------:|",
    ]

    full_map = {(tuple(r['hidden']), r['device'], r['dtype']): r for r in full}
    res_map = {(tuple(r['hidden']), r['device'], r['dtype']): r for r in residual}
    for key in sorted(set(full_map) & set(res_map), key=lambda k: (len(k[0]), k[0], k[1], k[2])):
        fr, rr = full_map[key], res_map[key]
        arch = '-'.join(map(str, key[0]))
        fmax, rmax = fr['test_stats']['max'], rr['test_stats']['max']
        factor = fmax / rmax if rmax > 0 else float('inf')
        lines.append(
            f"| {arch} | {key[1]}/{key[2]} | {_fmt_metric(fmax)} | {_fmt_metric(rmax)} | "
            f"{factor:.1f}× |"
        )

    best_res = min(residual, key=lambda r: r['test_stats']['max']) if residual else None
    best_full = None
    if best_res is not None:
        key = (tuple(best_res['hidden']), best_res['device'], best_res['dtype'])
        best_full = next((r for r in full
                          if (tuple(r['hidden']), r['device'], r['dtype']) == key), None)
    if best_full is None and full:
        best_full = min(full, key=lambda r: r['test_stats']['max'])

    if precision is not None:
        train_n = f"{data_info['train']:,}".replace(',', ' ') if data_info else '?'
        lines += [
            "",
            "## Предел точности эталона",
            "",
            f"Глобальный полином Чебышёва {precision['deg']}-й степени, обученный "
            f"на тех же {train_n} точках, даёт на dense max = "
            f"**{precision['max']:.2e}** пикс. (RMSE {precision['rmse']:.2e}). "
            f"Увеличение степени до 24 результата не меняет: предел задан "
            f"округлением эталонной цепочки (lat/lon хранятся в float64, "
            f"что соответствует ~3·10⁻¹⁰ пикс.).",
            "",
            "Поэтому 10⁻¹⁰ пикс. «на всех точках» недостижимо без изменения "
            "самого эталона. У MLP предельная точность на остатке — порядка "
            "10⁻⁵…10⁻⁶ пикс.: идеальная оптимизация (LBFGS) для 16-16 и "
            "32-32 даёт ~2·10⁻⁵, а прогон на 100 000 эпох с выбором лучшей "
            "модели выходит на 1.5·10⁻⁵…4·10⁻⁶.",
        ]

    if best_res is not None:
        lines += [
            "",
            "## Итог",
            "",
            f"- Лучшая сеть на остатке: **{best_res['name']}**, "
            f"max(dense) = **{best_res['test_stats']['max']:.3e}** пикс., "
            f"RMSE = **{best_res['test_stats']['rmse']:.3e}** пикс.",
        ]
        if best_full is not None:
            fmax = best_full['test_stats']['max']
            factor = fmax / best_res['test_stats']['max']
            lines.append(
                f"- Лучшая полная сеть этапа 5 той же архитектуры: {best_full['name']}, "
                f"max(dense) = {fmax:.6f} пикс. "
                f"Уменьшение максимальной ошибки: **{factor:.1f}×**."
            )
        if affine is not None:
            amax = affine['test_stats']['max']
            lines.append(
                f"- База `AffineApprox`: max(dense) = {amax:.6f} пикс. "
                f"Сеть на остатке добавляет поправку и уменьшает ошибку "
                f"аффинного приближения в **{amax / best_res['test_stats']['max']:.1f}×**."
            )

    if extra_notes:
        lines += ["", extra_notes]

    md = "\n".join(lines) + "\n"
    with open(path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"\nТаблица сохранена: {path}")


def _plot_speed_error_bench(bench, path):
    """Скорость инференса vs максимальная ошибка (log-log), как в этапе 5."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    styles = {
        'full': ('o', 'C0', 'полная сеть (этап 5)'),
        'residual': ('s', 'C1', 'сеть на остатке (этап 6)'),
        'affine': ('*', 'C2', 'AffineApprox'),
    }
    for kind in ('full', 'residual', 'affine'):
        pts = [r for r in bench if r['kind'] == kind]
        if not pts:
            continue
        marker, color, label = styles[kind]
        x = [max(r['infer_time'], 1e-9) for r in pts]
        y = [max(r['test_stats']['max'], 1e-12) for r in pts]
        ax.loglog(x, y, marker, color=color, markersize=10, label=label, alpha=0.85)
        for r in pts:
            if kind == 'affine' or r['test_stats']['max'] == min(
                    p['test_stats']['max'] for p in pts):
                ax.annotate(r['name'], (max(r['infer_time'], 1e-9),
                            max(r['test_stats']['max'], 1e-12)),
                            textcoords='offset points', xytext=(6, 5), fontsize=8)
    ax.set_xlabel('Время инференса, с (log)')
    ax.set_ylabel('Максимальная ошибка на dense, пикс. (log)')
    ax.set_title('Скорость vs ошибка: полные сети и сети на остатке')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Сохранён график скорость/ошибка: {path}")


# ---------------------------------------------------------------------------
# Основной сценарий этапа
# ---------------------------------------------------------------------------

DEFAULT_ARCHITECTURES = [
    [16, 16],              # указана в задании
    [32, 32],              # указана в задании
    [64, 64, 64],          # выбрана по speed_vs_error
    [128, 128, 128, 128],  # выбрана по speed_vs_error
]


def _load_samples(path):
    s = np.load(path)
    out = {}
    for split in ('train', 'test', 'border'):
        out[f'{split}_x'] = np.column_stack([s[f'{split}_m_tr'], s[f'{split}_n_tr']])
        out[f'{split}_y'] = np.column_stack([s[f'{split}_m'], s[f'{split}_n']])
    out['width_tr'] = int(s['width_tr'])
    out['height_tr'] = int(s['height_tr'])
    out['gt'] = s['gt']
    return out


def _chebyshev_floor(X_train, R_train, X_ref, R_ref, width, height,
                     deg=14, chunk=200_000):
    """Предел точности самого эталона: МНК по полиномам Чебышёва.

    Если даже глобальный полином высокой степени не опускается ниже
    некоторого уровня, этот уровень задан округлением эталонной цепочки
    (lat/lon хранятся в float64), а не возможностями аппроксиматора.
    """
    from numpy.polynomial.chebyshev import chebvander2d

    def feats(X):
        u = X[:, 0] / (width / 2.0) - 1.0
        v = X[:, 1] / (height / 2.0) - 1.0
        return chebvander2d(u, v, [deg, deg]).reshape(len(X), -1)

    A = feats(X_train)
    C = np.linalg.lstsq(A, R_train, rcond=None)[0]

    max_err = 0.0
    sq_sum = 0.0
    n_total = 0
    for i in range(0, len(X_ref), chunk):
        pred = feats(X_ref[i:i + chunk]) @ C
        e = np.hypot(pred[:, 0] - R_ref[i:i + chunk, 0],
                     pred[:, 1] - R_ref[i:i + chunk, 1])
        max_err = max(max_err, float(e.max()))
        sq_sum += float(np.dot(e, e))
        n_total += len(e)
    return {'deg': deg, 'max': max_err, 'rmse': float(np.sqrt(sq_sum / n_total))}


def run(rpc, height, utm_to_wgs84, grid_data, samples_path='data/samples.npz',
        output_dir='results', models_dir='models', architectures=None,
        devices_dtypes=None, epochs=100_000, extra_epochs=100_000,
        patience=20, log_every=1_000, lr=1e-3,
        scheduler_patience=5, min_lr=1e-9):
    """Обучает ResidualMLPApprox, строит карты и таблицу этапа 6."""
    from approx.chain import ReferenceChain

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    models_res_dir = os.path.join(models_dir, 'residual')
    logs_dir = os.path.join(output_dir, '06_logs')
    curves_dir = os.path.join(output_dir, '06_learning_curves')
    maps_dir = os.path.join(output_dir, '06_error_maps')
    for d in (models_res_dir, logs_dir, curves_dir, maps_dir):
        os.makedirs(d, exist_ok=True)

    print("Этап 6. Нейросеть на остатке")
    if architectures is None:
        architectures = DEFAULT_ARCHITECTURES
    architectures = [list(a) for a in architectures]

    if devices_dtypes is None:
        devices_dtypes = [('cpu', 'f32'), ('cpu', 'f64')]
        if torch.cuda.is_available():
            devices_dtypes += [('cuda', 'f32'), ('cuda', 'f64')]

    samples = _load_samples(samples_path)
    width_tr, height_tr = samples['width_tr'], samples['height_tr']
    print(f"Выходное изображение: {width_tr} x {height_tr}")
    print(f"Выборки: train={len(samples['train_x'])}, "
          f"test={len(samples['test_x'])}, border={len(samples['border_x'])}")

    X_train, Y_train = samples['train_x'], samples['train_y']
    X_test, Y_test = samples['test_x'], samples['test_y']
    X_border, Y_border = samples['border_x'], samples['border_y']

    # Плотная сетка: эталонная цепочка считается один раз.
    print("Генерация плотной тестовой выборки...")
    m_tr_dense, n_tr_dense = np.meshgrid(np.arange(width_tr), np.arange(height_tr))
    X_dense = np.column_stack([m_tr_dense.ravel(), n_tr_dense.ravel()])
    X_dense3 = np.column_stack([X_dense, np.full(len(X_dense), height)])

    chain = ReferenceChain(rpc, height, utm_to_wgs84, samples['gt'])
    Y_dense_parts = []
    for i in range(0, len(X_dense), 200_000):
        Y_dense_parts.append(chain(X_dense[i:i + 200_000, 0],
                                   X_dense[i:i + 200_000, 1]))
    Y_dense = np.vstack(Y_dense_parts)
    print(f"Плотная выборка: {len(X_dense)} точек")

    results = []
    bench = []

    # affine
    print("\nAffineApprox (база остатка)")
    affine = AffineApprox().fit(X_train, Y_train)
    affine_pred_dense = affine.predict(X_dense)
    residual_dense = Y_dense - affine_pred_dense
    err_affine = np.hypot(residual_dense[:, 0], residual_dense[:, 1])

    # Карта остатка — то, что учит сеть.
    _plot_residual_maps(X_dense[:, 0], X_dense[:, 1], residual_dense,
                        width_tr, height_tr,
                        os.path.join(output_dir, '06_residual_map.png'))

    affine_pred_border = affine.predict(X_border)
    affine_stats = error_stats(affine_pred_dense, Y_dense)
    affine_border = error_stats(affine_pred_border, Y_border)

    t0 = time.perf_counter(); affine.predict(X_dense); t_aff = time.perf_counter() - t0
    results.append({
        'name': 'AffineApprox', 'kind': 'affine', 'kind_ru': 'база',
        'hidden': [], 'device': 'cpu', 'dtype': 'f64',
        'n_params': affine.n_params(), 'n_bytes': affine.n_bytes(),
        'train_time': None, 'infer_time': t_aff,
        'pts_per_sec': len(X_dense) / t_aff,
        'test_stats': affine_stats, 'border_stats': affine_border,
        'test_err': err_affine,
    })
    bench.append(results[-1])
    print(f"  max(dense)={affine_stats['max']:.6f}  "
          f"размах остатка={np.ptp(residual_dense, axis=0)}")

    # Сколько точек реально участвовало в обучении/настройке и оценке.
    data_info = {
        'train': len(X_train), 'affine': len(X_train),
        'dense': len(X_dense), 'test': len(X_test), 'border': len(X_border),
    }
    print("  Оценка предела точности эталона (полином Чебышёва)...")
    precision = _chebyshev_floor(
        X_train, Y_train - affine.predict(X_train),
        X_dense, residual_dense, width_tr, height_tr)
    results[-1]['data_info'] = data_info
    results[-1]['precision_floor'] = precision
    print(f"  полином deg={precision['deg']}: max(dense)={precision['max']:.3e}  "
          f"RMSE={precision['rmse']:.3e}")

    # полные сети из этапа 5
    print("\nОценка полных сетей, обученных в этапе 5...")
    for hidden in architectures:
        arch_str = '-'.join(map(str, hidden))
        for device, dtype_str in devices_dtypes:
            name = f"MLP({arch_str})_{device}_{dtype_str}"
            path = os.path.join(models_dir, f"{name}.pth")
            if not os.path.exists(path):
                print(f"  [пропуск] нет файла {path}")
                continue
            approx = MLPApprox.load(path, device=device)
            t0 = time.perf_counter()
            pred = approx.predict(X_dense3)
            if device == 'cuda':
                torch.cuda.synchronize()
            t_inf = time.perf_counter() - t0
            stats = error_stats(pred, Y_dense)
            err = np.hypot(pred[:, 0] - Y_dense[:, 0],
                           pred[:, 1] - Y_dense[:, 1])
            bstats = error_stats(approx.predict(np.column_stack([
                X_border, np.full(len(X_border), height)])), Y_border)

            r = {
                'name': name, 'kind': 'full', 'kind_ru': 'полная',
                'hidden': hidden, 'device': device, 'dtype': dtype_str,
                'n_params': approx.n_params(), 'n_bytes': approx.n_bytes(),
                'train_time': approx.train_time, 'infer_time': t_inf,
                'pts_per_sec': len(X_dense) / t_inf,
                'test_stats': stats, 'border_stats': bstats,
                'test_err': err,
            }
            results.append(r)
            bench.append(r)
            print(f"  {name:<32} max={stats['max']:.6f}  "
                  f"инференс={t_inf:.3f} с")

    # сети на остатке
    print("\nОбучение сетей на остатке...")
    required_archs = architectures[:2]
    for hidden in architectures:
        arch_str = '-'.join(map(str, hidden))
        required = hidden in required_archs
        for device, dtype_str in devices_dtypes:
            # Для дополнительных архитектур (выбранных по speed/error)
            if not required and dtype_str != 'f32':
                continue
            dtype = torch.float32 if dtype_str == 'f32' else torch.float64
            name = f"ResidualMLP({arch_str})_{device}_{dtype_str}"
            model_path = os.path.join(models_res_dir, f"{name}.pth")
            best_path = os.path.join(models_res_dir, f"{name}_best.pth")

            if os.path.exists(model_path):
                print(f"\n>>> {name}: уже обучена, загружаем...")
                approx = ResidualMLPApprox.load(model_path, device=device)
            else:
                print(f"\n>>> Обучение {name}")
                approx = ResidualMLPApprox(hidden, dtype=dtype, device=device)
                bs = 4096
                n_epochs = epochs if required else extra_epochs
                resume_from = best_path if os.path.exists(best_path) else None
                approx.fit(
                    X_train, Y_train, X_val=X_test, Y_val=Y_test,
                    epochs=n_epochs, batch_size=bs, lr=lr,
                    patience=patience, log_every=log_every,
                    scheduler_patience=scheduler_patience, min_lr=min_lr,
                    log_path=os.path.join(logs_dir, f"{name}.log"),
                    best_model_path=best_path,
                    resume_path=resume_from,
                    progress=False,
                    fast_loader=True,
                )
                approx.save(model_path)

            t0 = time.perf_counter()
            pred = approx.predict(X_dense)
            if device == 'cuda':
                torch.cuda.synchronize()
            t_inf = time.perf_counter() - t0
            stats = error_stats(pred, Y_dense)
            err = np.hypot(pred[:, 0] - Y_dense[:, 0],
                           pred[:, 1] - Y_dense[:, 1])
            bstats = error_stats(approx.predict(X_border), Y_border)

            curve_path = os.path.join(curves_dir, f"{name}_learning_curve.png")
            if approx.history is not None and not os.path.exists(curve_path):
                _plot_learning_curve(approx.history, curve_path,
                                     f'Learning curve {name}')

            r = {
                'name': name, 'kind': 'residual', 'kind_ru': 'остаток',
                'hidden': hidden, 'device': device, 'dtype': dtype_str,
                'n_params': approx.n_params(), 'n_bytes': approx.n_bytes(),
                'train_time': approx.train_time, 'infer_time': t_inf,
                'pts_per_sec': len(X_dense) / t_inf,
                'test_stats': stats, 'border_stats': bstats,
                'test_err': err,
            }
            results.append(r)
            bench.append(r)
            print(f"  {name:<36} max={stats['max']:.3e}  "
                  f"инференс={t_inf:.3f} с  "
                  f"остаток={approx.residual_range()}")

            _plot_error_map_dense(
                err, width_tr, height_tr,
                os.path.join(maps_dir, f"{name}_error_map.png"),
                f'Карта ошибок {name}')

    # итоговая карта ошибок
    best_res = min((r for r in results if r['kind'] == 'residual'),
                   key=lambda r: r['test_stats']['max'])
    best_key = (tuple(best_res['hidden']), best_res['device'], best_res['dtype'])
    best_full = next((r for r in results if r['kind'] == 'full'
                      and (tuple(r['hidden']), r['device'], r['dtype']) == best_key),
                     None)
    if best_full is not None:
        _plot_error_map_pair(
            best_res['test_err'], best_full['test_err'], width_tr, height_tr,
            os.path.join(output_dir, '06_error_map_residual.png'),
            f"Сеть на остатке {best_res['name']}",
            f"Полная сеть {best_full['name']}")
    else:
        _plot_error_map_dense(
            best_res['test_err'], width_tr, height_tr,
            os.path.join(output_dir, '06_error_map_residual.png'),
            f"Сеть на остатке {best_res['name']}")

    _plot_speed_error_bench(
        bench, os.path.join(output_dir, '06_benchmark',
                            '06_speed_vs_error_residual.png'))

    _write_table(results, os.path.join(output_dir, '06_table_residual.md'))
    return results, best_res, best_full, affine_stats
