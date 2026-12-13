import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from approx.metrics import error_stats


class Approximator:
    name = 'Approximator'

    def fit(self, x, y):          raise NotImplementedError
    def predict(self, x):         raise NotImplementedError
    def n_bytes(self):            raise NotImplementedError
    def save(self, path):         raise NotImplementedError

    @classmethod
    def load(cls, path):          raise NotImplementedError


class AffineApprox(Approximator):
    name = 'AffineApprox'

    def __init__(self):
        self.coef = None  # (3, 2)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        x_mean = x.mean(axis=0)
        x_scale = x.std(axis=0)
        x_scale[x_scale == 0] = 1.0
        Xs = np.hstack([np.ones((len(x), 1)), (x - x_mean) / x_scale])
        coef_s, *_ = np.linalg.lstsq(Xs, y, rcond=None)

        d = x.shape[1]
        self.coef = np.empty((d + 1, y.shape[1]), dtype=float)
        self.coef[0] = coef_s[0] - np.sum(coef_s[1:] * (x_mean / x_scale)[:, None], axis=0)
        self.coef[1:] = coef_s[1:] / x_scale[:, None]
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        X = np.hstack([np.ones((len(x), 1)), x])
        return X @ self.coef

    def n_params(self):
        return 6

    def n_bytes(self):
        return 6 * 8  # 48 байт

    def save(self, path):
        np.save(path, self.coef)

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.coef = np.load(path)
        return obj


class BilinearGridApprox(Approximator):
    name = 'BilinearGridApprox'

    def __init__(self, step, width_tr=None, height_tr=None, chain=None):
        self.step = int(step)
        self.m_nodes = None   # массив координат узлов по m_tr
        self.n_nodes = None   # массив координат узлов по n_tr
        self.values = None    # (Km, Kn, 2) — точные (m, n) в узлах
        if chain is not None and width_tr is not None and height_tr is not None:
            self.build_grid(width_tr, height_tr, chain)

    def build_grid(self, width_tr, height_tr, chain):
        """Строит сетку по выходному изображению и считает точную цепочку в узлах."""
        m_nodes = np.arange(0, width_tr, self.step, dtype=float)
        if m_nodes[-1] < width_tr - 1:
            m_nodes = np.append(m_nodes, float(width_tr - 1))
        n_nodes = np.arange(0, height_tr, self.step, dtype=float)
        if n_nodes[-1] < height_tr - 1:
            n_nodes = np.append(n_nodes, float(height_tr - 1))

        self.m_nodes = m_nodes
        self.n_nodes = n_nodes

        MM, NN = np.meshgrid(m_nodes, n_nodes, indexing='ij')   # (Km, Kn)
        mn = chain(MM.ravel(), NN.ravel())                      # (Km*Kn, 2)
        self.values = mn.reshape(len(m_nodes), len(n_nodes), 2) # (Km, Kn, 2)
        return self

    def fit(self, x, y):
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        m, n = x[:, 0], x[:, 1]

        i = np.searchsorted(self.m_nodes, m, side='right') - 1
        j = np.searchsorted(self.n_nodes, n, side='right') - 1
        i = np.clip(i, 0, len(self.m_nodes) - 2)
        j = np.clip(j, 0, len(self.n_nodes) - 2)

        m0, m1 = self.m_nodes[i], self.m_nodes[i + 1]
        n0, n1 = self.n_nodes[j], self.n_nodes[j + 1]

        tx = np.clip((m - m0) / (m1 - m0), 0.0, 1.0)[:, None]
        ty = np.clip((n - n0) / (n1 - n0), 0.0, 1.0)[:, None]

        v00 = self.values[i,     j]
        v10 = self.values[i + 1, j]
        v01 = self.values[i,     j + 1]
        v11 = self.values[i + 1, j + 1]

        return (v00 * (1 - tx) * (1 - ty) +
                v10 * tx       * (1 - ty) +
                v01 * (1 - tx) * ty       +
                v11 * tx       * ty)

    def num_nodes(self):
        return int(len(self.m_nodes) * len(self.n_nodes))

    def n_bytes(self):
        return int(self.values.nbytes + self.m_nodes.nbytes + self.n_nodes.nbytes)

    def save(self, path):
        np.savez(path, m_nodes=self.m_nodes, n_nodes=self.n_nodes,
                 values=self.values, step=np.array([self.step]))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        obj = cls(int(d['step'][0]))
        obj.m_nodes = d['m_nodes']
        obj.n_nodes = d['n_nodes']
        obj.values = d['values']
        return obj


def _load_samples(path):
    """Читает data/samples.npz, созданный в chain.create_samples."""
    s = np.load(path)
    out = {}
    for split in ('train', 'test', 'border'):
        out[f'{split}_x'] = np.column_stack([s[f'{split}_m_tr'], s[f'{split}_n_tr']])
        out[f'{split}_y'] = np.column_stack([s[f'{split}_m'],    s[f'{split}_n']])
    return out


def _plot_error_map(x, err, path, title):
    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(x[:, 0], x[:, 1], c=err, s=3, cmap='viridis')
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label('Ошибка, пикс.')
    ax.set_xlabel('m_tr, пикс.')
    ax.set_ylabel('n_tr, пикс.')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Сохранён: {path}")


def _plot_memory_vs_error(results, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in results:
        x_val = max(r['n_bytes'], 1)
        y_val = max(r['test_stats']['max'], 1e-6)
        ax.loglog(x_val, y_val, 'o', markersize=11)
        label = f"step={r['step']}" if 'step' in r else 'affine'
        ax.annotate(label, (x_val, y_val),
                    textcoords='offset points', xytext=(8, 6), fontsize=9)
    ax.set_xlabel('Память модели, байт (log)')
    ax.set_ylabel('Максимальная ошибка на test, пикс. (log)')
    ax.set_title('Память vs максимальная ошибка (классические методы)')
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Сохранён: {path}")


def run(rpc, height, utm_to_wgs84, grid_data,
        samples_path='data/samples.npz', output_dir='results'):
    from approx.chain import ReferenceChain

    print("Этап 4. Классические способы аппроксимации")

    os.makedirs(output_dir, exist_ok=True)

    width_tr = int(grid_data['width_tr'])
    height_tr = int(grid_data['height_tr'])
    gt = grid_data['gt']
    print(f"Выходное изображение: {width_tr} x {height_tr}")

    if not os.path.exists(samples_path):
        raise FileNotFoundError(
            f"{samples_path} не найден — сначала запустите chain.create_samples")
    samples = _load_samples(samples_path)
    print(f"Выборки: train={len(samples['train_x'])}, "
          f"test={len(samples['test_x'])}, border={len(samples['border_x'])}")

    chain = ReferenceChain(rpc, height, utm_to_wgs84, gt)
    results = []

    #AffineApprox
    print("\nAffineApprox")
    affine = AffineApprox().fit(samples['train_x'], samples['train_y'])
    print("coef (3x2):\n", affine.coef)

    test_pred = affine.predict(samples['test_x'])
    border_pred = affine.predict(samples['border_x'])
    a_test = error_stats(test_pred, samples['test_y'])
    a_border = error_stats(border_pred, samples['border_y'])
    a_test_err = np.hypot(test_pred[:, 0] - samples['test_y'][:, 0],
                          test_pred[:, 1] - samples['test_y'][:, 1])

    print(f"test:   mean={a_test['mean']:.4f}  rmse={a_test['rmse']:.4f}  "
          f"p95={a_test['p95']:.4f}  max={a_test['max']:.4f}")
    print(f"border: max={a_border['max']:.4f}")

    results.append({
        'name': 'AffineApprox',
        'n_nodes': 6,
        'n_bytes': affine.n_bytes(),
        'test_stats': a_test,
        'border_stats': a_border,
        'test_err': a_test_err,
        'model': affine,
    })

    #BilinearGridApprox
    for step in [1024, 512, 256, 128, 64]:
        print(f"\nBilinearGridApprox(step={step})")
        bg = BilinearGridApprox(step, width_tr, height_tr, chain)
        test_pred = bg.predict(samples['test_x'])
        border_pred = bg.predict(samples['border_x'])
        t_stats = error_stats(test_pred, samples['test_y'])
        b_stats = error_stats(border_pred, samples['border_y'])
        t_err = np.hypot(test_pred[:, 0] - samples['test_y'][:, 0],
                         test_pred[:, 1] - samples['test_y'][:, 1])

        print(f"Узлов: {bg.num_nodes()}, память: {bg.n_bytes()} байт")
        print(f"test:   mean={t_stats['mean']:.4f}  rmse={t_stats['rmse']:.4f}  "
              f"p95={t_stats['p95']:.4f}  max={t_stats['max']:.4f}")
        print(f"border: max={b_stats['max']:.4f}")

        results.append({
            'name': f'BilinearGridApprox(step={step})',
            'step': step,
            'n_nodes': bg.num_nodes(),
            'n_bytes': bg.n_bytes(),
            'test_stats': t_stats,
            'border_stats': b_stats,
            'test_err': t_err,
            'model': bg,
        })

    #Таблица
    lines = [
        "# Классические аппроксимации (выборка test)",
        "",
        "| Метод | Узлов | Память (байт) | mean | RMSE | p95 | max(test) | max(border) |",
        "|-------|------:|--------------:|-----:|-----:|----:|----------:|------------:|",
    ]
    for r in results:
        s = r['test_stats']
        bs = r['border_stats']
        lines.append(
            f"| {r['name']} | {r['n_nodes']} | {r['n_bytes']} | "
            f"{s['mean']:.4f} | {s['rmse']:.4f} | {s['p95']:.4f} | "
            f"{s['max']:.4f} | {bs['max']:.4f} |"
        )
    md = "\n".join(lines) + "\n"

    md_path = os.path.join(output_dir, '04_table_classic.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"\nТаблица: {md_path}")
    print(md)

    csv_path = os.path.join(output_dir, '04_table_classic.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("method,n_nodes,n_bytes,mean,rmse,p95,max_test,max_border\n")
        for r in results:
            s = r['test_stats']
            bs = r['border_stats']
            f.write(f"{r['name']},{r['n_nodes']},{r['n_bytes']},"
                    f"{s['mean']:.6f},{s['rmse']:.6f},{s['p95']:.6f},"
                    f"{s['max']:.6f},{bs['max']:.6f}\n")
    print(f"CSV: {csv_path}")

    #Карты ошибок
    _plot_error_map(samples['test_x'], results[0]['test_err'],
                    os.path.join(output_dir, '04_error_map_affine.png'),
                    'Карта ошибок AffineApprox (test)')

    b256 = next(r for r in results if r.get('step') == 256)
    _plot_error_map(samples['test_x'], b256['test_err'],
                    os.path.join(output_dir, '04_error_map_bilinear256.png'),
                    'Карта ошибок BilinearGridApprox(step=256), test')

    #График память — ошибка
    _plot_memory_vs_error(results,
                          os.path.join(output_dir, '04_memory_vs_error.png'))

    return results