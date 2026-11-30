import os
import time
import copy
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from approx.metrics import error_stats

torch.manual_seed(0)


class MLP(nn.Module):
    def __init__(self, layer_sizes):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            for i in range(len(layer_sizes) - 1)
        ])
        self.act = nn.Tanh()

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)


class MLPApprox:
    def __init__(self, hidden, dtype=torch.float32, device='cpu'):
        self.hidden = hidden
        self.dtype = dtype
        self.device = device
        self.model = None
        self.norm_params = None
        self.history = None
        self.train_time = None

    def fit(self, X, Y, epochs=100_000, batch_size=1024, lr=1e-3,
            patience=100, val_frac=0.1, log_every=100, log_path=None):
        # X: (N, 3) — m_tr, n_tr, height
        # Y: (N, 2) — m, n
        x_min = X.min(axis=0)
        x_max = X.max(axis=0)
        x_scale = x_max - x_min
        x_scale[x_scale == 0] = 1.0
        y_min = Y.min(axis=0)
        y_max = Y.max(axis=0)
        y_scale = y_max - y_min
        y_scale[y_scale == 0] = 1.0

        self.norm_params = dict(
            x_min=x_min, x_scale=x_scale,
            y_min=y_min, y_scale=y_scale
        )

        Xn = (X - x_min) / x_scale * 2 - 1
        Yn = (Y - y_min) / y_scale * 2 - 1

        n = len(Xn)
        idx = np.random.permutation(n)
        val_size = max(1, int(n * val_frac))
        train_idx = idx[val_size:]
        val_idx = idx[:val_size]

        X_train = torch.tensor(Xn[train_idx], dtype=self.dtype, device=self.device)
        Y_train = torch.tensor(Yn[train_idx], dtype=self.dtype, device=self.device)
        X_val = torch.tensor(Xn[val_idx], dtype=self.dtype, device=self.device)
        Y_val = torch.tensor(Yn[val_idx], dtype=self.dtype, device=self.device)

        train_ds = TensorDataset(X_train, Y_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        layer_sizes = [X.shape[1]] + self.hidden + [Y.shape[1]]
        self.model = MLP(layer_sizes).to(device=self.device, dtype=self.dtype)

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=100, min_lr=1e-6
        )
        criterion = nn.MSELoss()

        best_val_max = float('inf')
        best_state = None
        patience_counter = 0
        history = {'epoch': [], 'loss': [], 'val_max': []}

        # Открываем файл логов для этого прогона
        log_f = None
        if log_path:
            os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
            log_f = open(log_path, 'w', encoding='utf-8')
            arch_str = '-'.join(map(str, self.hidden))
            log_f.write(f"# MLP({arch_str}) dtype={self.dtype} device={self.device}\n")
            log_f.write(f"# epochs={epochs}, batch_size={batch_size}, lr={lr}, "
                        f"patience={patience} (checks), log_every={log_every}\n")
            log_f.write(f"# val_frac={val_frac}\n")
            log_f.write("-" * 90 + "\n")
            log_f.write(
                f"{'epoch':>9} | {'train_loss':>12} | {'val_loss':>12} | "
                f"{'val_max':>10} | {'best_max':>10} | {'lr':>9} | {'patience':>9}\n"
            )
            log_f.write("-" * 90 + "\n")
            log_f.flush()

        # Прогресс-бар
        arch_str = '-'.join(map(str, self.hidden))
        desc = f"MLP({arch_str}) {str(self.dtype).replace('torch.', '')} {self.device}"
        pbar = tqdm(
            range(1, epochs + 1),
            desc=desc,
            unit="эп.",
            dynamic_ncols=True,
            smoothing=0.01,
            mininterval=1.0,
        )

        t0 = time.time()
        try:
            for epoch in pbar:
                self.model.train()
                train_loss_sum = 0.0
                for xb, yb in train_loader:
                    optimizer.zero_grad()
                    pred = self.model(xb)
                    loss = criterion(pred, yb)
                    loss.backward()
                    optimizer.step()
                    train_loss_sum += loss.item() * xb.size(0)
                train_loss_avg = train_loss_sum / len(train_ds)

                # Обновляем постфикс бара каждую эпоху
                if epoch % log_every != 0 and epoch != 1:
                    pbar.set_postfix(
                        train=f"{train_loss_avg:.2e}",
                        refresh=False,
                    )

                if epoch % log_every == 0 or epoch == 1:
                    self.model.eval()
                    with torch.no_grad():
                        pred_val = self.model(X_val)
                    pred_val_pix = (pred_val.cpu().numpy() + 1) / 2 * y_scale + y_min
                    true_val_pix = (Y_val.cpu().numpy() + 1) / 2 * y_scale + y_min
                    err = np.hypot(
                        pred_val_pix[:, 0] - true_val_pix[:, 0],
                        pred_val_pix[:, 1] - true_val_pix[:, 1]
                    )
                    val_max = err.max()
                    val_loss = criterion(pred_val, Y_val).item()

                    history['epoch'].append(epoch)
                    history['loss'].append(val_loss)
                    history['val_max'].append(val_max)
                    scheduler.step(val_max)

                    improved = val_max < best_val_max
                    if improved:
                        best_val_max = val_max
                        best_state = copy.deepcopy(self.model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    cur_lr = optimizer.param_groups[0]['lr']

                    # Логирование в файл
                    if log_f is not None:
                        mark = " *" if improved else ""
                        log_f.write(
                            f"{epoch:9d} | {train_loss_avg:12.3e} | "
                            f"{val_loss:12.3e} | {val_max:10.4f} | "
                            f"{best_val_max:10.4f} | {cur_lr:9.2e} | "
                            f"{patience_counter:9d}{mark}\n"
                        )
                        log_f.flush()

                    # Полный постфикс бара на «сотых» эпохах
                    mark = "*" if improved else ""
                    pbar.set_postfix(
                        train=f"{train_loss_avg:.2e}",
                        val=f"{val_loss:.2e}",
                        vmax=f"{val_max:.4f}",
                        best=f"{best_val_max:.4f}",
                        lr=f"{cur_lr:.1e}",
                        pat=f"{patience_counter}/{patience}",
                        imp=mark,
                    )

                    if not improved and patience_counter >= patience:
                        if log_f is not None:
                            log_f.write(
                                f"# Early stopping at epoch {epoch} "
                                f"(no improvement for {patience} checks × "
                                f"{log_every} epochs)\n"
                            )
                            log_f.flush()
                        pbar.set_description(f"{desc} — early stop @ {epoch}")
                        break
        finally:
            pbar.close()
            if log_f is not None:
                log_f.close()

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.train_time = time.time() - t0
        self.history = history
        return self

    def predict(self, X):
        Xn = (X - self.norm_params['x_min']) / self.norm_params['x_scale'] * 2 - 1
        Xt = torch.tensor(Xn, dtype=self.dtype, device=self.device)
        self.model.eval()
        with torch.no_grad():
            Yn = self.model(Xt).cpu().numpy()
        Y = (Yn + 1) / 2 * self.norm_params['y_scale'] + self.norm_params['y_min']
        return Y

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def n_bytes(self):
        return self.n_params() * (4 if self.dtype == torch.float32 else 8)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({
            'hidden': self.hidden,
            'state_dict': self.model.state_dict(),
            'norm_params': self.norm_params,
            'dtype': str(self.dtype),
        }, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device)
        dt = torch.float32 if 'float32' in ckpt['dtype'] else torch.float64
        obj = cls(ckpt['hidden'], dtype=dt, device=device)
        layer_sizes = [3] + obj.hidden + [2]
        obj.model = MLP(layer_sizes).to(device=device, dtype=dt)
        obj.model.load_state_dict(ckpt['state_dict'])
        obj.norm_params = ckpt['norm_params']
        return obj


def _load_samples(path):
    s = np.load(path)
    out = {}
    for split in ('train', 'test', 'border'):
        out[f'{split}_m_tr'] = s[f'{split}_m_tr']
        out[f'{split}_n_tr'] = s[f'{split}_n_tr']
        out[f'{split}_m'] = s[f'{split}_m']
        out[f'{split}_n'] = s[f'{split}_n']
    return out


def _make_xy(m_tr, n_tr, m, n, height):
    X = np.column_stack([m_tr, n_tr, np.full_like(m_tr, height)])
    Y = np.column_stack([m, n])
    return X, Y


def _plot_learning_curve(history, path, title):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(history['epoch'], history['loss'], 'b-', label='MSE loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE loss', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax2 = ax1.twinx()
    ax2.plot(history['epoch'], history['val_max'], 'r-', label='Max error (pix)')
    ax2.set_ylabel('Max error (pix)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Сохранён: {path}')


def _plot_error_map(m_tr, n_tr, err, path, title):
    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(m_tr, n_tr, c=err, s=3, cmap='viridis')
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label('Ошибка, пикс.')
    ax.set_xlabel('m_tr')
    ax.set_ylabel('n_tr')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Сохранён: {path}')


def run(rpc, height, samples_path='data/samples.npz',
        output_dir='results', models_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    logs_dir = os.path.join(output_dir, '05_logs')
    os.makedirs(logs_dir, exist_ok=True)

    print("Нейросеть на полной цепочке")

    samples = _load_samples(samples_path)
    X_train, Y_train = _make_xy(samples['train_m_tr'], samples['train_n_tr'],
                                samples['train_m'], samples['train_n'], height)
    X_test, Y_test = _make_xy(samples['test_m_tr'], samples['test_n_tr'],
                              samples['test_m'], samples['test_n'], height)
    X_border, Y_border = _make_xy(samples['border_m_tr'], samples['border_n_tr'],
                                  samples['border_m'], samples['border_n'], height)

    print(f"Train: {len(X_train)}, Test: {len(X_test)}, Border: {len(X_border)}")

    cuda_avail = torch.cuda.is_available()
    print(f"CUDA доступна: {cuda_avail}")
    if cuda_avail:
        print(f"  Устройство: {torch.cuda.get_device_name(0)}")

    architectures = [
        ([16, 16], 'f32'),
        ([32, 32], 'f32'),
        ([64, 64, 64], 'f32'),
        ([128, 128, 128, 128], 'f32'),
        ([64, 64, 64], 'f64'),
    ]

    devices = ['cpu']
    if cuda_avail:
        devices.append('cuda')

    results = []
    best_model_info = None
    best_max_test = float('inf')
    learning_curve_saved = False

    for hidden, dtype_str in architectures:
        for device in devices:
            if device == 'cuda' and not cuda_avail:
                continue
            dtype = torch.float32 if dtype_str == 'f32' else torch.float64
            arch_str = '-'.join(map(str, hidden))
            name = f"MLP({arch_str})_{dtype_str}_{device}"
            print(f"\n>>> Обучение {name}")

            log_path = os.path.join(logs_dir, f"{name}.log")
            approx = MLPApprox(hidden, dtype=dtype, device=device)
            approx.fit(X_train, Y_train,
                       epochs=100_000, batch_size=1024,
                       lr=1e-3, patience=100, val_frac=0.1,
                       log_every=100, log_path=log_path)

            pred_test = approx.predict(X_test)
            pred_border = approx.predict(X_border)
            stats_test = error_stats(pred_test, Y_test)
            stats_border = error_stats(pred_border, Y_border)

            print(f"  log: {log_path}")
            print(f"  n_params: {approx.n_params()}, n_bytes: {approx.n_bytes()}")
            print(f"  train_time: {approx.train_time:.2f} s")
            print(f"  test: mean={stats_test['mean']:.4f}, rmse={stats_test['rmse']:.4f}, "
                  f"p95={stats_test['p95']:.4f}, max={stats_test['max']:.4f}")
            print(f"  border: max={stats_border['max']:.4f}")

            res = {
                'name': name,
                'hidden': hidden,
                'dtype': dtype_str,
                'device': device,
                'n_params': approx.n_params(),
                'n_bytes': approx.n_bytes(),
                'train_time': approx.train_time,
                'test_stats': stats_test,
                'border_stats': stats_border,
                'test_err': np.hypot(pred_test[:, 0] - Y_test[:, 0],
                                     pred_test[:, 1] - Y_test[:, 1]),
            }
            results.append(res)

            if stats_test['max'] < best_max_test:
                best_max_test = stats_test['max']
                best_model_info = (approx, res)

            if (not learning_curve_saved and dtype_str == 'f32'
                    and device == 'cpu' and hidden == [64, 64, 64]):
                _plot_learning_curve(
                    approx.history,
                    os.path.join(output_dir, '05_learning_curve.png'),
                    f'Learning curve {name}'
                )
                learning_curve_saved = True

    # Сохраняем ТОЛЬКО лучшую модель (как требует задание)
    if best_model_info:
        approx_best, res_best = best_model_info
        pred_best = approx_best.predict(X_test)
        err_best = np.hypot(pred_best[:, 0] - Y_test[:, 0],
                            pred_best[:, 1] - Y_test[:, 1])
        _plot_error_map(
            X_test[:, 0], X_test[:, 1], err_best,
            os.path.join(output_dir, '05_error_map_mlp.png'),
            f'Карта ошибок лучшей сети ({res_best["name"]})'
        )

        best_path = os.path.join(models_dir, 'best_mlp.pth')
        approx_best.save(best_path)
        print(f"\nЛучшая модель сохранена: {best_path}")

        loaded = MLPApprox.load(best_path, device='cpu')
        pred_loaded = loaded.predict(X_test)
        diff = np.max(np.abs(pred_loaded - pred_best))
        print(f"Проверка загрузки: max diff = {diff:.3e}")

    # Таблица
    lines = [
        "# Нейросеть на полной цепочке",
        "",
        "| Метод | Параметров | Память (байт) | Время (с) | mean | RMSE | p95 | max(test) | max(border) |",
        "|-------|-----------:|--------------:|----------:|-----:|-----:|----:|----------:|------------:|",
    ]
    for r in results:
        s = r['test_stats']
        bs = r['border_stats']
        lines.append(
            f"| {r['name']} | {r['n_params']} | {r['n_bytes']} | {r['train_time']:.2f} | "
            f"{s['mean']:.4f} | {s['rmse']:.4f} | {s['p95']:.4f} | "
            f"{s['max']:.4f} | {bs['max']:.4f} |"
        )
    md = "\n".join(lines) + "\n"
    md_path = os.path.join(output_dir, '05_table_mlp.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"\nТаблица: {md_path}")
    print(md)

    return results