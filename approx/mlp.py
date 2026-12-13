import os
import time
import copy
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
torch.backends.cudnn.benchmark = True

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

    def fit(self, X, Y, X_val=None, Y_val=None, epochs=200_000, batch_size=1024, lr=1e-3,
            patience=150, val_frac=0.1, log_every=100, log_path=None, 
            best_model_path=None, resume_path=None, progress=True, fast_loader=False,
            scheduler_patience=50, min_lr=1e-7):
        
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

        if X_val is not None and Y_val is not None:
            X_train_t = torch.tensor(Xn, dtype=self.dtype, device=self.device)
            Y_train_t = torch.tensor(Yn, dtype=self.dtype, device=self.device)
            
            X_val_n = (X_val - x_min) / x_scale * 2 - 1
            Y_val_n = (Y_val - y_min) / y_scale * 2 - 1
            X_val_t = torch.tensor(X_val_n, dtype=self.dtype, device=self.device)
            Y_val_t = torch.tensor(Y_val_n, dtype=self.dtype, device=self.device)
        else:
            n = len(Xn)
            idx = np.random.permutation(n)
            val_size = max(1, int(n * val_frac))
            train_idx = idx[val_size:]
            val_idx = idx[:val_size]
            
            X_train_t = torch.tensor(Xn[train_idx], dtype=self.dtype, device=self.device)
            Y_train_t = torch.tensor(Yn[train_idx], dtype=self.dtype, device=self.device)
            X_val_t = torch.tensor(Xn[val_idx], dtype=self.dtype, device=self.device)
            Y_val_t = torch.tensor(Yn[val_idx], dtype=self.dtype, device=self.device)

        train_ds = TensorDataset(X_train_t, Y_train_t)
        n_train = len(train_ds)
        if fast_loader:
            train_loader = None
        else:
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        layer_sizes = [X.shape[1]] + self.hidden + [Y.shape[1]]
        self.model = MLP(layer_sizes).to(device=self.device, dtype=self.dtype)

        #ВОССТАНОВЛЕНИЯ ОБУЧЕНИЯ
        if resume_path and os.path.exists(resume_path):
            print(f"  [ВОССТАНОВЛЕНИЕ] Загрузка весов из {resume_path}")
            ckpt = torch.load(resume_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt['state_dict'])
            # Обновляем нормировку на всякий случай, если данные поменялись
            self.norm_params = ckpt['norm_params']

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=scheduler_patience,
            min_lr=min_lr
        )
        criterion = nn.MSELoss()

        best_val_max = float('inf')
        best_state = None
        patience_counter = 0
        history = {'epoch': [], 'loss': [], 'val_max': []}

        log_f = None
        if log_path:
            os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
            log_f = open(log_path, 'a', encoding='utf-8') # 'a' чтобы дописывать при рестарте
            arch_str = '-'.join(map(str, self.hidden))
            log_f.write(f"\n# --- {'RESUME' if resume_path else 'START'} ---\n")
            log_f.write(f"# MLP({arch_str}) dtype={self.dtype} device={self.device} opt=Adam\n")
            log_f.write(f"# epochs={epochs}, batch_size={batch_size}, lr={lr}, patience={patience} (checks)\n")
            log_f.write("-" * 90 + "\n")
            log_f.write(
                f"{'epoch':>9} | {'train_loss':>12} | {'val_loss':>12} | "
                f"{'val_max':>10} | {'best_max':>10} | {'lr':>9} | {'patience':>9}\n"
            )
            log_f.write("-" * 90 + "\n")
            log_f.flush()

        arch_str = '-'.join(map(str, self.hidden))
        desc = f"MLP({arch_str}) {str(self.dtype).replace('torch.', '')} {self.device}"
        if progress:
            pbar = tqdm(
                range(1, epochs + 1), desc=desc, unit="эп.",
                dynamic_ncols=True, smoothing=0.01, mininterval=1.0,
            )
        else:
            pbar = range(1, epochs + 1)

        t0 = time.time()
        try:
            for epoch in pbar:
                self.model.train()
                train_loss_sum = 0.0
                if fast_loader:
                    perm = torch.randperm(n_train, device=self.device)
                    batches = (
                        (X_train_t[perm[i:i + batch_size]],
                         Y_train_t[perm[i:i + batch_size]])
                        for i in range(0, n_train, batch_size)
                    )
                else:
                    batches = train_loader
                for xb, yb in batches:
                    optimizer.zero_grad()
                    pred = self.model(xb)
                    loss = criterion(pred, yb)
                    loss.backward()
                    optimizer.step()
                    train_loss_sum += loss.item() * xb.size(0)
                train_loss_avg = train_loss_sum / n_train

                if progress and epoch % log_every != 0 and epoch != 1:
                    pbar.set_postfix(train=f"{train_loss_avg:.2e}", refresh=False)

                if epoch % log_every == 0 or epoch == 1:
                    self.model.eval()
                    with torch.no_grad():
                        pred_val = self.model(X_val_t)
                    pred_val_pix = (pred_val.cpu().numpy() + 1) / 2 * y_scale + y_min
                    true_val_pix = (Y_val_t.cpu().numpy() + 1) / 2 * y_scale + y_min
                    err = np.hypot(
                        pred_val_pix[:, 0] - true_val_pix[:, 0],
                        pred_val_pix[:, 1] - true_val_pix[:, 1]
                    )
                    val_max = err.max()
                    val_loss = criterion(pred_val, Y_val_t).item()

                    history['epoch'].append(epoch)
                    history['loss'].append(val_loss)
                    history['val_max'].append(val_max)
                    scheduler.step(val_max)

                    improved = val_max < best_val_max
                    if improved:
                        best_val_max = val_max
                        best_state = copy.deepcopy(self.model.state_dict())
                        
                        if best_model_path is not None:
                            self.save(best_model_path)
                            
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    cur_lr = optimizer.param_groups[0]['lr']

                    if log_f is not None:
                        mark = " *" if improved else ""
                        log_f.write(
                            f"{epoch:9d} | {train_loss_avg:12.3e} | "
                            f"{val_loss:12.3e} | {val_max:10.3e} | "
                            f"{best_val_max:10.3e} | {cur_lr:9.2e} | "
                            f"{patience_counter:9d}{mark}\n"
                        )
                        log_f.flush()

                    mark = "*" if improved else ""
                    if progress:
                        pbar.set_postfix(
                            train=f"{train_loss_avg:.2e}", val=f"{val_loss:.2e}",
                            vmax=f"{val_max:.3e}", best=f"{best_val_max:.3e}",
                            lr=f"{cur_lr:.1e}", pat=f"{patience_counter}/{patience}",
                            imp=mark,
                        )

                    if not improved and patience_counter >= patience:
                        if log_f is not None:
                            log_f.write(f"# Early stopping at epoch {epoch}\n")
                            log_f.flush()
                        if progress:
                            pbar.set_description(f"{desc} — early stop @ {epoch}")
                        break
        finally:
            if progress:
                pbar.close()
            if log_f is not None:
                log_f.close()

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.train_time = time.time() - t0
        self.history = history
        return self

    def predict(self, X, chunk_size=200_000):
        self.model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), chunk_size):
                x_batch = X[i:i+chunk_size]
                Xn = (x_batch - self.norm_params['x_min']) / self.norm_params['x_scale'] * 2 - 1
                Xt = torch.tensor(Xn, dtype=self.dtype, device=self.device)
                Yn = self.model(Xt).cpu().numpy()
                Y = (Yn + 1) / 2 * self.norm_params['y_scale'] + self.norm_params['y_min']
                preds.append(Y)
        return np.vstack(preds)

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
            'train_time': self.train_time,  # Сохраняем train_time
        }, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        dt = torch.float32 if 'float32' in ckpt['dtype'] else torch.float64
        obj = cls(ckpt['hidden'], dtype=dt, device=device)
        layer_sizes = [3] + obj.hidden + [2]
        obj.model = MLP(layer_sizes).to(device=device, dtype=dt)
        obj.model.load_state_dict(ckpt['state_dict'])
        obj.norm_params = ckpt['norm_params']
        obj.train_time = ckpt.get('train_time', None)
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
    print(f"  Сохранена кривая: {path}")

def _plot_error_map_dense(err_grid, width, height, path, title, vmax=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    if vmax is None:
        vmax = np.percentile(err_grid, 99)
    im = ax.imshow(err_grid.reshape(height, width), cmap='viridis',
                   extent=[0, width, height, 0], vmin=0, vmax=vmax)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label('Ошибка, пикс.')
    ax.set_xlabel('m_tr')
    ax.set_ylabel('n_tr')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Сохранена карта ошибок: {path}")

def _write_table(results, path):
    lines = [
        "# Этап 5. Нейросеть на полной цепочке",
        "",
        "| Метод | Параметров | Память (байт) | Время (с) | mean | RMSE | p95 | max(dense) | max(border) |",
        "|-------|-----------:|--------------:|----------:|-----:|-----:|----:|----------:|------------:|",
    ]
    for r in results:
        s = r['test_stats']
        bs = r['border_stats']
        # Безопасное форматирование train_time
        t_time = r['train_time'] if r['train_time'] is not None else 0.0
        lines.append(
            f"| {r['name']} | {r['n_params']} | {r['n_bytes']} | {t_time:.2f} | "
            f"{s['mean']:.4f} | {s['rmse']:.4f} | {s['p95']:.4f} | "
            f"{s['max']:.4f} | {bs['max']:.4f} |"
        )
    md = "\n".join(lines) + "\n"
    with open(path, 'w', encoding='utf-8') as f:
        f.write(md)


def run(rpc, height, utm_to_wgs84, grid_data, samples_path='data/samples.npz',
        output_dir='results', models_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    logs_dir = os.path.join(output_dir, '05_logs')
    maps_dir = os.path.join(output_dir, '05_error_maps')
    curves_dir = os.path.join(output_dir, '05_learning_curves')
    best_per_arch_dir = os.path.join(models_dir, 'best_results_mlp')
    
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(curves_dir, exist_ok=True)
    os.makedirs(best_per_arch_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("Этап 5. Нейросеть на полной цепочке")
    print("=" * 70)

    samples = _load_samples(samples_path)
    
    X_train, Y_train = _make_xy(samples['train_m_tr'], samples['train_n_tr'],
                                samples['train_m'], samples['train_n'], height)
    
    X_val, Y_val = _make_xy(samples['test_m_tr'], samples['test_n_tr'],
                            samples['test_m'], samples['test_n'], height)
                            
    X_border, Y_border = _make_xy(samples['border_m_tr'], samples['border_n_tr'],
                                  samples['border_m'], samples['border_n'], height)

    print("Генерация плотной тестовой выборки...")
    width_tr = int(grid_data['width_tr'])
    height_tr = int(grid_data['height_tr'])
    m_tr_dense, n_tr_dense = np.meshgrid(np.arange(width_tr), np.arange(height_tr))
    m_tr_dense = m_tr_dense.ravel()
    n_tr_dense = n_tr_dense.ravel()
    X_dense = np.column_stack([m_tr_dense, n_tr_dense, np.full_like(m_tr_dense, height)])

    from approx.chain import ReferenceChain
    chain = ReferenceChain(rpc, height, utm_to_wgs84, grid_data['gt'])
    Y_dense_list = []
    chunk_size = 200_000
    for i in range(0, len(X_dense), chunk_size):
        m_chunk = X_dense[i:i+chunk_size, 0]
        n_chunk = X_dense[i:i+chunk_size, 1]
        Y_dense_list.append(chain(m_chunk, n_chunk))
    Y_dense = np.vstack(Y_dense_list)

    cuda_avail = torch.cuda.is_available()
    print(f"CUDA доступна: {cuda_avail}")

    architectures = [
        [16, 16],
        [32, 32],
        [64, 64, 64],
        [128, 128, 128, 128],
    ]
    dtypes = ['f32', 'f64']
    devices = ['cpu']
    if cuda_avail:
        devices.append('cuda')

    results = []
    best_max_test = float('inf')
    md_path = os.path.join(output_dir, '05_table_mlp.md')

    for hidden in architectures:
        arch_str = '-'.join(map(str, hidden))
        for device in devices:
            for dtype_str in dtypes:
                dtype = torch.float32 if dtype_str == 'f32' else torch.float64
                name = f"MLP({arch_str})_{device}_{dtype_str}"
                
                model_path = os.path.join(models_dir, f"{name}.pth")
                best_arch_path = os.path.join(best_per_arch_dir, f"{name}_best.pth")

                if os.path.exists(model_path):
                    print(f"\n>>> Модель {name} уже полностью обучена. Загружаем результаты...")
                    approx = MLPApprox.load(model_path, device=device)
                else:
                    print(f"\n>>> Обучение {name}")
                    approx = MLPApprox(hidden, dtype=dtype, device=device)
                    
                    # Если есть чекпоинт, продолжаем с него
                    resume_from = best_arch_path if os.path.exists(best_arch_path) else None
                    
                    bs = 4096 if device == 'cuda' else 1024
                    approx.fit(X_train, Y_train, X_val=X_val, Y_val=Y_val,
                               epochs=200_000, batch_size=bs,
                               lr=1e-3, patience=150,
                               log_every=100, 
                               log_path=os.path.join(logs_dir, f"{name}.log"),
                               best_model_path=best_arch_path,
                               resume_path=resume_from)

                    approx.save(model_path)

                # Оценка на плотной сетке
                pred_dense = approx.predict(X_dense)
                stats_test = error_stats(pred_dense, Y_dense)
                err_dense = np.hypot(pred_dense[:, 0] - Y_dense[:, 0],
                                     pred_dense[:, 1] - Y_dense[:, 1])

                pred_border = approx.predict(X_border)
                stats_border = error_stats(pred_border, Y_border)

                map_path = os.path.join(maps_dir, f"{name}_error_map.png")
                _plot_error_map_dense(err_dense, width_tr, height_tr, map_path,
                                      f'Карта ошибок {name}')

                if not os.path.exists(model_path) or not os.path.exists(os.path.join(curves_dir, f"{name}_learning_curve.png")):
                    curve_path = os.path.join(curves_dir, f"{name}_learning_curve.png")
                    if approx.history is not None:
                        _plot_learning_curve(approx.history, curve_path, f'Learning curve {name}')

                res = {
                    'name': name,
                    'hidden': hidden,
                    'dtype': dtype_str,
                    'device': device,
                    'n_params': approx.n_params(),
                    'n_bytes': approx.n_bytes(),
                    'train_time': approx.train_time if approx.train_time is not None else 0.0,
                    'test_stats': stats_test,
                    'border_stats': stats_border,
                    'test_err': err_dense,
                }
                results.append(res)
                _write_table(results, md_path)

                if stats_test['max'] < best_max_test:
                    best_max_test = stats_test['max']
                    best_path = os.path.join(models_dir, 'best_mlp.pth')
                    approx.save(best_path)
                    print(f"  -> Новая глобальная лучшая модель сохранена: {best_path}")

    print(f"\nТаблица сохранена: {md_path}")
    return results