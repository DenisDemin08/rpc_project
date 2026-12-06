import os
import time
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from approx.mlp import MLPApprox
from approx.chain import ReferenceChain
from approx.metrics import error_stats


def _plot_speed_vs_error(results, path):
    # Разделяем GDAL и MLP для красивого графика
    gdal_res = next((r for r in results if 'GDAL' in r['name']), None)
    mlps = [r for r in results if 'GDAL' not in r['name']]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    names = [r['name'].replace('MLP', '').replace('_', '\n') for r in mlps]
    if gdal_res:
        names = ['GDAL'] + names

    times = [gdal_res['time']] + [r['time'] for r in mlps] if gdal_res else [r['time'] for r in mlps]
    max_errs = [gdal_res['max']] + [r['max'] for r in mlps] if gdal_res else [r['max'] for r in mlps]

    # График 1: Скорость (лог-шкала)
    colors = ['red'] + ['C0'] * len(mlps) if gdal_res else ['C0'] * len(mlps)
    ax1.bar(names, times, color=colors, alpha=0.7)
    ax1.set_ylabel('Время инференса, с (log scale)')
    ax1.set_yscale('log')
    ax1.set_title('Скорость предсказания (ниже — лучше)')
    ax1.tick_params(axis='x', rotation=45)

    # График 2: Максимальная ошибка
    ax2.bar(names, max_errs, color=colors, alpha=0.7)
    ax2.set_ylabel('Максимальная ошибка, пикс.')
    ax2.set_title('Точность (ниже — лучше)')
    ax2.tick_params(axis='x', rotation=45)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Сохранен график: {path}")


def run(rpc, height, utm_to_wgs84, grid_data, samples_path='data/samples.npz',
        output_dir='results', models_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    bench_dir = os.path.join(output_dir, '06_benchmark')
    os.makedirs(bench_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("Доп. Этап 6. Бенчмарк инференса: MLP vs GDAL")
    print("=" * 70)

    # 1. Загрузка тестовых данных
    s = np.load(samples_path)
    m_tr = s['test_m_tr']
    n_tr = s['test_n_tr']
    X_test = np.column_stack([m_tr, n_tr, np.full_like(m_tr, height)])
    Y_test = np.column_stack([s['test_m'], s['test_n']])
    print(f"Тестовая выборка: {len(X_test)} точек")

    results = []

    # 2. Тестирование GDAL (эталонная цепочка)
    chain = ReferenceChain(rpc, height, utm_to_wgs84, grid_data['gt'])
    
    # Прогрев
    _ = chain(m_tr[:1000], n_tr[:1000])
    
    t0 = time.perf_counter()
    pred_gdal = chain(m_tr, n_tr)
    t_gdal = time.perf_counter() - t0
    
    stats_gdal = error_stats(pred_gdal, Y_test)
    results.append({
        'name': 'GDAL ReferenceChain',
        'device': 'cpu',
        'dtype': 'f64',
        'time': t_gdal,
        'mean': stats_gdal['mean'],
        'rmse': stats_gdal['rmse'],
        'max': stats_gdal['max']
    })
    print(f"  GDAL ReferenceChain      | Время: {t_gdal:8.3f} с | Max err: {stats_gdal['max']:.4f}")

    # 3. Тестирование всех MLP моделей
    # Ищем все .pth файлы, начинающиеся с "MLP"
    model_paths = glob.glob(os.path.join(models_dir, "MLP*.pth"))
    model_paths.sort()

    for path in model_paths:
        name = os.path.basename(path).replace('.pth', '')
        
        # Определяем устройство по имени файла
        device = 'cuda' if 'cuda' in name and torch.cuda.is_available() else 'cpu'

        try:
            approx = MLPApprox.load(path, device=device)
        except Exception as e:
            print(f"  [Ошибка] Не удалось загрузить {name}: {e}")
            continue

        # Прогрев
        _ = approx.predict(X_test[:1000])
        if device == 'cuda':
            torch.cuda.synchronize()

        # Замер времени
        t0 = time.perf_counter()
        pred_mlp = approx.predict(X_test)
        if device == 'cuda':
            torch.cuda.synchronize()
        t_mlp = time.perf_counter() - t0

        stats_mlp = error_stats(pred_mlp, Y_test)
        
        results.append({
            'name': name,
            'device': device,
            'dtype': 'f64' if 'f64' in name else 'f32',
            'time': t_mlp,
            'mean': stats_mlp['mean'],
            'rmse': stats_mlp['rmse'],
            'max': stats_mlp['max']
        })
        print(f"  {name:<25} | Время: {t_mlp:8.3f} с | Max err: {stats_mlp['max']:.4f}")

    # 4. Сохранение таблицы
    lines = [
        "# Бенчмарк: Нейросети vs GDAL (Инференс)",
        "",
        f"Выборка: `test` ({len(X_test)} точек).",
        "Время замерено без учета загрузки данных в память, чистое время предсказания.",
        "",
        "| Метод | Устройство | Точность | Время (с) | Точек/с | mean | RMSE | max |",
        "|-------|------------|----------|-----------|---------|------|------|-----|"
    ]
    
    for r in results:
        pts_per_sec = len(X_test) / r['time']
        lines.append(
            f"| {r['name']} | {r['device']} | {r['dtype']} | {r['time']:.4f} | {pts_per_sec:,.0f} | "
            f"{r['mean']:.4f} | {r['rmse']:.4f} | {r['max']:.4f} |"
        )

    md_text = "\n".join(lines)
    md_path = os.path.join(bench_dir, '06_table_benchmark.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_text)
    print(f"\nТаблица сохранена: {md_path}")

    # 5. Построение графика
    png_path = os.path.join(bench_dir, '06_speed_vs_error.png')
    _plot_speed_vs_error(results, png_path)

    return results