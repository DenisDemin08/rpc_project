import os
import platform
import numpy as np


def stage2_notes(samples_info, timing_results, step_info):
    t_1e6 = dict(timing_results)[10 ** 6]
    time_per_point = t_1e6 / 1e6

    step_names = ["аффинное", "UTM->B,L", "прямое RPC"]
    step_times = [step_info['t1'], step_info['t2'], step_info['t3']]
    slow_name = step_names[int(np.argmax(step_times))]

    md = " Эталонная цепочка, выборки и время\n\nВыборки:\n"
    for name, st in samples_info.items():
        md += (f"- `{name}`: {st['total']} точек, "
               f"внутри снимка {st['inside']} "
               f"({100.0 * st['frac']:.2f}%).\n")
    md += (
        f"\nВремя `reference_chain`:\n"
        f"- при N = 10^6: медиана {t_1e6:.3f} с, "
        f"т.е. {time_per_point:.3e} с/точка;\n"
        f"- доли шагов: аффинное {step_info['fracs'][0]:.2f}%, "
        f"UTM->B,L {step_info['fracs'][1]:.2f}%, "
        f"прямое RPC {step_info['fracs'][2]:.2f}%.\n\n"
        f"Самый медленный шаг: **{slow_name}**.\n"
    )
    return md


def stage4_notes(results):
    def row(r):
        s, bs = r['test_stats'], r['border_stats']
        name = r['name'].replace('BilinearGridApprox', 'Bilinear')
        return (f"| {name} | {r['n_nodes']} | {r['n_bytes']} | "
                f"{s['mean']:.4f} | {s['rmse']:.4f} | {s['p95']:.4f} | "
                f"{s['max']:.4f} | {bs['max']:.4f} |\n")

    md = " Этап 4. Классические аппроксимации\n\n"
    md += ("| Метод | Узлов | Память | mean | RMSE | p95 | "
           "max(test) | max(border) |\n"
           "|-------|------:|-------:|-----:|-----:|----:|"
           "----------:|------------:|\n")
    for r in results:
        md += row(r)
    return md


def stage5_notes(results, cuda_avail, device_name):
    md = " Этап 5. Нейросеть на полной цепочке\n\n"
    f32 = [r for r in results if r['hidden'] == [64, 64, 64] and r['dtype'] == 'f32']
    f64 = [r for r in results if r['hidden'] == [64, 64, 64] and r['dtype'] == 'f64']
    md += "Сравнение float32 и float64 для MLP(64-64-64):\n"
    for r in f32 + f64:
        md += (f"- {r['name']}: max(test)={r['test_stats']['max']:.6f}, "
               f"max(border)={r['border_stats']['max']:.6f}\n")
    md += f"\nПараметры компьютера:\n- CUDA доступна: {cuda_avail}\n"
    if cuda_avail:
        md += f"- Видеокарта: {device_name}\n"
    md += f"- Процессор: {platform.processor()}\n"
    return md


def stage5_extra_notes(results):
    if not results:
        return " Нет данных бенчмарка.\n"

    gdal_res = next((r for r in results if 'GDAL' in r['name']), None)
    mlps = [r for r in results if 'GDAL' not in r['name']]
    
    fastest_mlp = min(mlps, key=lambda x: x['time']) if mlps else None

    md = " Доп. Этап 5. Бенчмарк инференса (MLP vs GDAL)\n\n"
    
    if gdal_res and fastest_mlp:
        speedup = gdal_res['time'] / fastest_mlp['time']
        md += f"Самая быстрая нейросеть: **{fastest_mlp['name']}** (ускорение в **{speedup:.1f} раз** по сравнению с GDAL).\n\n"

    pts_count = 399423 

    md += ("| Метод | Устройство | Точность | Время (с) | Точек/с | Max err |\n"
           "|-------|------------|----------|-----------|---------|---------|\n")

    for r in results:
        pts_per_sec = pts_count / r['time']
        name = r['name'].replace('ReferenceChain', 'Chain')
        md += (f"| {name} | {r['device']} | {r['dtype']} | {r['time']:.4f} | "
               f"{pts_per_sec:,.0f} | {r['max']:.4f} |\n")
               
    return md


def _stage6_best(results):
    residual = [r for r in results if r.get('kind') == 'residual']
    full = [r for r in results if r.get('kind') == 'full']
    affine = next((r for r in results if r.get('kind') == 'affine'), None)
    best_res = min(residual, key=lambda r: r['test_stats']['max']) if residual else None
    best_full = None
    if best_res is not None:
        key = (tuple(best_res['hidden']), best_res['device'], best_res['dtype'])
        best_full = next((r for r in full
                          if (tuple(r['hidden']), r['device'], r['dtype']) == key), None)
    if best_full is None and full:
        best_full = min(full, key=lambda r: r['test_stats']['max'])
    return best_res, best_full, affine


def stage6_notes(results):
    best_res, best_full, affine = _stage6_best(results)
    full = [r for r in results if r.get('kind') == 'full']
    overall_full = min(full, key=lambda r: r['test_stats']['max']) if full else None
    md = " Этап 6. Нейросеть на остатке\n\n"
    if best_res is None:
        return md + "Нет результатов.\n"

    s = best_res['test_stats']
    md += (f"Лучшая сеть на остатке: **{best_res['name']}**, "
           f"max(dense) = **{s['max']:.3e}** пикс., "
           f"RMSE = **{s['rmse']:.3e}** пикс.\n")
    data_info = affine.get('data_info') if affine is not None else None
    if data_info:
        def num(v):
            return f"{v:,}".replace(',', ' ')
        md += (f"\nТочки: обучение MLP и настройка `AffineApprox` — "
               f"**{num(data_info['train'])}**; инференс/оценка — dense "
               f"**{num(data_info['dense'])}**, test {num(data_info['test'])}, "
               f"border {num(data_info['border'])}.\n")
    if best_full is not None:
        fmax = best_full['test_stats']['max']
        md += (f"\nЛучшая полная сеть этапа 5 той же архитектуры "
               f"({best_full['name']}): max(dense) = {fmax:.4f} пикс.\n")
        md += (f"\n**Ошибка уменьшилась примерно в {fmax / s['max']:.0f} раз** "
               f"по сравнению с полной сетью той же архитектуры на этапе 5. ")
        if overall_full is not None and overall_full is not best_full:
            omax = overall_full['test_stats']['max']
            md += (f"Даже относительно лучшей полной сети этапа 5 "
                   f"({overall_full['name']}, max = {omax:.4f} пикс.) выигрыш "
                   f"составляет **{omax / s['max']:.0f} раз**. ")
        md += (f"Причина: аффинное преобразование уже объясняет линейную часть "
               f"отображения, и сети не нужно выучивать числа порядка тысяч "
               f"пикселей. Остаток мал (доли пикселя) и меняется плавно; после "
               f"его нормировки на собственный размах сеть работает в удобном "
               f"диапазоне и не страдает от округления float32. Поэтому даже "
               f"маленькая MLP(16-16) на остатке обгоняет полные сети в тысячи раз.\n")
    if affine is not None:
        amax = affine['test_stats']['max']
        md += (f"\nОтносительно базы `AffineApprox` (max = {amax:.4f} пикс.) "
               f"остаточная сеть уменьшает ошибку в "
               f"**{amax / s['max']:.1f} раз**.\n")
        md += ("\nНормировка координат перед МНК в `AffineApprox` улучшает "
               "обусловленность задачи, но её ошибка (≈0.0043 пикс.) "
               "определяется нелинейностью цепочки, а не округлением.\n")

    precision = affine.get('precision_floor') if affine is not None else None
    if precision is not None:
        md += (f"\n**Предел точности эталона.** Глобальный полином Чебышёва "
               f"{precision['deg']}-й степени по тем же точкам даёт на dense "
               f"max = {precision['max']:.2e} пикс. (RMSE {precision['rmse']:.2e}); "
               f"увеличение степени до 24 результат не меняет. Предел задан "
               f"округлением эталонной цепочки: lat/lon хранятся в float64, "
               f"что соответствует ~3·10⁻¹⁰ пикс. Поэтому 10⁻¹⁰ «на всех "
               f"точках» недостижимо без изменения эталона. У MLP предельная "
               f"точность на остатке — порядка 10⁻⁵…10⁻⁶ пикс.: идеальная "
               f"оптимизация (LBFGS) для 16-16 и 32-32 даёт ~2·10⁻⁵, а прогон "
               f"на 100 000 эпох с выбором лучшей модели выходит на "
               f"1.5·10⁻⁵…4·10⁻⁶.\n")

    md += ("\nДополнительно к архитектурам из задания (`16-16`, `32-32`) по "
           "графику `06_benchmark/06_speed_vs_error.png` выбраны `64-64-64` и "
           "`128-128-128-128`: `128-128-128-128` даёт минимальную ошибку "
           "среди полных сетей, а `64-64-64` — хороший компромисс между "
           "скоростью инференса и точностью.\n")

    md += ("\n| Сравнение | max(dense), пикс. | Уменьшение |\n"
           "|-----------|------------------:|-----------:|\n")
    if best_full is not None:
        md += (f"| Полная сеть этапа 5 ({best_full['name']}) | "
               f"{best_full['test_stats']['max']:.4f} | — |\n")
    if affine is not None:
        md += (f"| AffineApprox (база) | {affine['test_stats']['max']:.4f} | — |\n")
    factor = (best_full['test_stats']['max'] / s['max']) if best_full is not None else float('nan')
    md += (f"| Сеть на остатке ({best_res['name']}) | {s['max']:.3e} | "
           f"{factor:.0f}× к полной |\n")
    return md


def write_stage6_report(results, path='results/06_report.md'):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    text = "# Этап 6. Нейросеть на остатке\n\n"
    body = stage6_notes(results).replace(" Этап 6. Нейросеть на остатке\n\n", "", 1)
    text += body
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Отчёт: {path}")
    return path



def write_stage4_report(results, path='results/04_report.md'):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    text = "# Этап 4. Классические способы аппроксимации\n\n"
    text += stage4_notes(results)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Отчёт: {path}")
    return path


def stage7_notes(results):
    """Краткий итог этапа 7 для notes.md."""
    from approx.final import _fmt_err, _us_per_point

    rows = results['rows']
    speed = results['speed']
    n_dense = results['data_info']['dense']

    ref = next(r for r in rows if r['kind'] == 'reference')
    aff = next(r for r in rows if r['kind'] == 'classic' and 'Affine' in r['name'])
    bil = next(r for r in rows if r['kind'] == 'classic' and 'Bilinear' in r['name'])
    full = next(r for r in rows if r['kind'] == 'full')
    res = next(r for r in rows if r['kind'] == 'residual')

    def find_speed(name, device='cpu'):
        return next((s for s in speed if s['name'] == name and s['device'] == device), None)

    sp_res_cpu = find_speed(res['name'], 'cpu')
    sp_res_gpu = find_speed(res['name'], 'cuda')
    sp_full_cpu = find_speed(full['name'], 'cpu')
    sp_full_gpu = find_speed(full['name'], 'cuda')

    ratio = full['stats_test']['max'] / res['stats_test']['max']

    md = " Этап 7. Итоговое сравнение\n\n"
    md += (f"Лучший способ: **{res['name']}** — max(test) = "
           f"**{_fmt_err(res['stats_test']['max'])}** пикс., RMSE = "
           f"{_fmt_err(res['stats_test']['rmse'])} пикс., max(border) = "
           f"{_fmt_err(res['stats_border']['max'])} пикс. Полная сеть "
           f"**{full['name']}** даёт max(test) = "
           f"{_fmt_err(full['stats_test']['max'])} пикс.; выигрыш остатка — "
           f"**{ratio:.0f}×**.\n")
    md += (f"\nСкорость на {n_dense:,} точках: residual CPU "
           f"{_us_per_point(sp_res_cpu['total'], n_dense):.3f} мкс/точка"
           .replace(',', ' '))
    if sp_res_gpu is not None:
        md += (f", GPU {_us_per_point(sp_res_gpu['total'], n_dense):.3f} мкс/точка "
               f"(H2D {sp_res_gpu['h2d']:.3f} с, вычисление "
               f"{sp_res_gpu['compute']:.3f} с, D2H {sp_res_gpu['d2h']:.3f} с)")
    md += (f"; полная сеть CPU "
           f"{_us_per_point(sp_full_cpu['total'], n_dense):.3f} мкс/точка")
    if sp_full_gpu is not None:
        md += (f", GPU {_us_per_point(sp_full_gpu['total'], n_dense):.3f} мкс/точка")
    md += (f". Эталон: {_us_per_point(ref['t_cpu'], n_dense):.3f} мкс/точка, "
           f"Affine: {_us_per_point(aff['t_cpu'], n_dense):.3f}, "
           f"Bilinear(256): {_us_per_point(bil['t_cpu'], n_dense):.3f}.\n")
    md += ("\nВыходные файлы: `07_summary_table.md`, `07_memory_vs_error.png`, "
           "`07_output_mosaic.png`, `output_reference.tif`, `07_conclusions.md`.\n")
    return md


def update_notes(path, sections):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        text = ""

    for tag, content in sections.items():
        start = f"<!-- {tag}_START -->"
        end = f"<!-- {tag}_END -->"
        block = f"{start}\n{content}\n{end}"
        if start in text and end in text:
            pre = text.split(start)[0]
            post = text.split(end, 1)[1]
            text = pre + block + post
        else:
            sep = "\n" if text and not text.endswith("\n") else ""
            text = text + sep + block + "\n"

    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Обновлён: {path}")