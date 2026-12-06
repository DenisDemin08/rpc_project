# -*- coding: utf-8 -*-
"""Формирование markdown-фрагментов и обновление notes.md."""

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


def write_stage4_report(results, path='results/04_report.md'):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    text = "# Этап 4. Классические способы аппроксимации\n\n"
    text += stage4_notes(results)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Отчёт: {path}")
    return path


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