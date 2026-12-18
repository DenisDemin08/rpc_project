from osgeo import gdal
gdal.UseExceptions()

import numpy as np
import torch

from approx.rpc_model import RPC
import approx.forward as task1
import approx.inverse as task2
import approx.utm as task3
import approx.output_grid as task4
import approx.full_chain as task5
import approx.compare_gdal as task6
import approx.approximation as task7
import approx.classic as stage4_classic
import approx.mlp as stage5_mlp
import approx.benchmark as stage5_extra
import approx.residual as stage6_residual
import approx.final as stage7_final
from approx.chain import (create_samples, plot_error_map,
                          measure_timing, plot_timing, ReferenceChain)
from approx.report import (stage2_notes, stage4_notes, stage5_notes, stage5_extra_notes,
                           stage6_notes, stage7_notes, write_stage4_report,
                           write_stage6_report, update_notes)


def main():
    rpc = RPC('data/rpc.txt')
    height = rpc.HEIGHT_OFF

    utm_data = task3.run(rpc, height)
    grid_data = task4.run(rpc, height, utm_data['utm_to_wgs84'],
                          utm_data['wgs84_to_utm'])
    task5.run(rpc, height, utm_data['utm_to_wgs84'], grid_data)

    print("Эталонная цепочка, выборки и время")

    samples_info = create_samples(rpc, height, utm_data['utm_to_wgs84'],
                                  grid_data, path="data/samples.npz")
    for name, st in samples_info.items():
        print(f"{name}: всего {st['total']}, внутри снимка "
              f"{st['inside']} ({100.0 * st['frac']:.2f}%)")

    samples = np.load("data/samples.npz")
    plot_error_map(samples["train_m_tr"], samples["train_n_tr"],
                   samples["train_m_tr"] / 1000.0,
                   "results/02_error_map_test.png")

    chain = ReferenceChain(rpc, height, utm_data['utm_to_wgs84'],
                           grid_data['gt'])
    timing_results, step_info = measure_timing(
        chain, grid_data['width_tr'], grid_data['height_tr'])
    plot_timing(timing_results, "results/02_timing_chain.png")

    stage4_results = stage4_classic.run(
        rpc, height,
        utm_to_wgs84=utm_data['utm_to_wgs84'],
        grid_data=grid_data,
        samples_path='data/samples.npz',
        output_dir='results',
    )

    # Запуск бенчмарка инференса (Доп. Этап 5)
    stage5_extra_results = stage5_extra.run(
        rpc, height,
        utm_to_wgs84=utm_data['utm_to_wgs84'],
        grid_data=grid_data,
        samples_path='data/samples.npz',
        output_dir='results',
        models_dir='models',
    )

    write_stage4_report(stage4_results, path='results/04_report.md')

    # Этап 6. Нейросеть на остатке
    stage6_results, _, _, _ = stage6_residual.run(
        rpc, height,
        utm_to_wgs84=utm_data['utm_to_wgs84'],
        grid_data=grid_data,
        samples_path='data/samples.npz',
        output_dir='results',
        models_dir='models',
    )
    write_stage6_report(stage6_results, path='results/06_report.md')

    # Этап 7. Итоговое сравнение и выходное изображение
    stage7_results = stage7_final.run(
        rpc, height,
        utm_to_wgs84=utm_data['utm_to_wgs84'],
        grid_data=grid_data,
        samples_path='data/samples.npz',
        output_dir='results',
        models_dir='models',
        source_path='data/example.tiff',
    )

    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else '—'
    

    update_notes("notes.md", {
        "STAGE2": stage2_notes(samples_info, timing_results, step_info),
        "STAGE4": stage4_notes(stage4_results),
        "STAGE5_EXTRA": stage5_extra_notes(stage5_extra_results), # <-- Доп. этап
        "STAGE6": stage6_notes(stage6_results),
        "STAGE7": stage7_notes(stage7_results),
    })

    print("\nГотово: результаты сохранены в results/ и models/")


if __name__ == '__main__':
    main()