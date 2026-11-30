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
from approx.chain import (create_samples, plot_error_map,
                          measure_timing, plot_timing, ReferenceChain)
from approx.report import (stage2_notes, stage4_notes, stage5_notes,
                           write_stage4_report, update_notes)


def main():
    rpc = RPC('data/rpc.txt')
    height = rpc.HEIGHT_OFF

    # task1.run(rpc, height)
    # task2.run(rpc, height)
    utm_data = task3.run(rpc, height)
    grid_data = task4.run(rpc, height, utm_data['utm_to_wgs84'],
                          utm_data['wgs84_to_utm'])
    task5.run(rpc, height, utm_data['utm_to_wgs84'], grid_data)
    # task6.run(rpc, height, utm_data['utm_to_wgs84'], grid_data)
    # task7.run_approximation(rpc, height, utm_data['utm_to_wgs84'],
    #                         utm_data['wgs84_to_utm'], grid_data)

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

    stage5_results = stage5_mlp.run(
        rpc, height,
        samples_path='data/samples.npz',
        output_dir='results',
        models_dir='models',
    )

    # markdown
    write_stage4_report(stage4_results, path='results/04_report.md')
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else '—'
    update_notes("notes.md", {
        "STAGE2": stage2_notes(samples_info, timing_results, step_info),
        "STAGE4": stage4_notes(stage4_results),
        "STAGE5": stage5_notes(stage5_results, cuda_avail, device_name),
    })

    print("\nГотово: results/04_report.md, results/05_table_mlp.md, "
          "data/samples.npz, notes.md, models/")


if __name__ == '__main__':
    main()