#!/usr/bin/env python3
"""Run the HyperSMA RNA–ADT pipeline on the three human tonsil sections."""

import argparse
import os
import sys
from importlib import import_module
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
CLUSTER_COUNT = 6
sys.path.insert(0, str(CODE_ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "embed", "order", "align", "export"), default="all")
    parser.add_argument("--input-dir", type=Path, help="Directory containing slice1, slice2 and slice3")
    parser.add_argument("--output-dir", type=Path, default=CODE_ROOT / "Human_tonsil_result")
    parser.add_argument("--clusters", type=int, choices=(CLUSTER_COUNT,), default=CLUSTER_COUNT,
                        help="Human tonsil uses six mclust components")
    args = parser.parse_args()

    os.environ.setdefault("MPLBACKEND", "Agg")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

    import pandas as pd

    # Keep H5AD indices writable by AnnData 0.10 with newer pandas.
    pd.set_option("future.infer_string", False)

    from hypersma.data_paths import resolve_data_root
    from prepare_data import SLICES, STEM, prepare

    source = args.input_dir
    if source is None and args.stage in ("all", "prepare", "align"):
        data_root = resolve_data_root(CODE_ROOT)
        source = data_root / "Human_tonsil"
    if args.stage in ("all", "prepare"):
        prepare(source.resolve(), args.output_dir.resolve())

    run_dir = str(args.output_dir.resolve())
    steps = (
        ("embed", "02_embedding_alignment", {
            "cluster_num": args.clusters,
            "annotations_prepared": True,
            "sim_threshold": 0.90,
            "hgat_seed": 42,
            "mclust_pca_components": 14,
            "mclust_model_name": "EEE",
            "require_all_clusters": True,
        }),
        ("order", "03_slice_order_and_z_reconstruction", {"fixed_order": SLICES}),
        ("align", "04_location_alignment", {"input_dir": source}),
        ("export", "05_build_3d_and_export", {"tissue_name": "Human tonsil"}),
    )
    for stage, module_name, options in steps:
        if args.stage in ("all", stage):
            print(f"Running {stage}", flush=True)
            module = import_module(f"Human_lymph_node_run.{module_name}")
            module.main(run_dir, stem=STEM, **options)


if __name__ == "__main__":
    main()
