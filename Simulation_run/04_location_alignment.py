import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc

from hypersma.dataset_alignment import align_dataset
from hypersma.data_paths import resolve_data_root


def _configure_r_env() -> None:
    os.environ.setdefault(
        "R_DEFAULT_PACKAGES",
        "stats,utils,grDevices,graphics,methods",
    )
    if Path("/usr/bin/Rscript").exists():
        os.environ["R_HOME"] = "/usr/lib/R"
        os.environ["PATH"] = "/usr/bin" + os.pathsep + os.environ.get("PATH", "")
        return

    env_prefix = os.environ.get("CONDA_PREFIX")
    if not env_prefix:
        return
    os.environ["R_HOME"] = str(Path(env_prefix) / "lib" / "R")
    os.environ["PATH"] = str(Path(env_prefix) / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ["LD_LIBRARY_PATH"] = str(Path(env_prefix) / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")


def main():
    _configure_r_env()

    vis_dot_size = 6

    root_dir = Path(__file__).resolve().parent.parent
    result_dir = root_dir / "Simulation_result"
    location_dir = result_dir / "location"
    location_dir.mkdir(parents=True, exist_ok=True)

    processed_file = result_dir / "simulation_processed.h5ad"
    order_file = result_dir / "predicted_slice_order.csv"

    if not processed_file.exists():
        raise FileNotFoundError("simulation_processed.h5ad not found. Run 03_slice_order_and_z_reconstruction.py first.")
    if not order_file.exists():
        raise FileNotFoundError("predicted_slice_order.csv not found. Run 03_slice_order_and_z_reconstruction.py first.")

    adata = sc.read_h5ad(processed_file)
    align_dataset(adata, "Simulation", resolve_data_root(root_dir) / "Simulation")

    plt.figure(figsize=(6.8, 5.6))
    sc.pl.embedding(
        adata,
        basis="transform_init",
        color=["batch", "Domain"],
        frameon=False,
        ncols=2,
        s=vis_dot_size,
        show=False,
    )
    plt.savefig(location_dir / "alignment_init.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6.8, 5.6))
    sc.pl.embedding(
        adata,
        basis="transform_fine",
        color=["batch", "Domain"],
        frameon=False,
        ncols=2,
        s=vis_dot_size,
        show=False,
    )
    plt.savefig(location_dir / "alignment_fine.png", dpi=300, bbox_inches="tight")
    plt.close()

    rms_init = adata.uns["alignment_rms_init"]
    rms_fine = adata.uns["alignment_rms_fine"]
    pd.DataFrame(
        {
            "metric": ["rms_displacement_vs_input"],
            "init": [rms_init],
            "fine": [rms_fine],
        }
    ).to_csv(location_dir / "alignment_displacement.csv", index=False)

    adata.write(processed_file)
    print(f"Updated processed data: {processed_file}")


if __name__ == "__main__":
    main()
