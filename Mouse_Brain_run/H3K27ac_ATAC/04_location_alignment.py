import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

from hypersma.dataset_alignment import align_dataset
from hypersma.data_paths import resolve_data_root


def main():
    root_dir = Path(__file__).resolve().parents[2]
    result_dir = root_dir / "Mouse_brain_result" / "H3K27ac_ATAC"
    location_dir = result_dir / "location"
    location_dir.mkdir(parents=True, exist_ok=True)

    processed_file = result_dir / "h3k27ac_atac_processed.h5ad"
    if not processed_file.exists():
        raise FileNotFoundError("h3k27ac_atac_processed.h5ad not found. Run 03_slice_order_and_z_reconstruction.py first.")

    adata = sc.read_h5ad(processed_file)
    align_dataset(adata, "Mouse_Brain", resolve_data_root(root_dir) / "Mouse_Brain")

    for basis, filename in [
        ("transform_init", "alignment_init.png"),
        ("transform_fine", "alignment_fine.png"),
    ]:
        plt.figure(figsize=(7.0, 3.8))
        sc.pl.embedding(
            adata,
            basis=basis,
            color=["batch", "Domain"],
            frameon=False,
            ncols=2,
            s=6,
            show=False,
        )
        plt.savefig(location_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()

    adata.write(processed_file)
    print(f"Updated processed data: {processed_file}")


if __name__ == "__main__":
    main()
