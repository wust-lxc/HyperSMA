import warnings
warnings.filterwarnings("ignore")

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

from hypersma.dataset_alignment import align_dataset
from hypersma.data_paths import resolve_data_root


def _remove_if_exists(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


def main(result_dir=None, *, stem="human_lymph_node", input_dir=None):
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if result_dir is None:
        result_dir = os.path.join(root_dir, "Human_lymph_node_result")
    location_dir = os.path.join(result_dir, "location")
    os.makedirs(location_dir, exist_ok=True)

    processed_file = os.path.join(result_dir, f"{stem}_processed.h5ad")
    order_file = os.path.join(result_dir, "predicted_slice_order.csv")

    if not os.path.exists(processed_file):
        raise FileNotFoundError("human_lymph_node_processed.h5ad not found. Run 03_slice_order_and_z_reconstruction.py first.")
    if not os.path.exists(order_file):
        raise FileNotFoundError("predicted_slice_order.csv not found. Run 03_slice_order_and_z_reconstruction.py first.")

    adata = sc.read_h5ad(processed_file)
    dataset = {"human_lymph_node": "Human_lymph_node", "human_tonsil": "Human_tonsil"}[stem]
    source = input_dir or (resolve_data_root(root_dir) / dataset)
    align_dataset(adata, dataset, source)

    plt.figure(figsize=(6.8, 5.6))
    sc.pl.embedding(
        adata,
        basis="transform_init",
        color=["batch", "Domain"],
        frameon=False,
        ncols=2,
        s=6,
        show=False,
    )
    plt.savefig(os.path.join(location_dir, "alignment_init.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6.8, 5.6))
    sc.pl.embedding(
        adata,
        basis="transform_fine",
        color=["batch", "Domain"],
        frameon=False,
        ncols=2,
        s=6,
        show=False,
    )
    plt.savefig(os.path.join(location_dir, "alignment_fine.png"), dpi=300, bbox_inches="tight")
    plt.close()

    _remove_if_exists(os.path.join(location_dir, "alignment_displacement.csv"))

    adata.write(processed_file)
    print(f"Updated processed data: {processed_file}")


if __name__ == "__main__":
    main()
