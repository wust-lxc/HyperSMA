import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import scanpy as sc

from hypersma.loc_prediction import sort_slices


def main(result_dir=None, *, stem="human_lymph_node", fixed_order=None):
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if result_dir is None:
        result_dir = os.path.join(root_dir, "Human_lymph_node_result")

    processed_file = os.path.join(result_dir, f"{stem}_processed.h5ad")
    attention_file = os.path.join(result_dir, "embedding", "attention.csv")
    order_file = os.path.join(result_dir, "predicted_slice_order.csv")

    if not os.path.exists(processed_file):
        raise FileNotFoundError("human_lymph_node_processed.h5ad not found. Run 02_embedding_alignment.py first.")
    adata = sc.read_h5ad(processed_file)
    if fixed_order is None:
        if not os.path.exists(attention_file):
            raise FileNotFoundError("attention.csv not found. Run 02_embedding_alignment.py first.")
        attention = pd.read_csv(attention_file, index_col=0)
        attention.index = attention.index.astype(str)
        attention.columns = attention.columns.astype(str)
        anchor = (
            adata.obs[["batch", "slice_order"]]
            .drop_duplicates()
            .sort_values("slice_order")
            .iloc[0]["batch"]
        )
        dists_pred = sort_slices(attention, start=str(anchor))
        print(f"Anchor slice for ordering: {anchor}")
    else:
        if len(fixed_order) != len(set(fixed_order)) or set(fixed_order) != set(adata.obs["batch"].astype(str)):
            raise ValueError("Fixed slice order must cover exactly the input slices.")
        dists_pred = {slice_name: index for index, slice_name in enumerate(fixed_order)}
        print("Using the dataset slice order:", ", ".join(fixed_order))

    order_df = pd.DataFrame(
        {
            "batch": list(dists_pred.keys()),
            "score": list(dists_pred.values()),
        }
    ).sort_values("score", ascending=True)

    if order_df.shape[0] > 1:
        order_df["z_rec"] = np.linspace(0.0, float(order_df.shape[0] - 1), order_df.shape[0])
    else:
        order_df["z_rec"] = 0.0

    score_map = dict(zip(order_df["batch"], order_df["score"]))
    z_map = dict(zip(order_df["batch"], order_df["z_rec"]))

    adata.obs["z_rec_raw"] = adata.obs["batch"].astype(str).map(score_map).astype(float)
    adata.obs["z_rec"] = adata.obs["batch"].astype(str).map(z_map).astype(float)

    order_df.to_csv(order_file, index=False)
    adata.write(processed_file)

    print(f"Saved predicted order to: {order_file}")
    print(f"Updated processed data: {processed_file}")


if __name__ == "__main__":
    main()
