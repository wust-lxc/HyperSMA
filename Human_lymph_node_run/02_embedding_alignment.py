import warnings
warnings.filterwarnings("ignore")

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import scanpy as sc
import json
from anndata import AnnData
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from hypersma.emb_alignment import Emb_Align
from hypersma.multi_emb_alignment import Multi_Emb_Align
from hypersma.utils import set_seed, cluster_func


def _moran_i_knn(values: np.ndarray, coords: np.ndarray, k: int = 10) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    coords = np.asarray(coords, dtype=np.float64)
    n = values.shape[0]
    if n < 3:
        return np.nan

    k_use = max(1, min(k, n - 1))
    nbrs = NearestNeighbors(n_neighbors=k_use + 1, metric="euclidean").fit(coords)
    neigh_idx = nbrs.kneighbors(coords, return_distance=False)[:, 1:]

    z = values - values.mean()
    denom = np.sum(z * z)
    if denom <= 0:
        return np.nan

    w = 1.0 / float(k_use)
    num = np.sum(z[:, None] * z[neigh_idx] * w)
    return float(num / denom)


def _compute_slice_moran(adata, domain_key="Domain", spatial_key="spatial", slice_key="batch", k=6):
    rows = []
    for slice_name in sorted(adata.obs[slice_key].astype(str).unique()):
        adata_tmp = adata[adata.obs[slice_key].astype(str) == slice_name].copy()
        coords = adata_tmp.obsm[spatial_key]
        codes = pd.Categorical(adata_tmp.obs[domain_key].astype(str)).codes.astype(np.float64)
        rows.append(
            {
                "metric_group": "moran",
                "metric_name": "moran_i_domain_knn",
                "slice": str(slice_name),
                "slice_pair": "",
                "value": float(_moran_i_knn(codes, coords, k=k)),
                "extra": f"k={k};n_cells={adata_tmp.n_obs}",
            }
        )
    return rows


def _embedding_diagnostics(
    adata, rep_keys, batch_key="batch", truth_key="final_annot", pred_key="Domain",
    *, ignore_unannotated=False,
):
    rows = []
    labels = [batch_key]
    truth_mask = np.ones(adata.n_obs, dtype=bool)
    if truth_key in adata.obs:
        labels.append(truth_key)
        if ignore_unannotated:
            truth_mask = adata.obs[truth_key].notna().to_numpy()

    for rep_key in rep_keys:
        if rep_key not in adata.obsm:
            continue
        x = np.asarray(adata.obsm[rep_key], dtype=np.float64)
        x = StandardScaler().fit_transform(x)
        for label_key in labels:
            y = adata.obs[label_key].astype(str).values
            x_eval = x
            if label_key == truth_key and ignore_unannotated:
                y, x_eval = y[truth_mask], x[truth_mask]
            if np.unique(y).shape[0] < 2:
                continue
            try:
                sil = float(silhouette_score(x_eval, y))
            except Exception:
                sil = np.nan
            acc = np.nan
            min_class = pd.Series(y).value_counts().min()
            if min_class >= 2:
                try:
                    x_train, x_test, y_train, y_test = train_test_split(
                        x_eval,
                        y,
                        test_size=0.35,
                        random_state=42,
                        stratify=y,
                    )
                    clf = LogisticRegression(max_iter=300, class_weight="balanced")
                    clf.fit(x_train, y_train)
                    acc = float(clf.score(x_test, y_test))
                except Exception:
                    acc = np.nan

            rows.append(
                {
                    "rep": rep_key,
                    "label": label_key,
                    "silhouette": sil,
                    "holdout_accuracy": acc,
                }
            )

    if truth_key in adata.obs and pred_key in adata.obs and truth_mask.any():
        rows.append(
            {
                "rep": pred_key,
                "label": truth_key,
                "silhouette": np.nan,
                "holdout_accuracy": np.nan,
                "ari": float(adjusted_rand_score(
                    adata.obs.loc[truth_mask, truth_key].astype(str),
                    adata.obs.loc[truth_mask, pred_key].astype(str),
                )),
            }
        )

    return pd.DataFrame(rows)


def _add_scaled_pca_rep(adata, source_key: str, target_key: str, n_components: int, random_state: int = 2022):
    if source_key not in adata.obsm:
        raise KeyError(f"{source_key!r} not found in adata.obsm.")
    x = np.asarray(adata.obsm[source_key], dtype=np.float64)
    x = StandardScaler().fit_transform(x)
    n_components = int(min(n_components, x.shape[1], x.shape[0] - 1))
    if n_components < 1:
        raise ValueError("n_components must be at least 1 after shape adjustment.")
    adata.obsm[target_key] = PCA(n_components=n_components, random_state=random_state).fit_transform(x)
    adata.uns[f"{target_key}_source"] = source_key
    adata.uns[f"{target_key}_n_components"] = int(n_components)
    return adata


def main(
    result_dir=None, *, stem="human_lymph_node", cluster_num=10, ae_epoch=200,
    hgat_epoch=200, annotations_prepared=False, sim_threshold=0.25, hgat_seed=None,
    mclust_pca_components=2, mclust_model_name="EEV", require_all_clusters=False,
):
    set_seed(42)

    hvg_top = 4000
    ae_batch_size = 256
    loss_weight_rna = 1.0
    loss_weight_atac = 6.0
    atac_loss = "mse"

    hgat_batches = 6
    # Human lymph node has only three slices. Use stronger cross-slice sharing
    # than the previous conservative setting to avoid slice-specific domains.
    c_neigh_het = 0.35
    n_neigh_hom = 10
    n_neigh_het = 30
    mini_batch = False

    mclust_source_key = "HyperSMA_bc"
    mclust_rep_key = "HyperSMA_mclust"

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if result_dir is None:
        result_dir = os.path.join(root_dir, "Human_lymph_node_result")
    embedding_dir = os.path.join(result_dir, "embedding")
    os.makedirs(embedding_dir, exist_ok=True)

    merged_file = os.path.join(result_dir, f"{stem}_merged.h5ad")
    processed_file = os.path.join(result_dir, f"{stem}_processed.h5ad")

    if not os.path.exists(merged_file):
        raise FileNotFoundError(f"Prepared input not found: {merged_file}")

    adata = sc.read_h5ad(merged_file)
    adata.obs_names_make_unique()
    truth_domain_num = None
    if "final_annot" in adata.obs.columns:
        if not annotations_prepared:
            adata.obs["final_annot"] = (adata.obs["final_annot"]
                .astype(str)
                .str.lower()
                .str.replace("vessels", "vessel"))
        truth_domain_num = int(adata.obs["final_annot"].nunique(dropna=True))

    if truth_domain_num is not None:
        print(f"Truth annotation domain number: {truth_domain_num}")
    print(f"Target mclust cluster number: {cluster_num}")
    batch_order = (
        adata.obs[["batch", "slice_order"]]
        .drop_duplicates()
        .sort_values("slice_order")["batch"]
        .astype(str)
        .tolist()
    )
    print("Detected slice order:", batch_order)

    hvg_top = min(hvg_top, adata.n_vars)

    emb_align = Multi_Emb_Align(
        adata,
        batch_key="batch",
        hvg=hvg_top,
        n_hidden=128,
        n_latent=32,
        likelihood="nb",
        num_workers=0,
        result_path=result_dir,
        atac_key="ADT",
        encode_batch=False,
        decode_batch=True,
    )

    emb_align.prepare(count_key=None, lib_size="explog", normalize=True, scale=False)
    emb_align.preprocess(
        epoch_ae=ae_epoch,
        batch_size=ae_batch_size,
        loss_weight_rna=loss_weight_rna,
        loss_weight_atac=loss_weight_atac,
        atac_loss=atac_loss,
    )
    emb_align.latent()
    emb_align.batch_center_obsm(source_key="latent", target_key="latent_bc", batch_key="batch")

    graph_align = emb_align
    if hgat_seed is not None:
        # Replay the seeded, standalone HGAT stage used to tune the tonsil run.
        set_seed(hgat_seed)
        graph_input = AnnData(
            # HGAT reads the embeddings and coordinates from obsm.
            X=np.zeros((emb_align.adata.n_obs, 1), dtype=np.float32),
            obs=emb_align.adata.obs[["batch"]].copy(),
            obsm={key: emb_align.adata.obsm[key] for key in ("latent_bc", "spatial")},
        )
        graph_align = Emb_Align(
            graph_input, batch_key="batch", n_latent=emb_align.n_latent,
            device=emb_align.device, num_workers=0, result_path=result_dir, make_log=False,
        )
        graph_align.make_log = True
        graph_align.makeLog = emb_align.makeLog
        graph_align.makeLog(f"HGAT random seed: {hgat_seed}")
        print(f"HGAT random seed: {hgat_seed}")
    graph_align.prepare_hgat(
        spatial_key="spatial",
        feat_key="latent_bc",
        slice_order=batch_order,
        n_neigh_hom=n_neigh_hom,
        n_neigh_het=n_neigh_het,
        c_neigh_het=c_neigh_het,
        sim_threshold=sim_threshold,
    )

    graph_align.train_hgat(
        gamma=0.65,
        mini_batch=mini_batch,
        epoch_hgat=hgat_epoch,
        batches=hgat_batches,
        dropout_hom=0.25,
        dropout_het=0.20,
    )

    graph_output, attention = graph_align.predict_hgat(
        mini_batch=mini_batch,
        batches=hgat_batches,
    )

    attention_file = os.path.join(embedding_dir, "attention.csv")
    attention.to_csv(attention_file)

    emb_align.adata.obsm["HyperSMA"] = graph_output.obsm["HyperSMA"]
    emb_align.batch_center_obsm(source_key="HyperSMA", target_key="HyperSMA_bc", batch_key="batch")
    adata = emb_align.adata
    adata = _add_scaled_pca_rep(
        adata,
        source_key=mclust_source_key,
        target_key=mclust_rep_key,
        n_components=mclust_pca_components,
        random_state=2022,
    )

    adata = cluster_func(
        adata,
        clustering="mclust",
        use_rep=mclust_rep_key,
        cluster_num=cluster_num,
        modelNames=mclust_model_name,
        key_add="HyperSMA",
    )
    cluster_method = "mclust"

    adata.obs["Domain_mclust_global"] = adata.obs["HyperSMA"].astype(str)
    adata.obs["Domain"] = adata.obs["Domain_mclust_global"].astype(str)
    observed_cluster_num = int(adata.obs["Domain"].nunique())
    if require_all_clusters and observed_cluster_num != cluster_num:
        raise RuntimeError(
            f"The single mclust fit occupied {observed_cluster_num} of {cluster_num} requested clusters."
        )
    domain_refinement = f"none_pure_global_mclust_g{cluster_num}_{mclust_rep_key}"
    adata.uns["domain_refinement"] = domain_refinement
    adata.uns["mclust_rep_key"] = mclust_rep_key
    adata.uns["mclust_source_key"] = mclust_source_key
    adata.uns["mclust_pca_components"] = int(mclust_pca_components)
    adata.uns["mclust_model_name"] = mclust_model_name
    adata.uns["mclust_cluster_num"] = int(cluster_num)
    adata.uns["mclust_observed_cluster_num"] = observed_cluster_num
    adata.obs["domain_refinement"] = domain_refinement

    moran_rows = _compute_slice_moran(
        adata,
        domain_key="Domain",
        spatial_key="spatial",
        slice_key="batch",
        k=6,
    )
    adata.uns["metrics_moran_rows_json"] = json.dumps(moran_rows, ensure_ascii=True)
    adata.uns["cluster_method"] = cluster_method
    adata.obs["cluster_method"] = cluster_method

    diagnostics = _embedding_diagnostics(
        adata,
        rep_keys=["latent", "latent_bc", "HyperSMA", "HyperSMA_bc", "HyperSMA_mclust"],
        batch_key="batch",
        truth_key="final_annot",
        pred_key="Domain",
        ignore_unannotated=annotations_prepared,
    )
    diagnostics_file = os.path.join(embedding_dir, "embedding_diagnostics.csv")
    diagnostics.to_csv(diagnostics_file, index=False)

    sc.pp.neighbors(adata, use_rep="HyperSMA_bc")
    sc.tl.umap(adata, min_dist=0.2)

    adata.write(processed_file)

    print(f"Clustering method: {cluster_method}")
    print(f"mclust requested clusters: {cluster_num}; occupied clusters: {observed_cluster_num}")
    print(f"Domain refinement: {domain_refinement}")
    print(f"Saved attention to: {attention_file}")
    print(f"Saved embedding diagnostics to: {diagnostics_file}")
    print(f"Updated processed data: {processed_file}")


if __name__ == "__main__":
    main()
