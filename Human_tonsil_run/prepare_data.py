"""Read the six source files from the SpaMosaic human tonsil release."""

from contextlib import closing
from importlib import import_module

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


SLICES = ("slice1", "slice2", "slice3")
STEM = "human_tonsil"
ANNOTATIONS = {
    "connective & epithelial tissue": "connective & epithelial tissue",
    "connective and epithelial tissue": "connective & epithelial tissue",
    "germinal center": "germinal center",
    "lymphoid follicle": "lymphoid follicle",
    "tonsillar parenchyma": "tonsillar parenchyma",
}


def common_features(files):
    shared = None
    for path in files:
        data = ad.read_h5ad(path, backed="r")
        with closing(data.file):
            names = data.var_names.str.strip()
            if not names.is_unique or (names == "").any():
                raise ValueError(f"{path}: feature names must be nonempty and unique")
            shared = names if shared is None else shared.intersection(names, sort=False)
    if len(shared) == 0:
        raise ValueError("The three slices have no features in common for this modality")
    return shared


def prepare(input_dir, result_dir):
    rna_paths = [input_dir / name / f"s{number}_adata_rna.h5ad" for number, name in enumerate(SLICES, 1)]
    adt_paths = [input_dir / name / f"s{number}_adata_adt.h5ad" for number, name in enumerate(SLICES, 1)]
    genes = common_features(rna_paths)
    proteins = common_features(adt_paths)
    scale_adt = import_module("Human_lymph_node_run.01_prepare_data")._to_positive_features
    prepared = []
    summary = []
    for index, (name, rna_path, adt_path) in enumerate(zip(SLICES, rna_paths, adt_paths)):
        rna = ad.read_h5ad(rna_path)
        adt = ad.read_h5ad(adt_path)
        if not rna.obs_names.is_unique or not adt.obs_names.is_unique:
            raise ValueError(f"{name}: spot barcodes must be unique within each modality")
        spots = rna.obs_names.intersection(adt.obs_names, sort=False)
        if spots.empty:
            raise ValueError(f"{name}: no shared RNA and ADT spot barcodes")
        rna.var_names = rna.var_names.str.strip()
        adt.var_names = adt.var_names.str.strip()
        rna_subset = rna[spots, genes]
        adt_subset = adt[spots, proteins]
        xy = rna_subset.obsm.get("spatial")
        if xy is None:
            xy = adt_subset.obsm.get("spatial")
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (len(spots), 2) or not np.isfinite(xy).all():
            raise ValueError(f"{name}: expected two finite spatial coordinates per spot")

        counts = rna_subset.layers.get("counts", rna_subset.X).copy()
        values = counts.data if sparse.issparse(counts) else counts
        if not (np.isfinite(values).all() and (values >= 0).all() and np.allclose(values, np.rint(values), rtol=0, atol=1e-5)):
            raise ValueError(f"{name}: expected nonnegative RNA counts in layers['counts'] or X")
        adt_values = adt_subset.X.toarray() if sparse.issparse(adt_subset.X) else np.asarray(adt_subset.X)
        if not np.isfinite(adt_values).all():
            raise ValueError(f"{name}: ADT values must be finite")

        obs = pd.DataFrame(index=spots)
        obs["original_barcode"] = spots
        obs["batch"] = name
        obs["slice_order"] = index
        if "final_annot" in rna_subset.obs:
            labels = rna_subset.obs["final_annot"].astype("string").str.strip().str.casefold()
            obs["final_annot"] = pd.Categorical(labels.map(ANNOTATIONS).astype(object))
        prepared.append(ad.AnnData(
            X=counts,
            obs=obs,
            var=rna_subset.var.copy(),
            obsm={"spatial": xy, "ADT": scale_adt(adt_values)},
        ))
        summary.append({
            "slice": name,
            "rna_spots": rna.n_obs,
            "adt_spots": adt.n_obs,
            "paired_spots": len(spots),
            "annotated_spots": int(obs["final_annot"].notna().sum()) if "final_annot" in obs else 0,
            "common_rna_genes": len(genes),
            "source_adt_features": adt.n_vars,
            "common_adt_features": len(proteins),
        })

    merged = ad.concat(prepared, join="inner", merge="same", index_unique="-")
    merged.obs["batch"] = pd.Categorical(merged.obs["batch"], categories=SLICES, ordered=True)
    merged.uns["adt_feature_names"] = proteins.to_numpy(dtype=str)
    result_dir.mkdir(parents=True, exist_ok=True)
    merged_file = result_dir / f"{STEM}_merged.h5ad"
    temporary = result_dir / f"{STEM}_merged.h5ad.part"
    merged.write_h5ad(temporary, compression="lzf")
    temporary.replace(merged_file)
    table = pd.DataFrame(summary)
    table.to_csv(result_dir / "input_summary.csv", index=False)
    print(table.to_string(index=False), flush=True)
