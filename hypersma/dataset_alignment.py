"""Apply the benchmark alignment to processed spots and retain export-compatible keys."""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata import AnnData

from .unified_alignment import align_anndata


def _sections(dataset, directory):
    if dataset == "Simulation":
        return [(f"Simulation{i}", directory/f"slice{i}/adata_RNA.h5ad") for i in range(1, 6)]
    if dataset == "Mouse_Brain":
        return [(name, directory/name/"adata_RNA.h5ad") for name in ("ATAC", "H3K27ac")]
    if dataset in ("Human_lymph_node", "Human_tonsil"):
        return [(f"slice{i}", directory/f"slice{i}/s{i}_adata_rna.h5ad") for i in range(1, 4)]
    raise ValueError(f"Unknown benchmark dataset: {dataset}")


def _calibrate(f, dataset, name, order):
    xy = f["obsm/spatial"][:][order].astype(float)
    aspect = np.array([np.sqrt(3)/2, 0.5])
    if dataset == "Human_tonsil":
        if name == "slice3" and "array_row" in f["obs"]:
            xy = np.column_stack((f["obs/array_row"][:], f["obs/array_col"][:]))[order]
        return xy * aspect
    if dataset == "Human_lymph_node" and name in ("slice1", "slice2"):
        grid = f["obsm/spatial_original"][:][order].astype(float)
        centered = grid - grid.mean(0)
        rotation = np.linalg.lstsq(centered, xy-xy.mean(0), rcond=None)[0]
        if not (np.allclose(centered@rotation+xy.mean(0), xy, atol=.001)
                and np.allclose(rotation.T@rotation, np.eye(2), atol=.001)):
            raise ValueError(f"{name}: unexpected orientation of the original array")
        return (centered * aspect) @ rotation + xy.mean(0)
    return xy


def align_dataset(adata, dataset, directory):
    sections = _sections(dataset, Path(directory))
    names = [name for name, _ in sections]
    batches = adata.obs["batch"].astype(str).to_numpy()
    if dataset == "Mouse_Brain":
        batches = np.array([b.removeprefix("Mouse_Brain_") for b in batches])
    if set(batches) != set(names):
        raise ValueError(f"Unexpected section IDs for {dataset}: {set(batches)}")
    ids = adata.obs.get("original_barcode", adata.obs_names).to_numpy(dtype=str)
    rows, physical = [], []
    for name, path in sections:
        positions = np.flatnonzero(batches == name)
        with h5py.File(path) as f:
            raw_ids = pd.Index(f["obs"][f["obs"].attrs["_index"]].asstr()[:])
            indices = raw_ids.get_indexer(ids[positions])
            if min(indices) < 0 or len(np.unique(indices)) != len(indices):
                raise ValueError(f"{name}: missing or duplicated spot IDs")
            order = np.argsort(indices)
            rows.extend(positions[order])
            physical.append(_calibrate(f, dataset, name, indices[order]))
    rows = np.asarray(rows)
    obs = adata.obs.iloc[rows][["Domain"]].copy()
    obs["batch"], obs["original_barcode"] = batches[rows], ids[rows]
    work = AnnData(obs=obs, obsm={"physical": np.concatenate(physical),
                                  "HyperSMA_bc": np.asarray(adata.obsm["HyperSMA_bc"])[rows]})
    result = align_anndata(work, names, physical_key="physical")
    restore = np.argsort(rows)
    adata.obsm["transform_init"] = np.concatenate([
        result["initial_coordinates"][n] for n in names])[restore]
    final = work.obsm["unified_spatial"][restore]
    for key in ("transform_fine", "aligned_spatial", "unified_spatial"):
        adata.obsm[key] = final.copy()
    start = np.concatenate([result["input_coordinates"][n] for n in names])[restore]
    for stage, key in (("init", "transform_init"), ("fine", "transform_fine")):
        adata.uns[f"alignment_rms_{stage}"] = float(np.sqrt(np.mean(np.sum((adata.obsm[key]-start)**2, axis=1))))
    # Clear fields from the previous pipeline when rerunning on an older checkpoint.
    adata.obsm.pop("alignment_input", None)
    adata.uns.pop("alignment_refinement_protocol", None)
    adata.uns["alignment_protocol"] = json.dumps(dict(
        initializer="consensus", boundary_update="gated_rigid_icp", batch_order=names,
        seed=42, output_key="transform_fine"))
    return result
