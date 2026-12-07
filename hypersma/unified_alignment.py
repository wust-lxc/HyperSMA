"""Align adjacent sections using one molecularly guided coordinate pipeline."""
import numpy as np

from .boundary_alignment import align_consensus
from .consensus_alignment import median_nn_radius


def align_anndata(adata, section_order, *, physical_key, batch_key="batch",
                  embedding_key="HyperSMA_bc", domain_key="Domain", key_added="unified_spatial",
                  section_spacings=None):
    """Align sections by robust rigid initialization and gated boundary ICP."""
    names = list(section_order)
    batches = adata.obs[batch_key].to_numpy()
    if len(names) < 2 or len(set(names)) != len(names) or set(names) != set(batches):
        raise ValueError("Supply each observed section once, in alignment order")
    if key_added in adata.obsm:
        raise ValueError(f"Output key already exists: {key_added}")
    masks = [batches == name for name in names]
    points, embeddings, domains = [], [], []
    for name, mask in zip(names, masks):
        xy = np.asarray(adata.obsm[physical_key])[mask].astype(float)
        if xy.shape != (mask.sum(), 2) or not np.isfinite(xy).all():
            raise ValueError("Expected finite 2D physical coordinates")
        spacing = median_nn_radius(xy) if section_spacings is None else section_spacings[name]
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Invalid physical spot spacing")
        points.append(xy / spacing)
        embeddings.append(np.asarray(adata.obsm[embedding_key])[mask].astype(float))
        domains.append(None if domain_key is None else adata.obs.loc[mask, domain_key].astype(str).to_numpy())
    initial = []
    boundary, decisions = align_consensus(points, embeddings, domains,
        initial_coordinates=initial)
    result = np.empty((adata.n_obs, 2), dtype=float)
    for mask, coordinates in zip(masks, boundary):
        result[mask] = coordinates
    adata.obsm[key_added] = result
    return dict(initialization=decisions,
                initial_coordinates=dict(zip(names, initial)),
                boundary_coordinates=dict(zip(names, boundary)),
                input_coordinates=dict(zip(names, points)))
