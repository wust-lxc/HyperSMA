"""Apply the fixed alignment to frozen embryo embeddings, using outline-only landmarks."""
from pathlib import Path
import json
import os
import shutil
import sys
import anndata as ad
import h5py
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from hypersma.unified_alignment import align_anndata
from hypersma.consensus_alignment import median_nn_radius


def align_landmarks(data, stages):
    stage_ids = data.obs.stage.astype(str).to_numpy()
    raw = np.asarray(data.obsm["spatial"], dtype=float)
    informative = data.obs.model_informative.to_numpy(dtype=bool)
    selected = []
    for ordinal, stage in enumerate(stages):
        pool = np.flatnonzero((stage_ids == stage) & informative)
        selected.extend(np.random.default_rng(42 + ordinal).choice(pool, min(2000, len(pool)), replace=False))
    indices = np.sort(selected)
    sample = data[indices].copy()
    print(f"Running {len(stages)} stages with {len(indices)} landmarks", flush=True)
    full_spacing = {stage: float(median_nn_radius(raw[stage_ids == stage])) for stage in stages}
    diagnostics = align_anndata(sample, stages, physical_key="spatial", batch_key="stage",
                                embedding_key="latent_bc", domain_key=None, section_spacings=full_spacing)
    return indices, sample, diagnostics


def propagate_landmark_alignment(data, indices, sample, stages):
    """Apply the coordinate map already determined by landmark alignment to all spots."""
    raw = np.asarray(data.obsm["spatial"], dtype=float)
    stage_ids = data.obs.stage.astype(str).to_numpy()
    aligned = np.empty_like(raw)
    transforms = {}
    for stage in stages:
        mask = stage_ids == stage
        subset = mask[indices]
        x = raw[indices[subset]]
        design = np.column_stack((x, np.ones(len(x))))
        y = sample.obsm["unified_spatial"][subset]
        matrix, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        error = float(np.linalg.norm(design @ matrix - y, axis=1).max())
        if rank != 3 or not error < 1e-5 or abs(np.linalg.det(matrix[:2])) <= 1e-12:
            raise ValueError(f"{stage}: cannot reproduce the landmark coordinates (error {error})")
        aligned[mask] = raw[mask] @ matrix[:2] + matrix[2]
        transforms[stage] = dict(matrix=matrix.tolist(), landmark_error=error,
                                 n_spots=int(mask.sum()), n_landmarks=int(subset.sum()),
                                 landmark_spacing=median_nn_radius(x), input_spacing=median_nn_radius(raw[mask]))
    return aligned, transforms


def main():
    project = PACKAGE.parent
    result = project / "data/results/paper_experiments/mouse_embryo_result"
    source = result / "embeddings.h5ad"
    out = result / "fixed_alignment"
    out.mkdir(exist_ok=True, parents=True)
    data = ad.read_h5ad(source)
    stages = [f"E{age}.5" for age in range(9, 17)]
    indices, sample, diagnostics = align_landmarks(data, stages)
    aligned, transforms = propagate_landmark_alignment(data, indices, sample, stages)
    assert len(diagnostics["initialization"]) == 7 and np.isfinite(aligned).all()
    data.obsm["unified_spatial"] = aligned
    data.obsm["aligned_spatial"] = aligned
    data.obsm["rec_3d_time"] = np.column_stack((aligned, data.obs.stage_numeric))
    data.obs["alignment_landmark"] = False
    data.obs.loc[sample.obs_names, "alignment_landmark"] = True
    records = [dict(source=a, target=b, **row) for a,b,row in
               zip(stages[:-1], stages[1:], diagnostics["initialization"])]
    report = dict(source=str(source), embedding="latent_bc", boundary="outline_only", seed=42,
                  transforms=transforms, initializations=records)
    def serialize(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))
    report_text = json.dumps(report, indent=2, default=serialize)
    dest = out / "aligned_embryo.h5ad"
    tmp = out / "aligned_embryo.tmp.h5ad"
    shutil.copyfile(source, tmp)
    with h5py.File(tmp, "r+") as store:
        for key in ("unified_spatial", "aligned_spatial", "rec_3d_time"):
            dataset = store["obsm"].create_dataset(key, data=data.obsm[key], compression="gzip")
            dataset.attrs.update({"encoding-type":"array", "encoding-version":"0.2.0"})
        obs = store["obs"]
        flag = obs.create_dataset("alignment_landmark", data=data.obs.alignment_landmark.to_numpy(), compression="gzip")
        flag.attrs.update({"encoding-type":"array", "encoding-version":"0.2.0"})
        obs.attrs["column-order"] = [*obs.attrs["column-order"], "alignment_landmark"]
    check = ad.read_h5ad(tmp, backed="r")
    try:
        assert check.obs_names.equals(data.obs_names) and np.array_equal(check.obsm["aligned_spatial"], aligned)
    finally:
        check.file.close()
    os.replace(tmp, dest)
    (out/"diagnostics.json").write_text(report_text, encoding="utf8")
    pd.DataFrame(records).to_csv(out/"adjacent_pairs.csv",index=False)
    print(dest, aligned.shape, flush=True)


if __name__ == "__main__":
    main()
