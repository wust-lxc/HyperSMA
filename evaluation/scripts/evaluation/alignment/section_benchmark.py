"""Read saved section benchmarks and evaluate coordinates in a common target convention."""
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import binary_fill_holes, binary_erosion
from scipy.spatial import cKDTree, distance
from sklearn.metrics import f1_score, recall_score
from benchmark.scripts.common.h5_annotations import read_metadata, read_vector
ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/datasets"
RESULTS = ROOT / "data/results/paper_experiments"
PAPER_EVAL = ROOT / "data/evaluation/fair_benchmark"
OUT = ROOT / "output"
METHODS = ("HyperSMA", "3d-OT", "SLAT", "PASTE", "SANTO")
METRICS = ("Chamfer Distance", "RNA PCC", "Region ARI", "Region AMI")
MISSING = ("", "na", "n/a", "nan", "none", "null", "unknown")


@dataclass(frozen=True)
class Dataset:
    key: str
    display: str
    names: tuple[str, ...]
    raw_files: tuple[Path, ...]
    label_field: str
    aligned_file: Path


def datasets():
    yield Dataset("Human_lymph_node", "人淋巴结", ("slice1", "slice2", "slice3"),
                  tuple(RAW / f"Human_lymph_node/slice{i}/s{i}_adata_rna.h5ad" for i in range(1, 4)),
                  "final_annot", RESULTS / "Human_lymph_node_result/adata.h5ad")
    yield Dataset("Mouse_Brain", "小鼠脑", ("Mouse_Brain_ATAC", "Mouse_Brain_H3K27ac"),
                  (RAW / "Mouse_Brain/ATAC/adata_RNA.h5ad", RAW / "Mouse_Brain/H3K27ac/adata_RNA.h5ad"),
                  "truth", RESULTS / "Mouse_brain_result/H3K27ac_ATAC/adata.h5ad")
    yield Dataset("Simulation", "模拟数据", tuple(f"Simulation{i}" for i in range(1, 6)),
                  tuple(RAW / f"Simulation/slice{i}/adata_RNA.h5ad" for i in range(1, 6)),
                  "truth", RESULTS / "Simulation_result/adata.h5ad")
    tonsil = RAW / "Human_tonsil"
    yield Dataset("Human_tonsil", "人扁桃体", ("slice1", "slice2", "slice3"),
                  tuple(tonsil / f"slice{i}/s{i}_adata_rna.h5ad" for i in range(1, 4)),
                  "final_annot", RESULTS / "Human_tonsil_result/adata.h5ad")


@dataclass
class Section:
    barcodes: pd.Index
    original_xy: np.ndarray
    labels: np.ndarray
    observed: sparse.csr_matrix
    sums: np.ndarray
    squared_sums: np.ndarray


def var_names(path):
    with h5py.File(path, "r") as f:
        return pd.Index(read_vector(f["var"][f["var"].attrs["_index"]]), dtype=str)


def read_rna_x(path, selected_rows, selected_columns):
    with h5py.File(path, "r") as f:
        x = f["X"]
        if isinstance(x, h5py.Dataset):
            counts = sparse.csr_matrix(x[:][np.ix_(selected_rows, selected_columns)], dtype=np.float64)
        else:
            shape = tuple(x.attrs["shape"])
            matrix_type = {"csr_matrix": sparse.csr_matrix, "csc_matrix": sparse.csc_matrix}[x.attrs["encoding-type"]]
            matrix = matrix_type((x["data"][:], x["indices"][:], x["indptr"][:]), shape=shape)
            counts = matrix[selected_rows][:, selected_columns].tocsr().astype(np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError(f"Expected observed nonnegative RNA counts in {path}")
    total = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
    normalized = (sparse.diags(scale) @ counts).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized


def load_sections(spec):
    per_section = [var_names(path) for path in spec.raw_files]
    if not all(names.is_unique for names in per_section):
        raise ValueError(f"Duplicate gene names: {spec.key}")
    common = per_section[0]
    for names in per_section[1:]:
        common = common.intersection(names, sort=False)
    if common.empty:
        raise ValueError(f"No common genes: {spec.key}")
    sections = {}
    for name, path, genes in zip(spec.names, spec.raw_files, per_section, strict=True):
        metadata, arrays = read_metadata(path, (spec.label_field,), ("spatial",))
        ids = pd.Index(metadata.index, dtype=str)
        if not ids.is_unique:
            raise ValueError(f"Duplicate raw barcodes: {spec.key}/{name}")
        rows = np.arange(len(ids))
        if spec.key == "Human_tonsil":
            adt, _ = read_metadata(path.with_name(path.name.replace("_rna.h5ad", "_adt.h5ad")))
            paired = ids.intersection(pd.Index(adt.index, dtype=str), sort=False)
            rows = ids.get_indexer(paired)
            ids = paired
        labels = metadata[spec.label_field].iloc[rows].astype("string").fillna("").str.strip().str.lower()
        labels = labels.replace({"medulla vessels": "medulla vessel", "connective and epithelial tissue": "connective & epithelial tissue"})
        expression = read_rna_x(path, rows, genes.get_indexer(common))
        sections[name] = Section(ids, arrays["spatial"][rows], labels.to_numpy(dtype=str), expression,
                                 np.asarray(expression.sum(axis=1)).ravel(),
                                 np.asarray(expression.multiply(expression).sum(axis=1)).ravel())
    return sections, len(common)


def hypersma_coordinates(spec, sections):
    with h5py.File(spec.aligned_file, "r") as file:
        has_original_barcodes = "original_barcode" in file["obs"]
    fields = ("batch", "original_barcode") if has_original_barcodes else ("batch",)
    table, arrays = read_metadata(spec.aligned_file, fields, ("transform_fine",))
    by_section = {}
    for name, section in sections.items():
        mask = table["batch"].eq(name.removeprefix("Mouse_Brain_")).to_numpy()
        barcodes = table.loc[mask, "original_barcode"] if has_original_barcodes else table.index[mask]
        existing = pd.Index(barcodes, dtype=str)
        if not existing.is_unique:
            raise ValueError(f"Duplicate exported HyperSMA barcodes: {spec.key}/{name}")
        indexer = existing.get_indexer(section.barcodes)
        if (indexer < 0).any():
            raise ValueError(f"HyperSMA coordinate export lacks spots: {spec.key}/{name}")
        by_section[name] = arrays["transform_fine"][mask][indexer]
    return by_section


def baseline_coordinates(spec, method, pair, source, target):
    path = ROOT / f"data/results/alignment/{spec.key}/{method}/pair_checkpoints/{pair}.npz"
    with np.load(path, allow_pickle=False) as saved:
        if "source_barcodes" in saved.files:
            for key, section in (("source", source), ("target", target)):
                if not pd.Index(saved[f"{key}_barcodes"], dtype=str).equals(section.barcodes):
                    raise ValueError(f"Checkpoint {key} barcodes mismatch: {path}")
        return np.asarray(saved["aligned_source"], dtype=np.float64), target.original_xy


def pcc_per_spot(source, target, matches):
    n_genes = source.observed.shape[1]
    values = np.empty(len(matches))
    for start in range(0, len(matches), 512):
        stop = min(start + 512, len(matches))
        rows = matches[start:stop]
        x, y = source.observed[start:stop], target.observed[rows]
        sx, sy = source.sums[start:stop], target.sums[rows]
        cross = np.asarray(x.multiply(y).sum(axis=1)).ravel()
        var_x = source.squared_sums[start:stop] - sx * sx / n_genes
        var_y = target.squared_sums[rows] - sy * sy / n_genes
        denominator = np.sqrt(np.maximum(var_x, 0) * np.maximum(var_y, 0))
        values[start:stop] = np.divide(cross - sx * sy / n_genes, denominator,
                                       out=np.full(stop - start, np.nan), where=denominator > 0)
    return values

GEOMETRY = ("Tissue Dice", "Geometric F-score", "Contour HD95")
LABEL_TRANSFER = ("CI", "Macro-F1", "Balanced Accuracy")
TRUE_PAIRS = ("PAA", "FOSCTTM", "SMR")
METRICS = (*METRICS, *GEOMETRY, *LABEL_TRANSFER, *TRUE_PAIRS)
THRESHOLD = 1.0
GRID_STEP = 0.125
SPOT_RADIUS = 0.75
EPS = 1.0e-10


def nearest_distances(source_xy, target_xy):
    target_tree = cKDTree(target_xy)
    forward, nearest = target_tree.query(source_xy)
    reverse = cKDTree(source_xy).query(target_xy)[0]
    spacing = float(np.median(target_tree.query(target_xy, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Target has invalid median spot spacing")
    return forward, reverse, nearest, spacing


def coverage_fscore(forward, reverse, spacing):
    a = np.mean(forward / spacing <= THRESHOLD + EPS)
    b = np.mean(reverse / spacing <= THRESHOLD + EPS)
    return float(2 * a * b / (a + b)) if a + b else 0.0


def footprint_metrics(source, target, original_target, spacing):
    # Standardize the common display orientation using the corresponding target IDs.
    target_center = target.mean(axis=0)
    target_zero = target - target_center
    reference_zero = original_target - original_target.mean(axis=0)
    if target_zero.shape != reference_zero.shape:
        raise ValueError("Target IDs and coordinates must correspond across frames")
    u, _, vt = np.linalg.svd(target_zero.T @ reference_zero)
    rotation = u @ vt
    source_units = ((source - target_center) @ rotation) / spacing
    target_units = (target_zero @ rotation) / spacing

    pair = np.concatenate((source_units, target_units))
    grid_min = np.floor((pair.min(axis=0) - SPOT_RADIUS) / GRID_STEP).astype(int) - 1
    grid_max = np.ceil((pair.max(axis=0) + SPOT_RADIUS) / GRID_STEP).astype(int) + 1
    x, y = np.meshgrid(np.arange(grid_min[0], grid_max[0] + 1), np.arange(grid_min[1], grid_max[1] + 1))
    grid = np.column_stack((x.ravel(), y.ravel())) * GRID_STEP
    masks = []
    for points in (source_units, target_units):
        d, _ = cKDTree(points).query(grid, distance_upper_bound=SPOT_RADIUS + EPS)
        mask = np.isfinite(d).reshape(x.shape)
        if not mask.any():
            raise ValueError("No rasterized tissue footprint")
        masks.append(mask)
    m, n = masks
    dice = 2.0 * np.count_nonzero(m & n) / (np.count_nonzero(m) + np.count_nonzero(n))

    edges = []
    for mask in masks:
        filled = binary_fill_holes(mask)
        outer = filled & ~binary_erosion(filled)
        edges.append(np.column_stack(np.nonzero(outer)) * GRID_STEP)
    ab = cKDTree(edges[1]).query(edges[0])[0]
    ba = cKDTree(edges[0]).query(edges[1])[0]
    hd95 = max(np.quantile(ab, 0.95), np.quantile(ba, 0.95))
    return float(dice), float(hd95)


def label_metrics(truth, predicted):
    if not truth.size:
        raise ValueError("No valid labels for label transfer")
    true_classes = np.unique(truth)
    all_classes = np.union1d(true_classes, predicted)
    return {
        "CI": float(np.mean(truth == predicted)),
        "Macro-F1": float(f1_score(truth, predicted, labels=all_classes, average="macro", zero_division=0)),
        "Balanced Accuracy": float(recall_score(truth, predicted, labels=true_classes, average="macro", zero_division=0)),
    }


def true_pair_metrics(source_xy, target_xy, source, target, nearest, spacing):
    true_target = target.barcodes.get_indexer(source.barcodes)
    known = true_target >= 0
    if not known.any() or len(target_xy) < 2:
        raise ValueError("No true paired spots for simulation metrics")
    src, truth = source_xy[known], true_target[known]
    errors = np.linalg.norm(src - target_xy[truth], axis=1)
    foscttm = []
    # For each known pair, count the other targets that are strictly closer.
    for start in range(0, len(src), 512):
        stop = min(start + 512, len(src))
        pairwise = distance.cdist(src[start:stop], target_xy)
        expected = pairwise[np.arange(stop - start), truth[start:stop]]
        foscttm.extend(np.sum(pairwise < expected[:, None], axis=1) / (len(target_xy) - 1))
    return {
        "PAA": float(np.mean(nearest[known] == truth)),
        "FOSCTTM": float(np.mean(foscttm)),
        "SMR": float(np.mean(errors <= spacing)),
        "n_truth_pairs": int(known.sum()),
    }
