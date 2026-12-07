# HyperSMA: Multi-section alignment of spatial multi-omics through hypergraph learning

HyperSMA is a hypergraph learning framework for geometry-preserving multi-section coordinate alignment and spatial domain identification across spatial multi-omics and spatial transcriptomics datasets.

## Method overview

- **Decoupled multimodal encoding and two-stage section-wise mean centering:** Modality-specific encoders map transcriptomic and second-modality profiles into a joint latent representation. Section-wise mean centering before graph construction removes inter-section batch offsets, and re-centering after graph aggregation eliminates graph-induced centroid drift.
- **Molecularly filtered spatial–molecular hypergraph:** Within each section, spatial neighborhoods are filtered by cosine similarity in centered latent space to form higher-order spatial hyperedges without cross-boundary oversmoothing, followed by two-level cross-section feature aggregation.
- **Geometry-preserving rigid section alignment:** Reciprocal cosine anchors in harmonized embeddings drive repeated-sampling consensus rigid initialization with inlier refitting, followed by rigid boundary iterative closest point (ICP) refinement that is accepted only when it reduces Chamfer distance without lowering held-out anchor support.

## Repository layout

| Path | Description |
| --- | --- |
| `hypersma/` | Core Python package (`emb_alignment.py`, `multi_emb_alignment.py`, `unified_alignment.py`, `consensus_alignment.py`, `boundary_alignment.py`, `embedding/`, `location/`) |
| `Human_lymph_node_run/` | Data preparation, training, alignment, and 3D export scripts for human lymph node RNA–protein sections |
| `Human_tonsil_run/` | Data fetcher (`fetch_data.py`), preparation, and full pipeline for human tonsil Visium CytAssist RNA–protein sections |
| `Mouse_Brain_run/H3K27ac_ATAC/` | Cross-assay pipeline for mouse brain RNA–ATAC and RNA–H3K27ac sections |
| `Simulation_run/` | Pipeline for the five-section simulated RNA–protein benchmark |
| `mouse_embryo_run/` | RNA-only developmental comparison pipeline across eight mouse embryo sagittal sections (E9.5–E16.5) |
| `evaluation/` | Benchmark evaluation and metric calculation scripts |
| `docs/` | Dataset layout documentation (`DATA_PREPARATION.md`) and third-party license notices (`THIRD_PARTY_NOTICES.txt`) |
| `tests/` | Unit tests for alignment and refinement logic |
| `DATASETS.csv` | Complete sample metadata and public accessions for all 21 tissue sections |
| `requirements-server.txt` | Python package dependencies |

## Installation

1. Create a Python 3.11 Conda environment with R, `mclust`, and `rpy2` installed (used for spatial domain clustering).
2. Install PyTorch matching your GPU/CUDA environment.
3. Install remaining Python dependencies:

```bash
pip install -r requirements-server.txt
```

## Public datasets

All benchmark and developmental datasets are publicly available (`DATASETS.csv` and `docs/DATA_PREPARATION.md`):

| Dataset | Modalities | Sections | Public source / accession |
| --- | --- | --- | --- |
| Human lymph node | Spatial CITE-seq (RNA + ADT) | 3 (S1–S3) | SpaMosaic v4 (`10.5281/zenodo.18946723`); GEO `GSE263617` (A1/D1) |
| Human tonsil | Visium CytAssist (RNA + ADT) | 3 (S1–S3) | SpaMosaic v1.1 (`10.5281/zenodo.12654113`, `data_imputation.zip`) |
| Mouse brain | Spatial ATAC–RNA-seq / CUT&Tag–RNA-seq | 2 (ATAC, H3K27ac) | SpatialGlue v3 (`10.5281/zenodo.10362607`); GEO `GSE205055` |
| Simulated RNA–protein | Synthetic spatial RNA + ADT | 5 (S1–S5) | 3d-OT repository (`10.5281/zenodo.15089427`) |
| Mouse embryo (E9.5–E16.5) | Stereo-seq (RNA-only) | 8 (E1S1 per stage) | STOmicsDB MOSTA (`STDS0000058`); CNGBdb `CNP0001543` |

Place downloaded files under `../data/datasets/` relative to the repository root, or set the `HYPERSMA_DATA_DIR` environment variable to point to your data directory.

## Running pipelines and tests

Run each dataset pipeline from the parent directory containing `HyperSMA/` (or inside the repository root):

```bash
# Human lymph node (RNA + protein)
python Human_lymph_node_run/run_all.py

# Human tonsil (downloads archive with MD5 check if missing, then runs pipeline)
python Human_tonsil_run/fetch_data.py
python Human_tonsil_run/run_all.py

# Mouse brain (cross-assay RNA-ATAC and RNA-H3K27ac)
python Mouse_Brain_run/H3K27ac_ATAC/run_all.py

# Simulated RNA-protein benchmark
python Simulation_run/run_all.py

# Mouse embryo (RNA-only E9.5-E16.5)
python mouse_embryo_run/run_mouse_embryo.py
```

### Programmatic rigid alignment API

Given harmonized embeddings `adata.obsm["HyperSMA_bc"]`, domain labels `adata.obs["Domain"]`, and aspect-corrected physical coordinates `adata.obsm["physical"]`:

```python
from hypersma.unified_alignment import align_anndata

run = align_anndata(adata, ["slice1", "slice2", "slice3"], physical_key="physical")
aligned_coords = adata.obsm["unified_spatial"]
```

### Unit tests

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
python -B -m unittest discover -s mouse_embryo_run -p "test_*.py" -v
```

## Precomputed outputs and Source Data

Complete model outputs across all five datasets—including per-section embeddings, spatial domain assignments, aligned coordinates, evaluation checkpoints, and checksum manifests—will be deposited in Zenodo under the reserved DOI `10.5281/zenodo.24913346` upon publication.

## Citation

If you use HyperSMA in your research, please cite:

> Lu, X., Li, B., Su, Y., Hu, J., Sun, X., Zheng, C., & Wang, H. *HyperSMA enables multi-section alignment of spatial multi-omics through hypergraph learning* (submitted).

## License

This project is released under the MIT License (see `LICENSE`). Portions of the embedding utilities and ICP routines adapt code licensed under MIT and Apache 2.0 licenses; full attributions are preserved in `docs/THIRD_PARTY_NOTICES.txt`.
