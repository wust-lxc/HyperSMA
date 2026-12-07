# Human tonsil RNA–ADT run

This entry point uses the three 10x Genomics Visium CytAssist sections in
[SMART Fig. 6a](https://pmc.ncbi.nlm.nih.gov/articles/PMC13031631/#Fig6).
The source is [SpaMosaic Zenodo 12654113](https://zenodo.org/records/12654113),
file `data_imputation.zip`. The data fetcher verifies the archive against the
published MD5 and extracts the six original H5AD files.

From the directory containing `HyperSMA/`, create the Python 3.11 environment
with R, `mclust` and `rpy2`. Install PyTorch for the GPU and then install the
remaining packages from `requirements-server.txt`.

```bash
python HyperSMA/Human_tonsil_run/fetch_data.py
python HyperSMA/Human_tonsil_run/run_all.py
```

To use an existing source archive, pass
`--archive /path/to/data_imputation.zip` to `fetch_data.py`.
The fetcher writes to `data/datasets/Human_tonsil` alongside the
`HyperSMA/` code directory. If the six files are already there, run the
pipeline directly. For a separate dataset location, pass `--output` to the
fetcher and use the same path as `--input-dir` for the pipeline.

The preparation stage matches RNA and ADT rows by spot barcode and orders
common genes and proteins by feature name. It retains H&E annotations for
evaluation and writes the actual counts to `input_summary.csv`.
The training and geometric alignment stages reuse the RNA–ADT workflow.
Human tonsil uses a within-slice HGAT similarity threshold of `0.90` and
sets seed `42` before constructing the standalone HGAT stage. Clustering
uses 14 principal components of standardized `HyperSMA_bc`. The pipeline
fits mclust once with `G=6`, model
`EEE`, and seed `2022`, and requires six occupied clusters. The sections are
processed in the published numbering order. The 3D z coordinates are ordinal
display indices.

Alignment reads the original RNA section coordinates, corrects the array aspect
ratio and measures distances in units of each section's median spot spacing.
A robust consensus fit initializes each adjacent pair using molecular anchors
from `HyperSMA_bc`. A boundary ICP update is accepted when it lowers Chamfer
distance and maintains support from held-out anchors. The retained pairwise
transforms are composed in the first section's frame. When running `--stage align` separately with a custom data
directory, pass the same `--input-dir` used for preparation.

Outputs default to `HyperSMA/Human_tonsil_result/`. After training, `adata.h5ad`
contains `HyperSMA_bc`, `transform_init`, `transform_fine`
and `aligned_spatial`. The script writes metrics to `metrics_summary.csv`.
Use `--stage prepare`, `--stage embed`, `--stage order`, `--stage align`, and
`--stage export` to run the stages individually in that order. Use `--output-dir` to
keep separate runs in separate directories.
