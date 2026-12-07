"""The adopted rule preserves clustering and never reapplies its own warp."""

from pathlib import Path
import sys
import unittest

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hypersma.unified_alignment import align_anndata


class FinalAlignmentTests(unittest.TestCase):
    def fixture(self):
        x, y = np.meshgrid(np.arange(12.), np.arange(12.))
        xy = np.column_stack([x.ravel(), y.ravel()])
        embedding = np.random.default_rng(42).normal(size=(len(xy), 8))
        data = ad.AnnData(X=np.ones((2*len(xy), 2)), obs=pd.DataFrame({
            "batch": ["a"]*len(xy)+["b"]*len(xy), "Domain": ["D1"]*(2*len(xy)),
            "truth": ["region"]*(2*len(xy))}, index=[f"spot{i}" for i in range(2*len(xy))]))
        data.obsm["transform_fine"] = np.vstack([xy, xy])
        data.obsm["HyperSMA_bc"] = np.vstack([embedding, embedding])
        return data

    def test_boundary_stage_is_the_final_output(self):
        data = self.fixture()
        order = ["a", "b"]
        run = align_anndata(data, order, physical_key="transform_fine", domain_key=None)
        boundary = np.concatenate([run["boundary_coordinates"][name] for name in order])
        np.testing.assert_array_equal(data.obsm["unified_spatial"], boundary)
        self.assertNotIn("refinement", run)

    def test_frozen_labels_embeddings_expression_and_input(self):
        data = self.fixture()
        original = data.copy()
        align_anndata(data, ["a", "b"], physical_key="transform_fine", domain_key=None)
        pd.testing.assert_frame_equal(original.obs, data.obs)
        for key in original.obsm:
            np.testing.assert_array_equal(original.obsm[key], data.obsm[key])
        np.testing.assert_array_equal(original.X, data.X)
        self.assertTrue(np.isfinite(data.obsm["unified_spatial"]).all())

    def test_repeated_alignment_preserves_first_output(self):
        data = self.fixture()
        align_anndata(data, ["a", "b"], physical_key="transform_fine", domain_key=None)
        first_output = data.obsm["unified_spatial"].copy()
        with self.assertRaisesRegex(ValueError, "Output key already exists: unified_spatial"):
            align_anndata(data, ["a", "b"], physical_key="transform_fine", domain_key=None)
        np.testing.assert_array_equal(data.obsm["unified_spatial"], first_output)

    def test_all_three_run_entries_use_same_finalizer(self):
        for relative in ("Human_lymph_node_run", "Simulation_run", "Mouse_Brain_run/H3K27ac_ATAC"):
            source = (ROOT / relative / "04_location_alignment.py").read_text(encoding="utf-8")
            self.assertIn("align_dataset(adata,", source)
            self.assertNotIn("Loc_Align(", source)


if __name__ == "__main__":
    unittest.main()
