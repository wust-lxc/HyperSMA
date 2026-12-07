"""Focused invariants for the new label-independent downstream workflow."""

import inspect
import unittest

import anndata as ad
import numpy as np
import pandas as pd

import run_mouse_embryo as flow


class CorrespondenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.xy = np.column_stack([np.arange(30), np.zeros(30)]).astype(float)
        self.z = rng.normal(size=(30, 32)).astype(np.float32)
        self.neighbors = np.tile(np.arange(30)[:, None], (1, 10))
        self.distances = np.zeros((30, 10))

    def test_mass_and_unmatched_conservation(self):
        r, c, w, _, _, mass = flow.match_arrays(self.z, self.z, self.xy, self.xy,
            self.neighbors, self.neighbors, self.distances, .1)
        assigned = np.bincount(r, weights=w, minlength=len(self.z))
        np.testing.assert_allclose(assigned + 1 - mass, np.ones(len(self.z)), atol=1e-8)
        self.assertTrue((w >= 0).all())
        self.assertTrue((mass <= 1).all())
        self.assertTrue((r == c).all())

    def test_spatially_unrelated_spots_remain_unmatched(self):
        r, c, w, _, _, mass = flow.match_arrays(self.z, self.z, self.xy, self.xy + 1000,
            self.neighbors, self.neighbors, self.distances, .1)
        self.assertEqual(len(r), 0)
        np.testing.assert_array_equal(mass, np.zeros(len(self.z)))

    def test_nonmutual_neighbors_rejected(self):
        reverse = np.zeros_like(self.neighbors)
        r, *_ = flow.match_arrays(self.z, self.z, self.xy, self.xy,
            self.neighbors, reverse, self.distances, .1)
        self.assertTrue((r == 0).all())

    def test_matching_accepts_no_annotation_argument(self):
        params = inspect.signature(flow.match_arrays).parameters
        self.assertFalse(any(x in params for x in ("annotation", "Domain", "tissue")))

    def test_landmark_alignment_propagates_to_all_spots(self):
        xy = np.random.default_rng(42).normal(size=(40, 2))
        target = xy @ np.array([[0., -1.], [1., 0.]]) + [12, -4]
        data = ad.AnnData(obs=pd.DataFrame({"stage": ["E9.5"] * len(xy)},
                                          index=[str(i) for i in range(len(xy))]))
        data.obsm["spatial"] = xy
        indices = np.arange(0, len(xy), 2)
        sample = data[indices].copy()
        sample.obsm["unified_spatial"] = target[indices]
        aligned, transforms = flow.propagate_landmark_alignment(data, indices, sample, ["E9.5"])
        np.testing.assert_allclose(aligned, target, atol=1e-8)
        self.assertEqual(transforms["E9.5"]["n_landmarks"], len(indices))

    def test_excluded_markers_not_used(self):
        path = flow.OUT / "inputs/training_genes.csv"
        if path.exists():
            self.assertFalse(set(pd.read_csv(path).gene).intersection(flow.CONFIG["excluded_marker_genes"]))


if __name__ == "__main__":
    unittest.main()
