"""Robust rigid initialization and boundary ICP with held-out molecular anchors."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from .location.edge_detection import alpha_shape, calcu_lisi, select_clustered_domains


def median_nn_radius(xy):
    distances = cKDTree(xy).query(xy, k=2)[0]
    return float(np.median(distances[:, 1]))


def rigid_fit(source, target):
    if len(source) < 2:
        raise ValueError("Rigid fitting requires at least two anchors.")
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    rotation = u @ vt
    return rotation, b-a @ rotation


def mutual_pairs(a, b, neighbors=10):
    def nearest(x, y):
        return NearestNeighbors(n_neighbors=min(neighbors, len(y)), metric="cosine").fit(y).kneighbors(x, return_distance=False)
    forward, reverse = nearest(a,b), nearest(b,a)
    i = np.repeat(np.arange(len(a)), forward.shape[1])
    j = forward.ravel()
    keep = (reverse[j] == i[:, None]).any(axis=1)
    return i[keep], j[keep]


def consensus_fit(a, b, seed):
    best = np.zeros(len(a), dtype=bool)
    for i, j in np.random.default_rng(seed).integers(len(a), size=(2000, 2)):
        da, db = a[j]-a[i], b[j]-b[i]
        if np.linalg.norm(da) < 5 or abs(np.linalg.norm(da)-np.linalg.norm(db)) > 6:
            continue
        phi = np.arctan2(db[1], db[0])-np.arctan2(da[1], da[0])
        c, s = np.cos(phi), np.sin(phi)
        r = np.array([[c,s],[-s,c]])
        shift = (b[i]+b[j]-(a[i]+a[j])@r)/2
        delta = a@r+shift-b
        keep = np.einsum("ij,ij->i", delta, delta) <= 9
        if keep.sum() > best.sum():
            best = keep
    if best.sum() < 2:
        return rigid_fit(a,b)
    for _ in range(3):
        r, shift = rigid_fit(a[best], b[best])
        best = np.linalg.norm(a@r+shift-b, axis=1) <= 3
        if best.sum() < 2:
            break
    return r, shift


def boundary_indices(x, labels, domains):
    indices = set()
    groups = [np.arange(len(x))] + [np.flatnonzero(labels==d) for d in domains]
    for group in groups:
        if len(group) < 4 or np.linalg.matrix_rank(x[group]-x[group].mean(0)) < 2:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            edge = alpha_shape(x[group], 12/np.sqrt(2))[0]
        indices.update(group[edge])
    return np.array(sorted(indices), dtype=int)


def boundary_proposal(x, y, dx, dy):
    selected = []
    if dx is not None and dy is not None:
        views = [SimpleNamespace(obs=pd.DataFrame({"domain":d}), obsm={"xy":p}) for p,d in [(x,dx),(y,dy)]]
        selected = select_clustered_domains(*[calcu_lisi(v,"domain","xy") for v in views], "domain")
    left, right = boundary_indices(x, dx, selected), boundary_indices(y, dy, selected)
    if min(len(left),len(right)) < 2:
        return y.copy()
    fixed = x[left]
    tree = cKDTree(fixed)
    trial = y.copy()
    previous = np.inf
    for _ in range(160):
        dist, idx = tree.query(trial[right])
        r, shift = rigid_fit(trial[right], fixed[idx])
        trial = trial@r+shift
        err = dist.mean()
        if abs(previous-err) < 1e-10:
            break
        previous = err
    return trial


def chamfer(a, b):
    return (cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
