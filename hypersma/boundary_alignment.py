"""Fixed molecular consensus initialization and conditional boundary alignment."""
import numpy as np
from .consensus_alignment import boundary_proposal, chamfer, consensus_fit, mutual_pairs, rigid_fit


def align_consensus(points, embeddings, domains, *, seed=42, initial_coordinates=None):
    output = [points[0].copy()]
    if initial_coordinates is not None:
        initial_coordinates.append(points[0].copy())
    decisions = []
    for k,(x,y) in enumerate(zip(points,points[1:])):
        i,j = mutual_pairs(embeddings[k],embeddings[k+1])
        order = np.random.default_rng(seed).permutation(len(x))
        split = np.zeros(len(x),dtype=np.int8)
        fifth = len(x)//5
        split[order[:fifth//2]] = 1
        split[order[fifth//2:fifth]] = 2
        train, gate = split[i] == 0, split[i] == 2
        if train.sum() < 2 or not gate.any():
            raise ValueError("Insufficient training or ICP validation anchors")
        rotation, shift = consensus_fit(x[i[train]], y[j[train]], seed)
        start = (y-shift) @ rotation.T
        proposal = boundary_proposal(x,start,domains[k],domains[k+1])
        def heldout_support(coords):
            return float(np.mean(np.linalg.norm(x[i[gate]]-coords[j[gate]],axis=1)<=3))
        before, after = heldout_support(start), heldout_support(proposal)
        cb, ca = chamfer(x,start), chamfer(x,proposal)
        accept = bool(after+1e-12>=before and ca<cb-1e-10)
        chosen = proposal if accept else start
        # Compose this pair in the first section's coordinate frame.
        rr,_ = rigid_fit(x,output[-1])
        scale = np.linalg.norm(output[-1]-output[-1].mean(0))/np.linalg.norm(x-x.mean(0))
        if initial_coordinates is not None:
            initial_coordinates.append((start-x.mean(0))@rr*scale+output[-1].mean(0))
        output.append((chosen-x.mean(0))@rr*scale+output[-1].mean(0))
        decisions.append(dict(initializer="consensus",
                              train_sources=int(np.unique(i[train]).size),
                              icp_validation_sources=int(np.unique(i[gate]).size),support_before=before,support_after=after,
                              chamfer_before=cb,chamfer_after=ca,icp_accepted=accept))
    return output,decisions
