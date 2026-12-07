"""Recompute the adopted four-dataset comparison from coordinates and fixed spot IDs."""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from benchmark.scripts.evaluation.alignment import section_benchmark as c

RESULT = c.OUT / "四数据集_固定稳健起点"


def manuscript_scores(means):
    dataset_metric = {"Human_lymph_node": "Macro-F1", "Human_tonsil": "Macro-F1",
                     "Mouse_Brain": "Contour HD95", "Simulation": "PAA"}
    tables = []
    for dataset, specific in dataset_metric.items():
        values = means.xs(dataset, level="dataset").loc[
            list(c.METHODS), ["Region ARI", "Region AMI", "Chamfer Distance", "RNA PCC", specific]]
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"Missing or nonfinite manuscript metric for {dataset}")
        ranks = values.apply(lambda col: col.rank(method="average",
                             ascending=col.name in ("Chamfer Distance", "Contour HD95")))
        scores = (len(values) - ranks).sum(axis=1) / ((len(values) - 1) * len(ranks.columns))
        table = values.rename(columns={specific: "Dataset-specific value"}).copy()
        table.insert(0, "dataset", dataset)
        table.insert(5, "Dataset-specific metric", specific)
        table["Aggregate rank score"] = scores
        table["Rank"] = scores.rank(ascending=False, method="min").astype(int)
        tables.append(table.sort_values("Rank", kind="stable").reset_index())
    return pd.concat(tables, ignore_index=True)


def evaluate(spec, sections):
    folder = RESULT / spec.key
    with np.load(folder / "coordinates.npz") as f:
        coords = {name: f[name] for name in spec.names}
        for name in spec.names:
            np.testing.assert_array_equal(sections[name].barcodes, f[name + "_id"])
    rows = []
    for a, b in zip(spec.names, spec.names[1:]):
        s, t = sections[a], sections[b]
        pair = a + "_to_" + b
        sx, tx = coords[a], coords[b]
        if spec.key == "Human_tonsil":
            basis = np.linalg.lstsq(np.c_[tx, np.ones(len(tx))], t.original_xy, rcond=None)[0]
            sx, tx = np.c_[sx, np.ones(len(sx))] @ basis, t.original_xy
        xy = {"HyperSMA": (sx, tx)}
        xy.update({m: c.baseline_coordinates(spec, m, pair, s, t) for m in c.METHODS[1:]})
        with np.load(folder / "evaluation_barcodes.npz") as f:
            common = s.barcodes.isin(f[pair + "_region"])
            rna = s.barcodes.isin(f[pair + "_rna"])
            np.testing.assert_array_equal(s.barcodes[common], f[pair + "_region"])
            np.testing.assert_array_equal(s.barcodes[rna], f[pair + "_rna"])
        values = {}
        for m,(src,tgt) in xy.items():
            d,e,idx,spacing=c.nearest_distances(src,tgt)
            pred=t.labels[idx];pcc=c.pcc_per_spot(s,t,idx)
            if np.isin(pred[common], c.MISSING).any() or not np.isfinite(pcc[rna]).all():
                raise ValueError(f'Invalid benchmark spot for {m}: {pair}')
            dice,hd=c.footprint_metrics(src,tgt,t.original_xy,spacing)
            row={"dataset":spec.key,"pair":pair,"method":m,"Chamfer Distance":(d.mean()+e.mean())/(2*spacing),
                 "Tissue Dice":dice,"Contour HD95":hd,"Geometric F-score":c.coverage_fscore(d,e,spacing)}
            if spec.key=="Simulation": row.update(c.true_pair_metrics(src,tgt,s,t,idx,spacing))
            values[m]=(pred,pcc,row)
        for pred,pcc,row in values.values():
            truth=s.labels[common];y=pred[common]
            row.update({"Region ARI":adjusted_rand_score(truth,y),"Region AMI":adjusted_mutual_info_score(truth,y),
                        "RNA PCC":pcc[rna].mean(),"n_region":int(common.sum()),"n_RNA":int(rna.sum())})
            if spec.key!="Mouse_Brain":row.update(c.label_metrics(truth,y))
            rows.append(row)
    return rows


def main():
    rows = []
    for spec in c.datasets():
        sections, _ = c.load_sections(spec)
        rows.extend(evaluate(spec, sections))
    frame = pd.DataFrame(rows)
    assert len(frame) == 45 and not frame.duplicated(["dataset", "pair", "method"]).any()
    for filename, subset in (("五种算法_", frame), ("", frame.loc[frame.method.eq("HyperSMA")])):
        subset.to_csv(RESULT / (filename + "逐对指标.csv"), index=False, encoding="utf-8-sig")
        means = subset.groupby(["dataset", "method"], sort=False)[list(c.METRICS)].mean()
        means.to_csv(RESULT / (filename + "指标汇总.csv" if filename else "数据集指标汇总.csv"), encoding="utf-8-sig")
        if filename:
            manuscript_scores(means).to_csv(RESULT / "正文五指标_综合排名.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
