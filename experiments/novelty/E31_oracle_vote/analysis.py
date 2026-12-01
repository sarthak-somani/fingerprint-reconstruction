"""E31 results: choose the vote on val, then bootstrap it on v3 test.

Usage (FPR_DATA_VERSION=v3, from the repo root):  python experiments/novelty/E31_oracle_vote/analysis.py
Reads vote/val.csv and vote/test.csv (vote.py). Selection uses val only (oracle, training seed 0, K = 9):
  m*(k)  the threshold with the best mean val F1 for each k;
  k*     the k with the best val F1 at m*(k), and k_small, the smallest k within TOL of it (cheaper, as good).
Test, hierarchical bootstrap (E27's: training seeds, then fingers; finger draws shared, so comparisons are paired
by finger; a difference is supported when its 95% interval excludes 0):
  curve      oracle vote(k, m*(k)) - oracle single repair (k = 1), per k, paired within each training seed;
  headline   oracle vote at k* and k_small against E22's single repairs (E27's 9 runs, E29's minutiae tables)
             and against the oracle's single repair;
  E22 vote   the same vote on E22's repairs (no type input) at k <= 3 (all 3 training seeds) and k = 5 (seed 0):
             oracle vote - E22 vote separates the type input's effect from the vote's.
The test grid over all (k, m) is printed for reference only; nothing is chosen from it.
Writes results.md, selection.json, curve.csv, bootstrap.csv, val_grid.csv, test_grid.csv.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd

import config
from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
from experiments.novelty.E29_type_oracle import analysis as e29a

HERE = Path(__file__).resolve().parent
TOL = 0.001                      # F1 within which a smaller k counts as as good
md = e29a.md


def ci(d: np.ndarray) -> tuple[float, float, float]:
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def per_print(t: pd.DataFrame, model: str, s: int, k: int, m: int) -> pd.DataFrame:
    g = t[(t["model"] == model) & (t["train_seed"] == s) & (t["k"] == k) & (t["m"] == m)].sort_values("key")
    return g.reset_index(drop=True)


def main() -> None:
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    val = pd.read_csv(HERE / "vote" / "val.csv", dtype={"id": str, "key": str})
    test = pd.read_csv(HERE / "vote" / "test.csv", dtype={"id": str, "key": str})

    # ---- selection on val
    vgrid = val[val["model"] == "oracle"].groupby(["k", "m"])[["f1", "precision", "recall", "n_out"]].mean()
    vgrid = vgrid.reset_index()
    best_m = vgrid.loc[vgrid.groupby("k")["f1"].idxmax()].set_index("k")
    k_star = int(best_m["f1"].idxmax())
    k_small = int(best_m.index[best_m["f1"] >= best_m.loc[k_star, "f1"] - TOL].min())
    m_of = {int(k): int(r["m"]) for k, r in best_m.iterrows()}
    selection = {"k_star": k_star, "m_star": m_of[k_star], "k_small": k_small, "m_small": m_of[k_small],
                 "tol": TOL, "m_per_k": m_of, "val_f1_per_k": {int(k): float(v) for k, v in best_m["f1"].items()}}
    (HERE / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    vgrid.to_csv(HERE / "val_grid.csv", index=False)

    # ---- test: checks and bookkeeping
    seeds = sorted(test.loc[test["model"] == "oracle", "train_seed"].unique())
    ids = per_print(test, "oracle", 0, 1, 1)["id"].to_numpy()
    keys = per_print(test, "oracle", 0, 1, 1)["key"]
    assert e29a.minutiae_table("e07_oracle_s0__true")["key"].equals(keys)
    tgrid = test.groupby(["model", "k", "m"])[["f1", "precision", "recall", "n_out"]].mean().reset_index()
    tgrid.to_csv(HERE / "test_grid.csv", index=False)

    def cells(model: str, k: int, m: int, train_seeds=None) -> dict:
        out = {}
        for s in (train_seeds if train_seeds is not None else seeds):
            g = per_print(test, model, s, k, m)
            if len(g):
                assert g["key"].equals(keys), f"{model} s{s} k{k}: keys differ"
                out[(s, 0)] = g["f1"].to_numpy(float)
        return out

    # ---- curve: oracle vote(k, m*(k)) - single, paired within training seed
    single = cells("oracle", 1, 1)
    curve, boot_rows = [], []
    for k in sorted(m_of):
        vote = cells("oracle", k, m_of[k])
        d = e27.hierarchical({"d": {c: vote[c] - single[c] for c in vote}}, ids, f"E31/curve/{k}")["d"]
        lo, hi, p = ci(d)
        tk = tgrid[(tgrid["model"] == "oracle") & (tgrid["k"] == k) & (tgrid["m"] == m_of[k])].iloc[0]
        curve.append({"k": k, "m": m_of[k], "val_f1": selection["val_f1_per_k"][k], "test_f1": tk["f1"],
                      "precision": tk["precision"], "recall": tk["recall"], "n_out": tk["n_out"],
                      "gain_vs_single": float(np.mean([(vote[c] - single[c]).mean() for c in vote])),
                      "lo": lo, "hi": hi, "p_le_0": p})
    curve = pd.DataFrame(curve)
    curve.to_csv(HERE / "curve.csv", index=False)

    # ---- headline comparisons (unpaired across models: seeds drawn per key, fingers shared)
    e22_single = {}
    for name in e27runs.all_runs():
        model, s, r = e27runs.parse(name)
        if model == "E22":
            t = e29a.minutiae_table(name)
            assert t["key"].equals(keys)
            e22_single[(s, r)] = t["f1"].to_numpy(float)
    values = {"E22 single (9 runs)": e22_single, "oracle single (k=1)": single,
              f"oracle vote k*={k_star}": cells("oracle", k_star, m_of[k_star]),
              f"oracle vote k={k_small}": cells("oracle", k_small, m_of[k_small])}
    for k in (2, 3):
        values[f"E22 vote k={k}"] = cells("E22", k, m_of[k])
        values[f"oracle vote k={k}"] = cells("oracle", k, m_of[k])
    values["E22 vote k=5 (seed 0)"] = cells("E22", 5, m_of[5], [0])
    values["oracle vote k=5 (seed 0)"] = cells("oracle", 5, m_of[5], [0])
    values["E22 single (seed 0, 5 seeds)"] = cells("E22", 1, 1, [0])
    values["oracle single (seed 0)"] = cells("oracle", 1, 1, [0])
    boots = e27.hierarchical(values, ids, "E31/headline")
    point = {n: float(np.mean([v.mean() for v in c.values()])) for n, c in values.items()}
    for n in values:
        boot_rows.append({"what": f"{n} ({len(values[n])} cells)", "estimate": point[n],
                          "lo": np.percentile(boots[n], 2.5), "hi": np.percentile(boots[n], 97.5), "p_le_0": np.nan})
    pairs = [(f"oracle vote k*={k_star}", "E22 single (9 runs)"), (f"oracle vote k={k_small}", "E22 single (9 runs)"),
             ("oracle single (k=1)", "E22 single (9 runs)"),
             ("oracle vote k=2", "E22 vote k=2"), ("oracle vote k=3", "E22 vote k=3"),
             ("E22 vote k=3", "E22 single (9 runs)"),
             ("oracle vote k=5 (seed 0)", "E22 vote k=5 (seed 0)"),
             ("E22 vote k=5 (seed 0)", "E22 single (seed 0, 5 seeds)")]
    for a, b in pairs:
        d = boots[a] - boots[b]
        lo, hi, p = ci(d)
        boot_rows.append({"what": f"{a} - {b}", "estimate": point[a] - point[b], "lo": lo, "hi": hi, "p_le_0": p})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(HERE / "bootstrap.csv", index=False)

    # ---- per contaminant at k* vs single
    pt = test[(test["model"] == "oracle") & (((test["k"] == 1) & (test["m"] == 1)) |
                                             ((test["k"] == k_star) & (test["m"] == m_of[k_star])))]
    per_type = pt.assign(set=np.where(pt["k"] == 1, "single", f"vote k={k_star}")).pivot_table(
        index="type", columns="set", values="f1", aggfunc="mean").reset_index()
    per_type["gain"] = per_type[f"vote k={k_star}"] - per_type["single"]

    vshow = vgrid.pivot(index="k", columns="m", values="f1").reset_index()
    vshow.columns = ["k"] + [f"m={c}" for c in vshow.columns[1:]]
    text = ["# E31 oracle E22 + minutiae vote over k repairs: results (v3)\n",
            "Written by `analysis.py`. Minutiae F1 only: the vote is a minutiae set, not an image, so net rescue and "
            "ridge fidelity do not apply. Selection on val (oracle training seed 0, 9 sampler seeds); test: 3 "
            "training seeds x 9 sampler seeds; a score per print is the mean over up to 8 seed subsets.\n",
            f"**Selected on val:** k* = {k_star} (m = {m_of[k_star]}), smallest k within {TOL} F1 of it: "
            f"k = {k_small} (m = {m_of[k_small]}).\n",
            "## Val F1 by k (rows) and threshold m (columns)\n", md(vshow),
            "\n## Test: oracle vote at m*(k) minus the oracle's single repair (paired, hierarchical 95% CI)\n",
            md(curve), "\n## Test: comparisons (hierarchical 95% CI; differences supported when the CI excludes 0)\n",
            md(boot), f"\n## Test F1 per contaminant, oracle single vs vote k={k_star}\n", md(per_type, 4),
            "\n## Test grid, all (k, m), for reference only (not used to choose)\n",
            md(tgrid.pivot_table(index=["model", "k"], columns="m", values="f1").reset_index()
               .rename(columns=lambda c: f"m={c}" if isinstance(c, (int, np.integer)) else c))]
    (HERE / "results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
