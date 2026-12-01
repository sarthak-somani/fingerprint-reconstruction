"""E29 results on v3 test: the oracle-type models against their baselines' 9 E27 runs, and true vs wrong type.

Usage (FPR_DATA_VERSION=v3, from the repo root):  python experiments/novelty/E29_type_oracle/analysis.py
Reads eval/<run>__<types>/probes.csv (test_stage.py) and E27's eval/<E09|E22>_s<t>_r<r>/probes.csv (3 training
seeds x 3 sampler seeds per model; seed 0 = E02 / E07 themselves, i.e. E09 / E22). Writes results.md, runs.csv,
bootstrap.csv and per_contaminant.csv. Statistics are E27's (its functions imported): per-sample s1 = acc_rec -
acc_deg (mean = net rescue) and s3 = ridge fidelity in the mask; the hierarchical bootstrap resamples training
seeds, then sampler seeds, then fingers (finger draws shared by all models, so comparisons are paired by finger).
An oracle model has one run (training seed 0, sampler seed 0), so its interval has only finger variation; the
baseline's has seed variation too, as in E28. A difference is supported only when its 95% interval excludes 0.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd

import config
from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
from experiments.novelty.E29_type_oracle import test_stage

HERE = Path(__file__).resolve().parent
BASELINE = {"e02": "E09", "e07": "E22"}       # family -> the baseline model its oracle runs extend


def parse_set(name: str) -> tuple[str, int, str]:
    """'e07_oracle_s1__true' -> ('e07', 1, 'true')."""
    run, types = name.split("__")
    family, _, seed = run.split("_")
    return family, int(seed[1:]), types


def group_of(name: str) -> str:
    family, _, types = parse_set(name)
    return f"{family}_oracle__{types}"
SCORES = (("s1", 100, "net rescue, points"), ("s3", 1, "ridge fidelity"), ("s4", 1, "minutiae F1"))
MINUTIAE = HERE / "minutiae"            # minutiae_metric.py's per-set tables (s4 = per-sample F1)


def minutiae_table(name: str) -> pd.DataFrame | None:
    path = MINUTIAE / f"{name}.csv"
    return pd.read_csv(path, dtype={"id": str}).sort_values("key").reset_index(drop=True) if path.exists() else None


def values_of(score: str, name: str, p: pd.DataFrame) -> np.ndarray | None:
    """Per-sample values of one score for one set, aligned with probes.csv's key order (None if not computed)."""
    if score != "s4":
        return e27.sample_scores(p)[score]
    m = minutiae_table(name)
    if m is None:
        return None
    assert m["key"].equals(p["key"]), f"{name}: minutiae table keys differ from probes.csv"
    return m["f1"].to_numpy(float)


def md(df: pd.DataFrame, digits: int = 4) -> str:
    """Markdown table without pandas.to_markdown (its optional dependency tabulate is not in the venv)."""
    cell = lambda v: "" if pd.isna(v) else (f"{v:.{digits}f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def headline(p: pd.DataFrame) -> dict:
    h = e27.EV.headline_scores(p).set_index("type").loc["all"]
    return {"rescued": int(h["rescued"]), "broken": int(h["broken"]), "net_rescue_pts": 100 * h["net_rescue"],
            "lo": 100 * h["net_rescue_lo"], "hi": 100 * h["net_rescue_hi"], "gate": h["gate"],
            "fmr_delta_hi_pts": 100 * h["fmr_delta_hi"], "ridge": h["ridge_repaired"]}


def main() -> None:
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    sets = {f"{run}__{t}": run for run in test_stage.oracle_runs() for t in ("true", "wrong")
            if test_stage.evaluated(f"{run}__{t}")}
    if not sets:
        raise SystemExit("no E29 set evaluated yet")
    probes = {s: e27.read_probes(test_stage.eval_dir(s)) for s in sets}
    base_runs = {n: e27.read_probes(e27runs.eval_dir(n)) for n in e27runs.all_runs() if e27runs.evaluated(n)}
    ref = next(iter(probes.values()))
    for n, p in {**probes, **base_runs}.items():
        assert p["key"].equals(ref["key"]) and p["acc_deg"].equals(ref["acc_deg"]), f"{n}: different samples or tau"
    ids = ref["id"].to_numpy()

    rows = [{"run": s, **headline(p)} for s, p in probes.items()]
    rows += [{"run": n, **headline(p)} for n, p in base_runs.items()]
    runs_table = pd.DataFrame(rows)
    runs_table.to_csv(HERE / "runs.csv", index=False)

    boot_rows = []
    for score, scale, unit in SCORES:
        got = {n: values_of(score, n, p) for n, p in {**base_runs, **probes}.items()}
        if any(v is None for v in got.values()):
            print(f"{unit}: not computed for {[n for n, v in got.items() if v is None]}; skipped", flush=True)
            continue
        values = {}
        for n in base_runs:
            model, s, r = e27runs.parse(n)
            values.setdefault(model, {})[(s, r)] = got[n]
        for s_name in probes:                       # oracle sets grouped per family and type: training seeds
            _, seed, _ = parse_set(s_name)              # (sampler seed 0 only) like E27's training seeds
            values.setdefault(group_of(s_name), {})[(seed, 0)] = got[s_name]
        boots = e27.hierarchical(values, ids, f"E29/{score}")
        point = {m: float(np.mean([v.mean() for v in cells.values()])) for m, cells in values.items()}
        for m in values:
            boot_rows.append({"score": unit, "what": f"{m} ({len(values[m])} run{'s' if len(values[m]) > 1 else ''})",
                              "estimate": scale * point[m], "lo": scale * np.percentile(boots[m], 2.5),
                              "hi": scale * np.percentile(boots[m], 97.5), "p_le_0": np.nan})
        for group in sorted({group_of(n) for n in probes}):
            family = group.split("_")[0]
            comparisons = [(b, group, f"{group} - {b}") for b in (BASELINE[family],
                                                                   *[x for x in BASELINE.values() if x != BASELINE[family]])]
            if group.endswith("__wrong") and group.replace("__wrong", "__true") in values:
                true = group.replace("__wrong", "__true")
                comparisons.append((true, group, f"{group} - {true}"))
            for base, other, label in comparisons:
                if base in boots:
                    d = boots[other] - boots[base]
                    boot_rows.append({"score": unit, "what": label, "estimate": scale * (point[other] - point[base]),
                                      "lo": scale * np.percentile(d, 2.5), "hi": scale * np.percentile(d, 97.5),
                                      "p_le_0": float((d <= 0).mean())})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(HERE / "bootstrap.csv", index=False)

    per_type = []
    for s_name, run in sets.items():
        model = BASELINE[parse_set(s_name)[0]]
        mine = probes[s_name]
        for t, g in mine.groupby("type"):
            base_vals = [p[p["type"] == t] for n, p in base_runs.items() if e27runs.parse(n)[0] == model]
            net = lambda q: 100 * (q["acc_rec"].astype(float) - q["acc_deg"].astype(float)).mean()
            per_type.append({"set": s_name, "type": t, "n": len(g),
                             "net_rescue_pts": net(g), f"base_mean": np.mean([net(q) for q in base_vals]),
                             "base_min": np.min([net(q) for q in base_vals]), "base_max": np.max([net(q) for q in base_vals]),
                             "ridge": g["ridge_region_rec"].mean(),
                             "ridge_base_mean": np.mean([q["ridge_region_rec"].mean() for q in base_vals]),
                             "ridge_base_min": np.min([q["ridge_region_rec"].mean() for q in base_vals]),
                             "ridge_base_max": np.max([q["ridge_region_rec"].mean() for q in base_vals])})
    per_type = pd.DataFrame(per_type)
    per_type.to_csv(HERE / "per_contaminant.csv", index=False)

    minutiae_rows = []
    for name in ["damaged"] + list(base_runs) + list(probes):
        m = minutiae_table(name)
        if m is not None:
            row = {"set": name, "f1": m["f1"].mean(), "precision": m["precision"].mean(), "recall": m["recall"].mean(),
                   "invented_per_sample": m["invented"].mean(), "missed_per_sample": m["missed"].mean(),
                   "recovered_per_sample": m["recovered"].mean(), "empty_both": int((m["empty_clean"] & m["empty_out"]).sum())}
            row.update({f"f1_{t}": g["f1"].mean() for t, g in m.groupby("type")})
            minutiae_rows.append(row)
    minutiae_summary = pd.DataFrame(minutiae_rows)
    if len(minutiae_summary):
        minutiae_summary.to_csv(HERE / "minutiae_summary.csv", index=False)

    spread = runs_table[runs_table["run"].str.match(r"^E(09|22)_")].assign(model=lambda d: d["run"].str[:3])
    spread = spread.groupby("model").agg(net_min=("net_rescue_pts", "min"), net_max=("net_rescue_pts", "max"),
                                         ridge_min=("ridge", "min"), ridge_max=("ridge", "max")).reset_index()
    text = ["# E29 oracle type: v3 test results\n",
            "Written by `analysis.py`; rerun it to refresh. Baselines: E27's 9 runs per model (training seeds 0-2 x "
            "sampler seeds 0-2; seed 0 = E09 / E22 themselves). Oracle runs: training seed 0, sampler seed 0. "
            "`__true` = each print given its own contaminant, `__wrong` = the next contaminant in the list.\n",
            "## Per run (finger bootstrap 95% CI)\n", md(runs_table[runs_table["run"].isin(list(sets))]),
            "\nBaseline spread over E27's 9 runs:\n", md(spread),
            "\n## Hierarchical bootstrap (95% CI). A difference is supported when its interval excludes 0\n", md(boot),
            "\n## Per contaminant (oracle set vs the baseline's 9 runs: mean, min, max)\n", md(per_type, 3),
            "\n## Minutiae in the damage region (minutiae_metric.py; per-sample means, F1 by contaminant)\n",
            md(minutiae_summary, 3) if len(minutiae_summary) else "_not computed yet_"]
    (HERE / "results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
