"""E28's results from whatever has finished: results.md, sensitivity.png (and the tables as CSV).

Usage:  FPR_DATA_VERSION=v3 python experiments/novelty/E28_hpo_search/analysis.py
Val (selection): the 25k screen ranked by the promotion rule, each hyperparameter against the two val scores,
every model's sampler grid, the 100k finalists and the confirmation seeds. Test (reported once): the headline
scores of every evaluated run and, with E27_seed_study's hierarchical bootstrap (training seed > sampler seed >
finger; its functions, imported), the winner's seeds against E22's and E09's seeds evaluated in E27.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd

from experiments.novelty.E28_hpo_search import rules, space

HERE, P = space.HERE, space.PARAMS
SCREEN, FULL = P["budgets"]["screen_steps"], P["budgets"]["full_steps"]
VAL_COLS = ["accept", "net_rescue", "fmr", "genuine_mean", "eer", "ridge"]
HYPER = [f"lam_{k}" for k in P["space"]["aux_losses"]] + ["eta_max", "kappa", "mask_loss_weight"]
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"   # evaluate.py's slots 1, 2


def md(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "_nothing yet_\n"
    fmt = lambda v: f"{v:.{digits}g}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]) + "\n"


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def score_rows(run: str) -> pd.DataFrame:
    """Every sampler configuration scored for a run (val_scores/<run>/*.json)."""
    files = [f for f in sorted(space.score_dir(run).glob("*.json")) if f.name != "selected_sampler.json"]
    rows = [{k: v for k, v in json.loads(f.read_text()).items() if k != "by_contaminant"} for f in files]
    return pd.DataFrame(rows)


def screen_table() -> pd.DataFrame:
    rows = []
    for trial, cfg in space.all_trials().items():
        row = read_json(space.score_file(space.run_name(trial, SCREEN), P["sampler"]["fixed"]))
        if row:
            rows.append({"trial": trial, **{f"lam_{k}": cfg["aux_losses"].get(k, 0.0) for k in P["space"]["aux_losses"]},
                         **{k: cfg[k] for k in ("eta_max", "kappa", "mask_loss_weight")}, **{k: row[k] for k in VAL_COLS}})
    return pd.DataFrame(rows)


def noise(table: pd.DataFrame) -> dict:
    """|ref_e07 - ref_e07b| per val score: what a trial's gap to the reference must exceed."""
    t = table.set_index("trial")
    if not {"ref_e07", "ref_e07b"} <= set(t.index):
        return {}
    return {k: abs(float(t.loc["ref_e07", k] - t.loc["ref_e07b", k])) for k in VAL_COLS}


def sensitivity(table: pd.DataFrame, gap: dict, path: Path) -> None:
    """Small multiples: each searched hyperparameter (columns) against the two val scores (rows)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    scores = [("genuine_mean", "mean genuine score"), ("ridge", "ridge fidelity in the mask")]
    is_ref = table["trial"].str.startswith("ref_")
    fig, axes = plt.subplots(len(scores), len(HYPER), figsize=(2.1 * len(HYPER), 5.2), sharey="row", constrained_layout=True)
    for i, (col, label) in enumerate(scores):
        ref = table.loc[table["trial"] == "ref_e07", col]
        for j, h in enumerate(HYPER):
            ax, x = axes[i, j], table[h].to_numpy(float)
            if h.startswith("lam_"):                       # log axis; "off" drawn at a fixed place left of the range
                off = P["space"]["aux_losses"][h[4:]]["low"] / 3
                x = np.where(x > 0, x, off)
                ax.set_xscale("log")
                ax.set_xticks([off, 0.1, 1.0], ["off", "0.1", "1"])
                ax.minorticks_off()
            if len(ref) and col in gap:
                ax.axhspan(ref.iloc[0] - gap[col], ref.iloc[0] + gap[col], color=GRID, zorder=0,
                           label="E07 settings ± seed gap" if (i, j) == (0, 0) else None)
            ax.scatter(x[~is_ref], table.loc[~is_ref, col], s=22, color=BLUE, edgecolor="white", linewidth=0.6,
                       zorder=3, label="random trial" if (i, j) == (0, 0) else None)
            ax.scatter(x[is_ref], table.loc[is_ref, col], s=30, color=ORANGE, marker="D", edgecolor="white",
                       linewidth=0.6, zorder=4, label="reference (E02 / E07 settings)" if (i, j) == (0, 0) else None)
            if i == len(scores) - 1:
                ax.set_xlabel(h.replace("lam_", "λ ").replace("_", " "), color=INK)
            if j == 0:
                ax.set_ylabel(label, color=INK)
    fig.legend(loc="outside upper center", ncols=3, fontsize=8)
    fig.suptitle(f"E28 screen ({SCREEN // 1000}k steps, v3 val, fixed sampler): one point per trial", fontsize=9, y=1.08)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def test_section() -> str:
    """Headline scores of the evaluated test runs + hierarchical comparisons with E27's E22 / E09 runs."""
    runs_done = sorted(p.name for p in (HERE / "eval").glob("*") if p.is_dir() and space.test_evaluated(p.name))
    if not runs_done:
        return "_no test run evaluated yet_\n"
    from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
    probes = {r: e27.read_probes(space.test_eval_dir(r)) for r in runs_done}
    rows = []
    for r, p in probes.items():
        h = e27.EV.headline_scores(p).set_index("type").loc["all"]
        rows.append({"run": r, "rescued": int(h["rescued"]), "broken": int(h["broken"]), "net_rescue_pts": 100 * h["net_rescue"],
                     "lo": 100 * h["net_rescue_lo"], "hi": 100 * h["net_rescue_hi"], "gate": h["gate"],
                     "fmr_delta_hi_pts": 100 * h["fmr_delta_hi"], "ridge": h["ridge_repaired"]})
    out = "Per run (finger bootstrap 95% CI):\n\n" + md(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(HERE / "test_runs.csv", index=False)

    def seed_of(run: str) -> int:
        m = space.BASE.match(run)
        return int(m["seed"] or 0) if m else (space.parse(run)[2] or 0)

    selected = read_json(HERE / "selected.json") or {}
    winner_trial = space.parse(selected["run"])[0] if selected else None
    groups = {"E28 winner": [r for r in runs_done if not space.BASE.match(r) and space.parse(r)[0] == winner_trial],
              "E07 + tuned sampler": [r for r in runs_done if r.startswith("base_E07")],
              "E02 + tuned sampler": [r for r in runs_done if r.startswith("base_E02")]}
    e27_probes = {n: e27.read_probes(e27runs.eval_dir(n)) for n in e27runs.all_runs() if e27runs.evaluated(n)}
    base = next(iter(probes.values()))
    for n, p in e27_probes.items():
        assert p["key"].equals(base["key"]) and p["acc_deg"].equals(base["acc_deg"]), f"E27 {n}: different samples or tau"
    ids, boot_rows = base["id"].to_numpy(), []
    for score, scale, unit in (("s1", 100, "net rescue, points"), ("s3", 1, "ridge fidelity")):
        values = {g: {(seed_of(r), 0): e27.sample_scores(probes[r])[score] for r in rs} for g, rs in groups.items() if rs}
        for n, p in e27_probes.items():
            model, s, r = e27runs.parse(n)
            values.setdefault(model, {})[(s, r)] = e27.sample_scores(p)[score]
        boots = e27.hierarchical(values, ids, f"E28/{score}")
        point = {m: float(np.mean([v.mean() for v in cells.values()])) for m, cells in values.items()}
        for m in values:
            boot_rows.append({"score": unit, "what": f"{m} ({len(values[m])} runs)", "estimate": scale * point[m],
                              "lo": scale * np.percentile(boots[m], 2.5), "hi": scale * np.percentile(boots[m], 97.5), "p_le_0": np.nan})
        for g in groups:
            for ref in ("E22", "E09"):
                if g in boots and ref in boots:
                    d = boots[g] - boots[ref]
                    boot_rows.append({"score": unit, "what": f"{g} - {ref}", "estimate": scale * (point[g] - point[ref]),
                                      "lo": scale * np.percentile(d, 2.5), "hi": scale * np.percentile(d, 97.5),
                                      "p_le_0": float((d <= 0).mean())})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(HERE / "test_bootstrap.csv", index=False)
    return out + ("\nPooled over seeds, hierarchical bootstrap 95% CI (E22 / E09: the 9 runs each of E27). A difference "
                  "is supported when its interval excludes 0:\n\n") + md(boot)


def main() -> None:
    ref, parts = read_json(HERE / "val_reference.json"), ["# E28 hyperparameter search: results\n",
                                                           "Written by `analysis.py` from the files in this folder; rerun it to refresh.\n"]
    if ref:
        d = ref["damaged"]
        parts.append(f"**v3 val reference** ({d['n']} samples): τ = {ref['tau']:g}; damaged prints accept {d['accept']:.4f}, "
                     f"FMR {d['fmr']:.4f}, mean genuine score {d['genuine_mean']:.2f}, ridge fidelity {d['ridge']:.4f}; "
                     f"clean prints accept {ref['clean']['accept']:.4f}.\n")

    table = screen_table()
    parts.append(f"## 1. Screen: {SCREEN // 1000}k steps, fixed sampler ({space.sampler_name(P['sampler']['fixed'])}), v3 val\n")
    if len(table):
        gap = noise(table)
        table.to_csv(HERE / "stage1.csv", index=False)
        limit = (table.loc[table["trial"] == "ref_e07", "fmr"].iloc[0] + P["sampler"]["fmr_margin"]
                 if (table["trial"] == "ref_e07").any() else float("inf"))
        order = rules.ranked(table, limit)
        dropped = sorted(set(table["trial"]) - set(order["trial"]))
        parts.append(f"{len(table)} of {len(space.all_trials())} trials scored. Ranked by the promotion rule "
                     f"(mean of the ranks on mean genuine score and ridge fidelity; FMR limit {limit:.4f}"
                     + (f"; above it: {', '.join(dropped)}" if dropped else "") + ").\n")
        parts.append(md(order[["trial", "rank_mean"] + HYPER + VAL_COLS]))
        if gap:
            t = table.set_index("trial")
            better = [r for r in order["trial"] if not r.startswith("ref_")
                      and rules.beyond_noise(t.loc[r, "genuine_mean"], t.loc["ref_e07", "genuine_mean"], t.loc["ref_e07b", "genuine_mean"])
                      and rules.beyond_noise(t.loc[r, "ridge"], t.loc["ref_e07", "ridge"], t.loc["ref_e07b", "ridge"])]
            parts.append(f"**Seed gap** (|ref_e07 − ref_e07b|, same settings, training seeds 0 and 1): mean genuine score "
                         f"{gap['genuine_mean']:.2f}, ridge fidelity {gap['ridge']:.4f}, accept {gap['accept']:.4f}. "
                         f"Trials above ref_e07 by more than the gap on both scores: {', '.join(better) or 'none'}.\n")
        sensitivity(table, gap, HERE / "sensitivity.png")
        parts.append("![sensitivity](sensitivity.png)\n")
        corr = pd.DataFrame([{"hyperparameter": h, **{f"spearman_{c}": table[h].corr(table[c], method="spearman")
                                                      for c in ("genuine_mean", "ridge")}} for h in HYPER])
        parts.append("Spearman correlation of each hyperparameter with the two scores over the trials (descriptive, "
                     f"{len(table)} points):\n\n" + md(corr, 2))
    else:
        parts.append("_nothing yet_\n")
    promoted = read_json(HERE / "promoted.json")
    if promoted:
        parts.append(f"**Promoted to {FULL // 1000}k steps:** {', '.join(promoted['promoted'])}.\n")

    parts.append("## 2. Sampler grid per model (v3 val)\n")
    finalists = [space.run_name(t, FULL) for t in (promoted or {}).get("promoted", [])]
    for run in ["base_E02", "base_E07"] + finalists:
        rows = score_rows(run)
        if len(rows):
            chosen = read_json(space.selected_sampler_file(run))
            parts.append(f"**{run}**" + (f": selected `{space.sampler_name(chosen)}`" if chosen else " (grid not finished)") + "\n")
            parts.append(md(rows[["sampler"] + VAL_COLS + ["seconds_repair"]]))

    parts.append(f"## 3. Finalists at {FULL // 1000}k steps, each with its selected sampler (v3 val)\n")
    fin = pd.read_csv(HERE / "finalists.csv") if (HERE / "finalists.csv").exists() else pd.DataFrame()
    parts.append(md(fin[["trial", "sampler"] + VAL_COLS]) if len(fin) else "_nothing yet_\n")
    selected = read_json(HERE / "selected.json")
    if selected:
        cfg = space.all_trials()[space.parse(selected["run"])[0]]
        parts.append(f"**Winner:** {selected['run']} with sampler `{space.sampler_name(selected['sampler'])}` "
                     f"(order {', '.join(selected['order'])}; FMR check: {selected['fmr_gate']}). Settings: `{json.dumps(cfg)}`.\n")
        rows = [score_rows(r).assign(run=r) for r in [selected["run"]] + [space.run_name(space.parse(x)[0], FULL, s)
                for x in selected["order"] for s in P["budgets"]["confirm_seeds"]]]
        rows = pd.concat([r for r in rows if len(r)], ignore_index=True) if any(len(r) for r in rows) else pd.DataFrame()
        if len(rows):
            rows = rows[rows["sampler"].isin({space.sampler_name(json.loads(space.selected_sampler_file(x).read_text()))
                                              for x in selected["order"] if space.selected_sampler_file(x).exists()})]
            parts.append("Confirmation seeds on val (the seed-0 run's sampler):\n\n" + md(rows[["run", "sampler"] + VAL_COLS]))

    parts.append("## 4. v3 test (reported once, after every choice above)\n")
    parts.append(test_section())
    (HERE / "results.md").write_text("\n".join(parts))
    print(f"wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
