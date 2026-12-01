"""E28's selection rules (params.json 'rules'), fixed before any result was seen.

Every table has one row per candidate with the v3 val columns score_val.py writes: fmr and accept at tau,
genuine_mean, ridge (ridge fidelity in the mask). Functions return rows or names; they never read files.
"""
import pandas as pd


def ranked(table: pd.DataFrame, fmr_limit: float) -> pd.DataFrame:
    """Rows passing the FMR check, best first: mean of the ranks on genuine_mean and ridge; ties -> accept."""
    ok = table[table["fmr"] <= fmr_limit].copy()
    ok["rank_genuine"] = ok["genuine_mean"].rank(ascending=False, method="min")
    ok["rank_ridge"] = ok["ridge"].rank(ascending=False, method="min")
    ok["rank_mean"] = (ok["rank_genuine"] + ok["rank_ridge"]) / 2
    return ok.sort_values(["rank_mean", "accept"], ascending=[True, False]).reset_index(drop=True)


def promote(table: pd.DataFrame, reference: str, margin: float, n: int) -> list[str]:
    """The n best random trials of the screen (column 'trial'); references are ranked but never promoted."""
    limit = table.loc[table["trial"] == reference, "fmr"].iloc[0] + margin
    order = ranked(table, limit)
    return [t for t in order["trial"] if not t.startswith("ref_")][:n]


def select_sampler(table: pd.DataFrame, margin: float) -> dict:
    """One model's sampler (rows = sampler configurations, columns init, t0, project, k + scores).

    E12's rule on the k = 1 rows: FMR at most plain's + margin, then acceptance, mean genuine score, fewer
    steps. A k > 1 row of the chosen configuration replaces it only if strictly better on (accept,
    genuine_mean) and within the same FMR limit; of several, the best, then the smaller k.
    """
    single = table[table["k"] == 1]
    plain = single[(single["init"] == "y0") & (single["t0"] == single["t0"].max())].iloc[0]
    limit = plain["fmr"] + margin
    best = single[single["fmr"] <= limit].sort_values(["accept", "genuine_mean", "t0"],
                                                      ascending=[False, False, True]).iloc[0]
    multi = table[(table["k"] > 1) & (table["init"] == best["init"]) & (table["t0"] == best["t0"])
                  & (table["project"] == best["project"]) & (table["fmr"] <= limit)]
    multi = multi[[(a, g) > (best["accept"], best["genuine_mean"])
                   for a, g in zip(multi["accept"], multi["genuine_mean"])]]
    if len(multi):
        best = multi.sort_values(["accept", "genuine_mean", "k"], ascending=[False, False, True]).iloc[0]
    return {"init": str(best["init"]), "t0": int(best["t0"]), "project": bool(best["project"]), "k": int(best["k"])}


def beyond_noise(value: float, reference: float, reference_b: float) -> bool:
    """value - reference exceeds the gap between the two seeds of the reference (higher = better)."""
    return value - reference > abs(reference - reference_b)
