# E31_oracle_vote: oracle E22 + minutiae voting over k repairs, best k

**Question.** E29 found that giving the E22 network the true contaminant type raises minutiae F1 by about 0.003.
E30 found that a 2-of-3 vote over minutiae from 3 repairs (sampler seeds) raises it by about 0.011. Do they add up?
And how many repairs k (and which vote threshold m) is best?

**Design.**
- Model: E29's `e07_oracle_s<t>` (the E22 network trained with the true type as input, the oracle), true type, the
  fixed E09 / E22 sampler. Only the sampler seed changes.
- Repairs: sampler seeds 0-8 (K = 9). Val: training seed 0 (591 prints). Test: training seeds 0-2 (1,194 prints
  each); seed 0 on test is E29's `<run>__true` set.
- Vote (`vote.py`): cluster the k repairs' region minutiae (E29's region and 10 px / 30° one-to-one rule) and keep
  clusters seen in at least m repairs. A centre is its members' mean position and direction. A print's score is the
  mean over up to 8 seed subsets of size k. k = 1 is a single repair.
- Selection on val only: for each k, the m with the best F1, m\*(k); then k\* = best k, and k_small = the smallest
  k within 0.001 F1 of k\*.
- Test (`analysis.py`): E27's hierarchical bootstrap. It gives the F1 gain of the vote over a single repair for
  each k (paired within training seed), oracle vote vs E22's 9 single runs, and oracle vote vs the same vote on
  E22's repairs at k = 2, 3 (3 training seeds) and k = 5 (seed 0, using E30's extra seeds). The last comparison
  separates the type input's effect from the vote's.

**Limits.**
- Minutiae F1 only. The vote gives a minutiae set, not an image, so net rescue and ridge fidelity do not apply.
  Using it for matching would need the voted set handed to Bozorth3 directly (not done here).
- The oracle uses the true type, which a deployed system would not have (E29: the wrong type drops F1 by 0.12).
- E22's vote uses the m chosen for the oracle on val (E22 has only one sampler seed on val).

**Checks (2026-11-22, login node).** On 40 test prints, the vote with one repair reproduces E29's per-print F1
exactly. At k = 3, m = 2 it gives 0.757, against 0.755 for E30's 2-of-3 vote (centres averaged here, anchored there).
`sample.py --limit 2` ran on CPU (runs/debug/).

## Files

| file | what |
|---|---|
| `sample.py` | sampler seeds of one oracle run on val or test → `reconstructions/v3/<split>/<run>_r<seed>/` |
| `vote.py` | MINDTCT (cached) + the vote for every k, m → `vote/<split>.csv` |
| `analysis.py` | val selection, test bootstrap → `results.md`, `selection.json`, `curve.csv`, `bootstrap.csv` |
| `job_sample.sh`, `job_vote.sh` | SLURM (a40) |

## Running

```bash
sbatch experiments/novelty/E31_oracle_vote/job_sample.sh e07_oracle_s0 val 0-8
for t in 0 1 2; do sbatch experiments/novelty/E31_oracle_vote/job_sample.sh e07_oracle_s$t test 1-8; done
sbatch --dependency=afterok:<the four ids> experiments/novelty/E31_oracle_vote/job_vote.sh
```

## Status

**Submitted 2026-11-22.** Sampling on a40: 408746 (val, training seed 0, sampler seeds 0-8) and 408747 / 408748 /
408749 (test, training seeds 0 / 1 / 2, sampler seeds 1-8), each about 1 h of GPU time once started. Vote + analysis:
408750, sent to l40 (`--partition=l40 --qos=l40`) because the a40 queue refused a fifth job (QOSGrpSubmitJobsLimit),
`afterok` on all four.

**Outcome (2026-11-22).** All five jobs exit 0 (sampling 02:06-04:10, vote + analysis 05:46-05:56). Full tables in
`results.md`.
- **Val selection:** k\* = 9 with m = 4 (vote F1 0.778), the largest k tested. Val F1 still rises by about 0.001 per
  extra repair from k = 6, so 9 is "best tested", not a proven plateau. The best m is close to k/2 - 1 (2 of 3-4,
  3 of 5-6, 4 of 7-9). An even k with m = k/2 is no better than one repair (k = 2: +0.0004).
- **Test gain over the oracle's single repair** (paired 95% CI): k=3 +0.013 [0.012, 0.014], k=5 +0.016,
  k=7 +0.018, k=8 +0.019, k=9 +0.019 [0.017, 0.020]. Test is flat from 8 to 9; most of the gain arrives by k = 3-5.
- **Oracle vote k=9 = 0.768 vs E22 single 0.7465: +0.022 [0.019, 0.024].**
- **The two effects add up.** The type input adds +0.003 at every k (single +0.0027, k=2 +0.0031, k=3 +0.0029,
  k=5 +0.0029, all CIs exclude 0), and the vote adds +0.013 (k=3) to +0.017 (k=5) on E22 alone. So almost all of the
  +0.022 comes from voting, which needs no oracle; the type input adds a constant +0.003.
- Gains are largest for lotion and mehendi (+0.025) and smallest for pressure (+0.010).
- The vote trades precision for recall as k grows at fixed m (k=7, m=4: precision 0.78, recall 0.76; k=9, m=4:
  0.75 / 0.79).
- For scale: the ceiling (clean print through the network) is F1 0.86-0.87, so voting closes about a sixth of the gap
  from a single repair (0.749) to the ceiling.
