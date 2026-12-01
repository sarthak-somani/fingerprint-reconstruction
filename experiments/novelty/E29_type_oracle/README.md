# E29_type_oracle: does knowing the contaminant type help the repair?

**Question.** If the U-Net is told which of the 6 contaminants damaged the print, do E09 / E22 repair better?
This is the upper bound for a later classifier-driven version: the type here is the sample's **true** label
(the oracle). If the oracle does not help, a classifier cannot.

**How the type enters.** A 6-vector over `fpr.data.degradations.CONTAMINANTS` (pressure, scar, oil, sanitizer,
mehendi, lotion), broadcast to 6 constant planes and appended to the 4 condition channels (damaged print, mask,
cos 2θ, sin 2θ) → `UNet(cond_channels=10)`. One-hot here; the same path takes a classifier's soft probabilities
or all zeros (unknown / label dropout) later (`type_cond.py`, `reconstructor.set_type`).

**Arms** (v2 train set, 37,848 samples, 100k steps, like E02 / E07; trainers imported, not edited):

| run | trainer | type input | compared with |
|---|---|---|---|
| `e02_oracle_s0` | E02 (plain ResShift loss) | oracle one-hot | E02 seed 0 (= E09's network); E27's E02 seeds 1, 2 |
| `e07_oracle_s0` | E07 (+ minutiae + clDice, λ 0.22 / 0.19) | oracle one-hot | E07 seed 0 (= E22's network); E27's E07 seeds 1, 2 |

No "none" arm: on v2 it would repeat E02 / E07 themselves. The only change from them is the 6 extra input
planes (and 0.01M extra parameters in the first conv). The fixed validation patches are identical to E02's /
E07's (checked: all 256 tensors equal), so `val.csv` is directly comparable with theirs.

**Sampler.** Every model is repaired with the same fixed CCDF configuration (`e02_x0`, t0 = 2, projection; what
E09 and E22 selected on v2 val), never re-swept, so only the training differs.

**Evaluation (to be written: `test_stage.py`, `analysis.py`).** v3 test once, outside the leaderboard (E27 / E28
procedure), with the oracle type of each test sample: scores 1–3 per run, oracle − baseline against E27's seed
spread (hierarchical bootstrap), per contaminant. A positive result would justify oracle seeds 1 and 2, then the
classifier.

## Files

| File | Job |
|---|---|
| `params.json` | families, arms, steps, debug settings, fixed sampler |
| `type_cond.py` | one-hot / soft / unknown type vector → 6 planes; patches E02's `inputs.batch_inputs` |
| `train.py` | one run: imports the family trainer, patches seed / steps / channels / val patches, writes provenance |
| `provenance.py` | git commit and dirty files, data hashes (sha256 of the meta CSVs), env, GPU, pip freeze, launch script |
| `reconstructor.py` | E09's CCDF sampler on a run's checkpoint, network built from the checkpoint, `set_type()` per print |
| `job.sh` | both oracle arms on 2 A40s |
| `test_e29.py` | unit tests (`python -m pytest experiments/novelty/E29_type_oracle`) |

## Running

```bash
FPR_DATA_VERSION=v2 python experiments/novelty/E29_type_oracle/train.py --family e07 --type oracle --debug   # 20 CPU steps
sbatch experiments/novelty/E29_type_oracle/job.sh --allow-dirty      # resubmit to resume
```

Each run writes `checkpoints/<run>/` (E02 / E07's `last.pt`, `step_*.pt`, `log.csv`, `val.csv`) plus `git.txt`,
`command.txt`, `config.json`, `data.json`, `env.txt`, `gpu.txt`, `deps/`, `launch/`. Resuming checks the data
hashes and refuses a folder started with another data version, family or type.

## Limits

- **Dirty code.** The repo's last commit is b883cb3 (2026-10-20); the working tree has ~265 modified or untracked
  code files. These runs use `--allow-dirty` (Raheel's decision, 2026-11-20); `git.txt` lists the dirty files, but
  the exact code is not recoverable from git.
- One seed per arm at first. The trainers' resume restores weights, optimiser and AMP state every 5000 steps but
  not the RNG / data order, so a resumed run is not bit-identical to an uninterrupted one.
- Oracle labels are exact; a classifier will be wrong sometimes, so this is an upper bound.
- Synthetic contaminants may carry artefacts that make the type easy to read off the print; the result says
  little about real contaminated captures.

## Status

Submitted 2026-11-20 17:42 as job 406698 on a40 (estimated start 21:10, later 21:57); cancelled while still
pending and resubmitted at 17:44 as job 406712 on **dgx** (A100s, same script and resources; estimated start
19:31, ~5 h of training). The original E02 / E07 trained on A40s; the GPU type changes only nondeterminism and speed.
Job 406712 ran 2026-11-20 18:24–22:11 on cn12-dgx (3 h 47 min, ~0.11–0.12 s/step), exit 0; both arms reached
100k steps with no NaN or error.

**Validation loss (fixed v2 val patches, identical to E02's / E07's; diffusion loss only):**

| step 100k | seed 0 (orig) | seed 1 (E27) | seed 2 (E27) | + oracle type |
|---|---|---|---|---|
| E02 family | 0.00736 | 0.00725 | 0.00735 | 0.00723 |
| E07 family | 0.00714 | 0.00702 | 0.00708 | 0.00711 |

Both oracle runs sit inside (E07) or at the edge of (E02, 0.00002 below the best seed) the baselines' seed spread:
no sign on this loss that the type input helps. The test that matters (v3 test, identity and ridge fidelity)
is not run yet.

**Provenance gap:** `git.txt` in both run folders says "unavailable": the compute node's git refused the repo
even with `-c safe.directory`. HEAD was b883cb3 (2026-10-20) throughout, and the runs used `--allow-dirty`.

**Test stage.** `test_stage.py` (repair with the true or a deliberately wrong type, then evaluate.py outside the
leaderboard, E27's procedure), `analysis.py` (against E27's 9 runs per model, hierarchical bootstrap, per
contaminant), `eval_job.sh` (all four sets + analysis). Submitted 2026-11-21 04:51 as job 407454 on cn30-a40;
started cleanly (first repairs written on the GPU). Results go to `results.md`, `runs.csv`, `bootstrap.csv`,
`per_contaminant.csv`. The evaluator's intermediate folders and each set's private cache copy (`eval/.work_*`) are
kept, not deleted.

**Minutiae metric (`minutiae_metric.py`, added 2026-11-21).** For every v3 test set (damaged prints, E27's 18 E09 /
E22 runs, E29's sets): MINDTCT minutiae of the clean and the repaired print inside the evaluator's region (mask + 8 px),
both normalised as evaluate.py does, matched one-to-one within 10 px and 30° (the inspection images' rule) into
recovered R / invented I / missed M. Headline: **minutiae F1 = 2R / (2R + I + M)** per sample (Dice of the two sets;
no minutiae on either side = 1), with precision R / (R + I) (invented minutiae lower it: the identity risk) and recall
R / (R + M). `analysis.py` bootstraps F1 like scores 1 and 3 and tabulates precision, recall and F1 per contaminant.
Checked: the region counts equal the evaluator's per_image.csv on all 1,194 samples (damaged and E09_s0_r0).
First numbers: damaged prints F1 0.598 (precision 0.577, recall 0.634); E09 (E09_s0_r0) F1 0.746 (0.745 / 0.751).
Jobs: 407459 (E27 sets, running on cn23-a40 from 04:57) and 407460 (E29 sets + analysis, after 407454 and 407459).

**Outcome (2026-11-21).** 407454 repaired and evaluated all four sets; 407459 / 407460 computed minutiae for all 23
sets (0 count mismatches with the evaluator). All three jobs then exited 1 only because `analysis.py` used
`DataFrame.to_markdown`, which needs `tabulate` (not in the venv). `md()` now builds the tables itself, and
`analysis.py` was rerun by hand on the login node. Results are in `results.md`.
- **True type vs baseline.** Net rescue is unchanged: e02 −0.01 pts [−1.18, 1.18] vs E09, and e07 +0.25 [−0.70, 1.17] vs
  E22. Ridge fidelity is +0.003 for both [0.002, 0.004], above all 9 baseline runs (0.942–0.943 vs 0.945). Minutiae F1
  is e02 +0.002 [−0.001, 0.005] and e07 +0.004 [0.001, 0.006] (0.750 vs E22's best run 0.748). These are small,
  consistent gains in fidelity that do not reach identity.
- **Wrong type.** All scores collapse: net rescue drops by 3.1–3.4 pts, ridge fidelity by 0.11, minutiae F1 by 0.12
  (precision 0.61, close to the damaged prints' 0.58). Mehendi and scar are hit hardest. The model relies heavily on
  the type, so a classifier's mistakes would be costly.
- **Caveat.** Each oracle arm has one run, so its interval has no seed variation.

**Seed check (2026-11-22).** Job 408253 trained `e07_oracle_s1` / `_s2` (true type, 100k steps, cn14-dgx, 3 h 41 min);
408353 repaired, evaluated and scored them and reran `analysis.py` (both exit 0). The e07 oracle arm now has 3 training
seeds, so its interval includes seed variation:

| run (true type) | net rescue | ridge | minutiae F1 |
|---|---|---|---|
| e07_oracle_s0 | 5.86 | 0.9457 | 0.750 |
| e07_oracle_s1 | 5.78 | 0.9452 | 0.748 |
| e07_oracle_s2 | 5.36 | 0.9462 | 0.749 |
| E22, 9 runs | 5.61 (range 4.94–6.03) | 0.9427 | 0.7465 |

- e07 oracle (3 seeds) − E22: net rescue +0.06 pts [−0.86, 0.99] (no effect), ridge +0.0030 [0.0022, 0.0037],
  F1 +0.0027 [0.0001, 0.0052]. Against E09: F1 +0.0050 [0.0022, 0.0078].
- The seed 0 F1 gain (+0.004) shrinks to +0.003 when pooled; it still just excludes 0. The ridge gain is unchanged
  and robust: all 3 oracle seeds sit above all 9 baseline runs.
- Conclusion: knowing the true type buys a small, real fidelity gain (ridge +0.003, F1 +0.003) and no identity gain.
  The wrong-type collapse (−0.11 ridge, −0.12 F1) dwarfs it, so a type classifier would need to be near-perfect to help.
