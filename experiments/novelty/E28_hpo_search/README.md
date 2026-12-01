# E28_hpo_search: hyperparameter search for the novelty assessment

**What.** A validation search over the hyperparameters the report's novelty plan names: the weights λ of the
four extra loss terms (minutiae, clDice, Laplacian edge, MS-SSIM/L1 mix), the η_t gate (`eta_max`), κ, the
mask weight of the diffusion loss (`mask_loss_weight`, never tuned before), and the CCDF sampler (t0,
projection, mean of k samples). Random search with successive halving, own code, no new library.

**Model.** One family: E02's ResShift U-Net (8.1M parameters) trained by E07's trainer on the raw v2 train set,
i.e. the weights behind the co-best E09 and E22. E02's and E07's own settings are points of the space and run
as references. Baselines, the one-step models and the normalised family (E12–E16) are not tuned.

**Why a new selection objective.** On v2 val (197 probes) all 17 sampler configurations of E22 lie within mean
genuine score 43.0–43.7 with the same impostor p95, so that objective cannot rank configurations. E28 selects
on **v3 val (591 samples)** with matching and ridge fidelity, and measures its noise with two reference runs
that differ only in the training seed.

## Stages (`driver.py`, one SLURM job, one task per GPU)

| Stage | What | Budget |
|---|---|---|
| 0 | sampler grid on the existing E02 and E07 checkpoints (`base_E02`, `base_E07`), no training | 2 models |
| 1 | screen: 21 random trials + 3 references (E02 settings; E07 settings, seeds 0 and 1), scored with the fixed sampler (one-call start, t0 2, projection) | 24 × 25k steps |
| 2 | the 3 best random trials retrained, each with the full sampler grid | 3 × 100k steps |
| 3 | the winner with training seeds 1 and 2, the runner-up with seed 1 | 3 × 100k steps |
| 4 | v3 **test**, once: the winner's 3 seeds; the base models' 3 seeds if the grid changed their sampler | evaluate.py |

Rules (fixed before any result, `params.json` → `rules`, code in `rules.py`):

- **Promotion / winner:** drop candidates whose val FMR at τ exceeds the E07 reference's by more than 0.5 points;
  rank the rest by the mean of their ranks on mean genuine bozorth3 score and on ridge fidelity in the mask.
- **Sampler:** E12's rule (FMR within 0.5 points of the plain chain's, then acceptance at τ, mean genuine score,
  fewer steps); k = 3 or 5 only if strictly better.
- **Noise:** a gap to the reference counts only if it exceeds |ref_e07 − ref_e07b|.

## Files

| File | Job |
|---|---|
| `params.json` | the space, references, budgets, sampler grid, rules |
| `space.py` | samples the trials (seed 643 → `trials.json`), run names, paths |
| `train.py` | E07's `train.py`, imported and patched in place with one run's settings |
| `reconstructor.py` | E09's CCDF sampler on a run's checkpoint; schedule from the checkpoint's own κ; mean of k samples |
| `score_val.py` | repair v3 val, normalise as the evaluator, MINDTCT + bozorth3 (E12's functions), ridge fidelity (`evaluate.ridge_fidelity`) |
| `rules.py` | promotion, sampler selection, noise check |
| `driver.py`, `job.sh` | the stages on the job's GPUs; claim files let a second job share the work; everything resumes |
| `test_stage.py` | v3 test repairs and `evaluate.py` outside the leaderboard (E27's procedure) |
| `analysis.py` | `results.md`, `sensitivity.png`, CSV tables; test comparison with E27's hierarchical bootstrap |
| `smoke.sh`, `test_e28.py` | 15-minute GPU check of every path; unit tests |

Run names: `r07_b25k` (trial r07, 25k steps), `r07_b100k_s1` (100k, training seed 1), `base_E07` (E07's own
checkpoint), `base_E07_s1` (E27's retrain).

## Running

```bash
python -m pytest experiments/novelty/E28_hpo_search
sbatch experiments/novelty/E28_hpo_search/smoke.sh                 # optional GPU check
sbatch experiments/novelty/E28_hpo_search/job.sh                   # all stages; resubmit to resume
python experiments/novelty/E28_hpo_search/driver.py --dry-run     # what is done / to do
FPR_DATA_VERSION=v3 python experiments/novelty/E28_hpo_search/analysis.py   # refresh results.md
```

Training runs with `FPR_DATA_VERSION=v2`, scoring and test with `v3`; the driver sets it per command.

## Limits

- The screen ranks 25k-step models; the order at 100k steps can differ (the references show how much).
- One val set (20 people) picks trials, samplers and the winner; the test set is used once at the end.
- `val.csv` of runs with another κ or mask weight is not comparable with E02's and is not used.
- v3 val and test damage the same prints three times; all statistics are clustered by finger.

## Status and result

Submitted 2026-11-15 (jobs 390303 and 390304, 2 A40s each: the a40 QoS allows 2 GPUs per job). Both finished 2026-11-16 16:14. Results: [results.md](results.md); write-up in
`experiments/experimental_log.md` (E28 entry) and changelog 0034.

- No setting beat the E07 reference by more than seed noise; the winner r07_b100k (clDice 0.83, edge 0.72,
  mix 0.41, minutiae 0, η_t 1, κ 3, mask weight 2, t₀ 4 + projection) ties E09 / E22 on v3 test
  (+5.53 points, ridge 0.9422; 3 seeds).
- E02 with the sampler re-selected on v3 val (t₀ 1) ties them on score 1 and is +0.002 on ridge fidelity.
