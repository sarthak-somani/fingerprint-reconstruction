# E30_minutiae_f1: where does minutiae F1 go, and can post-processing get it back?

Net rescue and ridge fidelity have stopped separating models (E27–E29). E29's minutiae F1 (2R / (2R + I + M) in
the damage region, E29's `minutiae_metric.py`) is the score here. E09 is at 0.744 and E22 at 0.747 on v3 test; the
damaged prints are at 0.598.

| Part | Question | Data | File |
|---|---|---|---|
| check 1: ceiling | What F1 do E09 / E22 + MINDTCT reach when nothing is missing (clean print in, same mask)? | v3 test, seed-0 nets | `repair.py --mode ceiling` |
| check 3: agreement | Do invented minutiae change across sampler seeds while recovered ones stay? | E27's 18 test sets (cached MINDTCT) | `agreement.py` |
| smoothing | Does orientation-guided Gabor smoothing of the mask region raise F1? | tuned on v3 **val**, applied once to test | `smoothing.py`, `sweep.py`, `apply.py` |

Shared pieces are in `common.py`: E29's normalisation, MINDTCT, region and matching rule, and the evaluator's
ridge_region score, recomputed. It matches E27's per_image.csv to 1e-15. `job.sh` runs, in order: repairs, sweep,
test scores, evaluate.py on the two smoothed seed-0 sets, analysis. `agreement_job.sh` runs check 3.

**Smoothing** (Hong, Wan & Jain 1998 style, only near the mask):
1. Estimate the orientation from the structure tensor and the period from the undamaged print's spectral peak.
2. Filter with a 16-angle even Gabor bank.
3. Blend the result into the mask grown by 4 px, with 2 px feathering. Nothing farther than about 12 px from the
   mask changes; this was checked.

Grid (16 settings): orientation window 4 / 8 px, Gabor σ across the ridges 0.35 / 0.5 × period, along 0.5 / 1.0 ×
period, blend 0.5 / 1. The setting chosen is the one with the highest val F1 averaged over E09 and E22. "raw" (no
smoothing) competes too, and the choice goes in `selected.json`. On test, the chosen setting is compared with raw on
all 18 E27 runs, paired: the bootstrap resamples the per-sample differences with E27's hierarchical bootstrap.

## Limits

- Dirty working tree, as in E29: the commit is b883cb3 with 277 code files modified or untracked. Repairs record
  this in `runs/*/git.txt` (`--allow-dirty`, Raheel's standing decision for this work).
- The ceiling feeds a clean print into a network trained only on damaged inputs. It bounds the rendering and MINDTCT
  noise, not the inpainting.
- The smoothing also changes a 4 px ring of genuine pixels around the mask. That is visible to the identity
  match (evaluate.py is run on it), but the minutiae region (mask + 8 px) and the ridge-fidelity region (mask) are
  what the scores here measure.
- Check 3 is a test-set diagnostic. A consensus method built on it must be tuned on val.

## Results

### Check 3: agreement across sampler seeds (job 407535, 2026-11-21)

Source: `agreement/summary.md`. For each repaired minutia in the region, *support* is the number of the other 2
sampler seeds of the same network that reproduce it (10 px / 30°).

| Repaired minutiae | support 0 | 1 | 2 |
|---|---|---|---|
| E09 recovered | 4.5% | 9.7% | 85.9% |
| E09 invented | 28.0% | 29.9% | 42.2% |
| E22 recovered | 4.2% | 9.1% | 86.8% |
| E22 invented | 26.6% | 29.0% | 44.4% |

- **Most invented minutiae are not random.** About 28% of invented minutiae appear in only one seed and could be
  voted out. But 42–44% reappear in all three: they are systematic hallucinations, which no consensus over sampler
  seeds can remove.
- **Clean minutiae missed by every seed:** 16.7% (E09) / 17.1% (E22) are systematic misses. Another 20% are
  recovered by only one or two seeds.

| Mean F1 per print | one seed | best-agreeing seed ("pick") | 2-of-3 vote set | best seed in hindsight |
|---|---|---|---|---|
| E09 | 0.744 | 0.746 | 0.756 (P 0.765, R 0.752) | 0.771 |
| E22 | 0.747 | 0.749 | 0.757 (P 0.764, R 0.755) | 0.772 |

- **Pick** gains only +0.002 (E09 [−0.000, 0.004], E22 [0.001, 0.004]).
- **The 2-of-3 vote** gains about +0.011 and mostly removes inventions, but it is a set of minutiae, not an image.
  Turning it into an image (for example a pixel mean of k samples, which the CCDF sampler's `k` already does) is a
  separate test, to be tuned on val.
- **The best-of-3 in hindsight** (+0.026) is the most any selection among 3 samples can reach.

### Check 1 and smoothing (job 407536, 2026-11-21 06:19–07:12, exit 0)

**Ceiling** (v3 test, clean print in, same mask, seed-0 nets):

| | F1 | precision | recall | ridge in mask |
|---|---|---|---|---|
| E09 ceiling | 0.872 | 0.873 | 0.875 | 0.998 |
| E22 ceiling | 0.859 | 0.860 | 0.861 | 0.997 |
| E09 real repair (9 runs) | 0.744 | | | 0.943 |

Even with nothing missing, the network's output is almost pixel-faithful (ridge fidelity 0.998), yet F1 is only
about 0.87: MINDTCT moves or drops minutiae when the image changes very slightly. The real repairs sit about 0.12
below that ceiling. That gap is what better inpainting could close; the last 0.13 is the network's re-rendering plus
the extractor's instability. A clean-vs-perturbed-clean MINDTCT run (no network) would separate those two parts.

**Gabor smoothing: rejected on val.** All 16 settings lower val F1, by 0.06 to 0.19. With the blend at 1 (full
replacement) the loss is 0.12 to 0.19. Invented minutiae rise from 17.6 to 22–32 per print, missed ones from 17.0
to 21–32, and ridge fidelity falls from 0.946 to 0.74–0.92 (`sweep.csv`). `selected.json` = raw, so test was not
smoothed and evaluate.py was not run. The likely cause: the Gabor output follows an idealised orientation and
period field, so ridge endings and bifurcations shift beyond 10 px / 30° or disappear, and MINDTCT already enhances
internally. This post-processing does not work in this form.

### Preliminary: k-sample combination and noise floor (`ensemble.py`, `job_ensemble.sh`, 2026-11-21)

These are not tuned on val. Every variant is reported and none is selected. The samples are E27's sampler seeds
r0–r2 for all 3 training seeds, plus new r3 and r4 for training seed 0 (job 408151, E27's sample.py with
`--root` = this folder). The combinations are the pixel mean or median of the samples, inside the mask only:
outside it every sample is identical (checked). Jobs: 408151 (r3, r4 samples), 408152 (k ≤ 3: combine, scores,
evaluate.py), 408153 (k = 5, evaluate, analyse → `ensemble_results.md`, `ensemble_bootstrap.csv`).

**Noise floor** (no network): the clean print changed only inside the mask, scored against itself:

| change in mask | F1 | ridge in mask |
|---|---|---|
| Gaussian noise, sd 2 grey levels | 0.916 | 0.9998 |
| JPEG q95 round trip | 0.929 | 0.9999 |
| Gaussian blur, sd 0.5 px | 0.861 | 0.9986 |
| ceiling: E09 / E22 with the clean print in | 0.872 / 0.859 | 0.998 / 0.997 |

MINDTCT alone loses 7–14% of F1 to changes no one would see. The network's re-rendering of a clean print costs
about as much as a 0.5 px blur. So the ceiling (about 0.87) is set by the extractor, and the real gap is ceiling →
repair (about 0.12).

**k ≤ 3 (mean over the 3 training seeds; single sample = E27's 9 runs):**

| | F1 E09 | F1 E22 | ridge E09 | ridge E22 |
|---|---|---|---|---|
| single sample | 0.7442 | 0.7465 | 0.9426 | 0.9427 |
| mean2 | 0.7465 | 0.7472 | 0.9440 | 0.9440 |
| mean3 | 0.7471 | 0.7473 | 0.9445 | 0.9445 |
| median3 | 0.7472 | 0.7481 | 0.9443 | 0.9443 |

Combining images gains only +0.001 to +0.003 F1, far less than the 2-of-3 vote on the minutiae sets (+0.011): the
pixel mean does not remove the invented minutiae that a vote would.

**Complete (jobs 408151–408153, all exit 0, finished 2026-11-21 20:11).** Source: `ensemble_results.md`,
`ensemble_bootstrap.csv`. The table shows combination − single sample of the same networks (hierarchical bootstrap
95% CI); k = 5 uses training seed 0 only, so it has no training-seed variation.

| | net rescue E09 | E22 | ridge E09 | E22 | F1 E09 | E22 |
|---|---|---|---|---|---|---|
| mean3 | +0.33 [−0.61, 1.42] | +0.06 [−0.76, 0.87] | +0.0020 | +0.0018 | +0.0029 [0.001, 0.005] | +0.0009 [−0.001, 0.003] |
| median3 | +0.19 [−0.57, 0.98] | +0.09 [−0.65, 0.84] | +0.0018 | +0.0016 | +0.0030 [0.001, 0.005] | +0.0016 [−0.000, 0.004] |
| mean5 | +0.92 [−0.00, 1.90] | +0.02 [−1.01, 1.09] | +0.0023 | +0.0021 | +0.0053 [0.003, 0.007] | +0.0030 [0.001, 0.005] |
| median5 | +1.17 [0.22, 2.15] | −0.30 [−1.23, 0.70] | +0.0022 | +0.0019 | +0.0040 [0.002, 0.006] | +0.0047 [0.003, 0.007] |

Ceiling net rescue: E09 6.28, E22 6.70 (the clean print itself scores 7.45).
- **Ridge fidelity** rises consistently, by +0.0015 to +0.0023.
- **F1** rises with k: about +0.003 at k = 3 and +0.003 to +0.005 at k = 5. That is still below the seed spread
  (about 0.006) and well below the 2-of-3 vote on minutiae (+0.011).
- **Net rescue** is noise. E09 median5 is +1.2 [0.2, 2.1], but E22 median5 is −0.3, and both come from one training
  seed.

Reading: there is a weak, consistent signal that more samples help F1 and fidelity, with no reliable identity
effect. A proper test would pick k and the rule on val, then use all 3 training seeds at k = 5 on test.

**E28 test sets, minutiae F1** (same metric, for the cross-experiment summary): HPO winner r07_b100k seeds 0–2:
0.7436 / 0.7394 / 0.7392 (mean 0.741, below the lowest of E09's 9 runs, 0.742). E02 + tuned sampler (one_t1)
seeds 0–2: 0.7477 / 0.7475 / 0.7462 (mean 0.747).

**k-sample combination, final (jobs 408151–408153, 2026-11-21; `ensemble_results.md`, `ensemble_bootstrap.csv`).**
Combination minus a single sample of the same network, hierarchical bootstrap 95% CI. k = 2, 3: 3 training seeds;
k = 5: training seed 0 only, so its interval has no training-seed variation.

| | net rescue (pts) | ridge | minutiae F1 |
|---|---|---|---|
| E09 mean3 | +0.33 [−0.61, 1.42] | +0.0020 | +0.0029 [0.0013, 0.0045] |
| E09 mean5 / median5 | +0.92 [0.00, 1.90] / +1.17 [0.22, 2.15] | +0.0023 / +0.0022 | +0.0053 / +0.0040 |
| E22 mean3 / median3 | +0.06 / +0.09 (CIs ±0.8) | +0.0018 / +0.0016 | +0.0009 / +0.0016 (CIs include 0) |
| E22 mean5 / median5 | +0.02 / −0.30 (CIs ±1.0) | +0.0021 / +0.0019 | +0.0030 / +0.0047 |

Every combination raises ridge fidelity by about +0.002. Minutiae F1 rises with k: about +0.003 at k = 3 and about
+0.004 to +0.005 at k = 5. Neither comes close to the 2-of-3 minutiae vote (+0.011): averaging pixels is not the
vote. Net rescue does not move reliably: E09's k = 5 intervals just exclude 0, but E22's k = 5 changes are −0.3 to
+0.0, with one training seed each. That points to noise.

**Ceiling net rescue:** E09 6.28, E22 6.70 points, against 7.45 for the clean print itself and about 5.5 for the
real repairs. Even a perfect re-render of the clean print gains only about 1 point over today's repairs, so net
rescue has little headroom left for any repair method.
