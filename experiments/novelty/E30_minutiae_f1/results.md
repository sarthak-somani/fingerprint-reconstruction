# E30: minutiae F1 diagnostics and Gabor smoothing (v3 test)

Smoothing chosen on v3 val (sweep.csv, selected.json): `raw` = null; val F1 0.7524 vs raw 0.7524 (mean of E09 / E22). Test touched once, with that setting.

## Means over E27's 9 runs per model (ceiling: one run, clean print in)

| model | variant | f1 | precision | recall | invented | missed | ridge |
|---|---|---|---|---|---|---|---|
| E09 | raw | 0.7442 | 0.7430 | 0.7499 | 18.7396 | 18.2836 | 0.9426 |
| E22 | raw | 0.7465 | 0.7443 | 0.7533 | 18.7375 | 18.1093 | 0.9427 |
| E09 | ceiling (clean in) | 0.8723 | 0.8728 | 0.8747 | 9.7915 | 9.6851 | 0.9982 |
| E22 | ceiling (clean in) | 0.8590 | 0.8602 | 0.8607 | 10.5385 | 10.5972 | 0.9966 |

## Smoothed - raw, hierarchical bootstrap 95% CI (supported when the interval excludes 0)

_no smoothing selected_

## F1 by contaminant (pooled over the 9 runs)

| model | variant | lotion | mehendi | oil | pressure | sanitizer | scar |
|---|---|---|---|---|---|---|---|
| E09 | raw | 0.6903 | 0.7037 | 0.7682 | 0.8089 | 0.7798 | 0.7192 |
| E22 | raw | 0.6953 | 0.7076 | 0.7736 | 0.8057 | 0.7778 | 0.7239 |

## evaluate.py headline, seed-0 runs

| run | variant | rescued | broken | net_rescue_pts | gate | fmr_delta_hi_pts | ridge |
|---|---|---|---|---|---|---|---|
| E09_s0_r0 | raw | 79 | 21 | 4.8576 | pass | -0.0771 | 0.9428 |
| E22_s0_r0 | raw | 92 | 22 | 5.8626 | pass | -0.0838 | 0.9426 |
