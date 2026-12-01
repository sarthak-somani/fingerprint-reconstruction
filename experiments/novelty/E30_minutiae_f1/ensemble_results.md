# E30 preliminary: k-sample combination, ceiling and noise floor (v3 test)

net = net rescue (points), ridge = ridge fidelity in the mask, f1 / precision / recall = minutiae in the region. Combinations are not tuned on val; all are shown. mean5 / median5: training seed 0 only.

| model | variant | runs | net | ridge | f1 | precision | recall |
|---|---|---|---|---|---|---|---|
| E09 | single sample (E27 runs) | 9 | 5.4532 | 0.9426 | 0.7442 | 0.7430 | 0.7499 |
| E09 | mean2 | 3 | 5.5835 | 0.9440 | 0.7465 | 0.7460 | 0.7518 |
| E09 | mean3 | 3 | 5.7789 | 0.9445 | 0.7471 | 0.7460 | 0.7528 |
| E09 | median3 | 3 | 5.6393 | 0.9443 | 0.7472 | 0.7456 | 0.7532 |
| E09 | mean5 | 1 | 6.0302 | 0.9451 | 0.7502 | 0.7488 | 0.7559 |
| E09 | median5 | 1 | 6.2814 | 0.9450 | 0.7488 | 0.7479 | 0.7545 |
| E09 | ceiling (clean print in) | 1 | 6.2814 | 0.9982 | 0.8723 | 0.8728 | 0.8747 |
| E22 | single sample (E27 runs) | 9 | 5.6114 | 0.9427 | 0.7465 | 0.7443 | 0.7533 |
| E22 | mean2 | 3 | 5.5835 | 0.9440 | 0.7472 | 0.7457 | 0.7533 |
| E22 | mean3 | 3 | 5.6672 | 0.9445 | 0.7473 | 0.7457 | 0.7537 |
| E22 | median3 | 3 | 5.6951 | 0.9443 | 0.7481 | 0.7460 | 0.7548 |
| E22 | mean5 | 1 | 5.7789 | 0.9448 | 0.7504 | 0.7490 | 0.7563 |
| E22 | median5 | 1 | 5.4439 | 0.9446 | 0.7520 | 0.7504 | 0.7581 |
| E22 | ceiling (clean print in) | 1 | 6.7002 | 0.9966 | 0.8590 | 0.8602 | 0.8607 |
| - | clean print itself | 0 | 7.4539 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| - | damaged print (no repair) | 0 | 0.0000 | 0.8264 | 0.5977 | 0.5770 | 0.6342 |
| - | noise floor: clean + noise2 in mask | 0 |  | 0.9998 | 0.9160 | 0.9171 | 0.9167 |
| - | noise floor: clean + blur0.5 in mask | 0 |  | 0.9986 | 0.8614 | 0.8645 | 0.8614 |
| - | noise floor: clean + jpeg95 in mask | 0 |  | 0.9999 | 0.9292 | 0.9312 | 0.9288 |

## Combination - single sample, same networks (hierarchical bootstrap 95% CI)

| model | variant | score | runs | minus_single | lo | hi |
|---|---|---|---|---|---|---|
| E09 | mean2 | net | 3 | 0.1267 | -0.8934 | 1.2100 |
| E09 | mean2 | ridge | 3 | 0.0015 | 0.0014 | 0.0016 |
| E09 | mean2 | f1 | 3 | 0.0024 | 0.0005 | 0.0042 |
| E09 | mean3 | net | 3 | 0.3285 | -0.6142 | 1.4238 |
| E09 | mean3 | ridge | 3 | 0.0020 | 0.0018 | 0.0021 |
| E09 | mean3 | f1 | 3 | 0.0029 | 0.0013 | 0.0045 |
| E09 | median3 | net | 3 | 0.1896 | -0.5677 | 0.9771 |
| E09 | median3 | ridge | 3 | 0.0018 | 0.0017 | 0.0019 |
| E09 | median3 | f1 | 3 | 0.0030 | 0.0013 | 0.0048 |
| E09 | mean5 | net | 1 | 0.9213 | -0.0000 | 1.8984 |
| E09 | mean5 | ridge | 1 | 0.0023 | 0.0022 | 0.0025 |
| E09 | mean5 | f1 | 1 | 0.0053 | 0.0034 | 0.0071 |
| E09 | median5 | net | 1 | 1.1718 | 0.2233 | 2.1496 |
| E09 | median5 | ridge | 1 | 0.0022 | 0.0021 | 0.0023 |
| E09 | median5 | f1 | 1 | 0.0040 | 0.0021 | 0.0059 |
| E22 | mean2 | net | 3 | -0.0241 | -0.8561 | 0.8096 |
| E22 | mean2 | ridge | 3 | 0.0013 | 0.0012 | 0.0014 |
| E22 | mean2 | f1 | 3 | 0.0007 | -0.0013 | 0.0027 |
| E22 | mean3 | net | 3 | 0.0593 | -0.7631 | 0.8747 |
| E22 | mean3 | ridge | 3 | 0.0018 | 0.0017 | 0.0019 |
| E22 | mean3 | f1 | 3 | 0.0009 | -0.0011 | 0.0030 |
| E22 | median3 | net | 3 | 0.0874 | -0.6514 | 0.8375 |
| E22 | median3 | ridge | 3 | 0.0016 | 0.0015 | 0.0017 |
| E22 | median3 | f1 | 3 | 0.0016 | -0.0003 | 0.0036 |
| E22 | mean5 | net | 1 | 0.0185 | -1.0050 | 1.0888 |
| E22 | mean5 | ridge | 1 | 0.0021 | 0.0020 | 0.0022 |
| E22 | mean5 | f1 | 1 | 0.0030 | 0.0012 | 0.0048 |
| E22 | median5 | net | 1 | -0.3044 | -1.2284 | 0.6979 |
| E22 | median5 | ridge | 1 | 0.0019 | 0.0018 | 0.0020 |
| E22 | median5 | f1 | 1 | 0.0047 | 0.0028 | 0.0065 |
