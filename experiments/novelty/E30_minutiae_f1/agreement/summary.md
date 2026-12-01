# E30 check 3: minutiae agreement across sampler seeds (v3 test, E27's repairs)

## Repaired minutiae by support (number of the other 2 seeds that reproduce them)

model     label  support_0  support_1  support_2  share_0  share_1  share_2
  E09  invented      56303      60158      84915    0.280    0.299    0.422
  E09 recovered      23880      51590     458350    0.045    0.097    0.859
  E22  invented      53510      58481      89362    0.266    0.290    0.444
  E22 recovered      22327      48649     464717    0.042    0.091    0.868

## Clean minutiae by how many of the 3 seeds recover them

model  recovered_by      n  share
  E09             0  40612  0.167
  E09             1  24344  0.100
  E09             2  25952  0.107
  E09             3 152524  0.627
  E22             0  41568  0.171
  E22             1  22764  0.094
  E22             2  24371  0.100
  E22             3 154729  0.636

## Mean F1 per print

model  f1_r0  f1_r1  f1_r2  f1_mean  f1_pick  f1_oracle  f1_vote  precision_vote  recall_vote
  E09 0.7451 0.7427 0.7447   0.7442   0.7457     0.7705   0.7560          0.7649       0.7521
  E22 0.7466 0.7459 0.7469   0.7465   0.7489     0.7715   0.7573          0.7643       0.7552

## Pick (best-agreeing seed) minus a random seed, hierarchical bootstrap 95% CI

model  pick_minus_seed_mean      lo     hi
  E09                0.0016 -0.0003 0.0036
  E22                0.0024  0.0012 0.0036
