# Fewer particles for M71 and M2: plan fixed before the runs (2026-12-28)

Question: can M71 and M2 use 25 x 100 or 50 x 50 (2,500 catalogs) in place
of the reported 25 x 200 (5,000)? Approved by the user 2026-12-28.

Runs: the 32 synthetic images of each cluster (`refit_syn_<k>`), sampler
seed 0 as in the 25 x 200 runs, configurations
`S40H_t16_i4_l8_{k25m100,k50m50}_pois` (M71) and
`S128H_t16_i4_l8_{k25m100,k50m50}_pois` (M2). Nothing else changes. No
target is run.

Deciding measures (four, fixed now), each compared image by image with
25 x 200, standard errors by bootstrap of images with the same resampled
images for both arms:

1. posterior / true count at magnitude 19-23;
2. 90% coverage of the count of 8 x 8 regions;
3. 90% coverage of the total flux of 8 x 8 regions;
4. 90% coverage (count and flux) in tiles of the first checkerboard colour
   sampled, grouped by the actual sampling order (coverage_by_colour.py).

Rule: a setting passes for a cluster if the count ratio rises by less than
0.01 and none of the coverage measures falls by more than two standard
errors of the paired difference. Everything else is reported, not decisive.
NGC 5466's tile grouping is redone the same way (no new runs).

## Log

### 2026-12-28: M71 (M2 still running)

Launched 13:14 when the GPUs fell idle; the 64 M71 runs finished by 14:56,
no errors. Scored with `padding_study.py score <config> --study final`;
paired bootstrap of the 32 images (2,000 resamples, same images in both
arms). Tiles of the first colour sampled are those with even row and even
column index (`checkerboard_color` = 0), as coverage_by_colour.py groups
them.

| measure | 25 x 200 | 25 x 100 | difference (se) | 50 x 50 | difference (se) |
|---|---|---|---|---|---|
| count ratio 19-23 | 1.034 | 1.041 | +0.007 (0.003) | 1.058 | +0.024 (0.003) |
| 90% coverage, count 8 x 8 | 0.902 | 0.911 | +0.009 (0.006) | 0.908 | +0.005 (0.005) |
| 90% coverage, flux 8 x 8 | 0.885 | 0.884 | -0.001 (0.008) | 0.882 | -0.002 (0.008) |
| first colour, count | 0.902 | 0.904 | +0.002 (0.012) | 0.908 | +0.006 (0.010) |
| first colour, flux | 0.857 | 0.842 | -0.016 (0.016) | 0.852 | -0.006 (0.016) |

Rule: 25 x 100 passes (count ratio rises 0.007 < 0.01; no coverage falls by
more than two standard errors). 50 x 50 fails on the count ratio (+0.024).
Not decisive: precision 0.584 / 0.578 / 0.566, recall 0.604 / 0.602 / 0.596,
minutes per image 23.7 / 12.5 / 12.4.

NGC 5466 regrouped (no new runs): the tile class that failed for 50 x 50
(count -0.027 (0.009), flux -0.027 (0.009)) is the first colour sampled, so
the earlier verdicts stand: 25 x 100 passes (first colour -0.008 (0.009)
count, -0.016 (0.010) flux), 50 x 50 fails.
