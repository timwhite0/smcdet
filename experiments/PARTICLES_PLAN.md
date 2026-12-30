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

### 2026-12-29: M2

The 64 M2 runs finished 2026-12-28 23:08, no errors. Scored and compared as
for M71 (8 x 8 regions, as the plan fixed; first colour = even row and even
column tile index).

| measure | 25 x 200 | 25 x 100 | difference (se) | 50 x 50 | difference (se) |
|---|---|---|---|---|---|
| count ratio 19-23 | 1.014 | 1.021 | +0.007 (0.001) | 1.023 | +0.010 (0.001) |
| 90% coverage, count 8 x 8 | 0.899 | 0.895 | -0.004 (0.006) | 0.893 | -0.006 (0.005) |
| 90% coverage, flux 8 x 8 | 0.894 | 0.892 | -0.001 (0.007) | 0.890 | -0.004 (0.007) |
| first colour, count | 0.889 | 0.895 | +0.006 (0.013) | 0.893 | +0.004 (0.012) |
| first colour, flux | 0.900 | 0.867 | -0.033 (0.014) | 0.854 | -0.047 (0.017) |

Rule: both settings fail for M2, on the flux coverage of the tiles sampled
first (25 x 100 by 2.4 standard errors, 50 x 50 by 2.8); 50 x 50 is also at
the count-ratio limit. Not decisive: precision 0.288 / 0.284 / 0.282, recall
0.290 / 0.287 / 0.287, minutes per image 112 / 60 / 59.

Across clusters, 25 x 100: passes M71 and NGC 5466, fails M2. The flux
coverage of first-colour tiles falls in all three (M71 -0.016 (0.016),
NGC 5466 -0.016 (0.010), M2 -0.033 (0.014)). 50 x 50 fails all three. The
synthetic images of M71 and NGC 5466 share seeds and star positions, so
those two comparisons are not independent of each other.

### 2026-12-29: target runs at 25 x 100 for M71 and M2 (departure from the plan)

The plan said no target would be run. On 2026-12-29 the user asked for the
25 x 100 figures of all three clusters, synthetic and real, generating what
is missing, after being told that M71 and M2 had no 25 x 100 target run. So
one exploratory target run each is launched now, same command as the
reported runs except the configuration (`run_sampler.py refit_real_target
--config ..._k25m100_pois`, seed 0): M71's eighth target run, M2's fourth.
They are exploratory and do not replace the reported 25 x 200 runs; the
verdicts above were fixed before they were launched.

Result (2026-12-29, scored against Hubble as the reported runs; 25 x 200
first, then 25 x 100). M71: 90% coverage of counts 0.878 / 0.873, of flux
0.745 / 0.757; precision 0.565 / 0.560; recall 0.587 / 0.581; 5.4 / 2.8
hours. M2: counts 0.870 / 0.885, flux 0.844 / 0.818; precision 0.305 /
0.304; recall 0.285 / 0.284; 6.2 / 3.0 hours. One run each, so no standard
error for the differences. Figures: results/figures/real/ms_few_target_k25m100_*.
