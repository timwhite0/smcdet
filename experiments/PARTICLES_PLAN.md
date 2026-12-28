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
