# NGC 5466: plan fixed before the target is read (2026-12-20)

Purpose: a third cluster, with a density close to M71's and little dust, run
through the same pipeline as M71 and M2 with the settings fixed in advance
and the target run once.

## Target

Frame 4623 / 1 / 324 (r band). Target rows 888-1128, columns 1064-1304
(240 x 240). Chosen from the Hubble catalog's positions and the SDSS
database's frame geometry before the frame was downloaded, then confirmed
against the pipeline's masks (no saturated pixel, 2.4% masked). No pixel of
the target or of the 20 pixels around it is read until step 6, except by
the preparation of the target's dataset itself.

## Steps

1. First pass and pixel model, outside the target (`fit_first_pass.py`,
   `fit_pixel_model.py`).
2. Prior (`fit_prior.py`), with stars weighted by distance from the centre
   as for M2; local density and background (`fit_local.py`).
3. Checks of the fit on held-out pixels and stand-in squares.
4. 32 synthetic images of 64 x 64 (`final_eval.py`).
5. A practice run on a development window (112 x 112) of the real image.
6. One run on the target, scored with `real_eval.py`.

## Decision rules, fixed now

- Sampler: M71's configuration (`S40H_t16_i4_l8_k25m200_pois`). Changes are
  allowed only on evidence from synthetic images or the development
  windows, never from the target, and are recorded here. Runtime on a
  64 x 64 synthetic image must not exceed M71's (about 24 minutes).
- PSF patch radius: 16 unless synthetic images show a shorter one is as
  accurate.
- Row-dependent PSF: only if it predicts held-out pixels better than the
  single PSF in both halves of the analysis pixels, by more than two
  standard errors in each (M71's check, `psf_row_check.py`).
- Background density term: kept only if its slope is positive and it
  predicts held-out squares better than no term (M71's rule).
- Mask around saturated pixels: the default, 10.
- Truth: the "law" conversion fitted on this image. Scoring: the
  manuscript's criteria (counts by magnitude, coverage of 8 x 8 regions,
  matching at 0.5 pixel and 0.5 magnitude).
- The target is run once. If that run fails for a technical reason (crash,
  memory), it is rerun with the same settings and that is recorded.

## Log of decisions and deviations

(added as the work proceeds)

- 2026-12-20. Row-dependent PSF: the check failed in both halves (gain in
  held-out log-likelihood per 1,000 pixels -2.2, se 1.9, and -2.0, se 0.4).
  Single PSF kept.
- 2026-12-20. Background density term: slope +42 counts per star per pixel,
  and it predicts held-out 112 x 112 squares better than no term (rms error
  0.34 against 1.87 counts). Kept, as for M2.
- 2026-12-20. Deviation: the image model is refitted on the analysis pixels
  at columns >= 1004 only (FIT_EXCLUDE in field.py gives the reason). The
  first fit, on all analysis pixels, is in data/archive_fit_all. The prior
  still uses the stars of the whole Hubble coverage outside the target.
- 2026-12-20. Refit on columns >= 1004: noise term 0.028 (0.047 before),
  held-out standardised residuals sd 1.03. Conversion r - V = 0.190 - 0.420
  (V - I), 144 stars. Target prior: density 0.0369, background 100.39.
- 2026-12-20. Launched: 32 synthetic images (GPUs 0-5) and practice runs on
  the dense and sparse development windows (GPUs 6, 7), all with the
  planned configuration and PSF patch radius 16.
- 2026-12-20. Synthetic images (32): 90% coverage 0.906 for counts and
  0.901 for flux; count ratio by magnitude within 4%; 17.6 minutes per image
  (M71: 24). No setting changed.
- 2026-12-20. Practice runs on the real image. Dense window: count ratio
  19-23 1.02 (0.03), 90% coverage 0.84 (counts) and 0.81 (flux), total flux
  2.4% (0.9%) above the catalog's, slot cap reached in 1.3% of one tile's
  draws. Sparse window: 1.13 (0.11), 0.89, 0.81, flux +3.3% (2.8%). Nothing
  here calls for a change of settings; the target is run as planned.
- 2026-12-20. Target launched once: real_target, the planned configuration,
  seed 0, batches of 25 tiles (memory), GPU 0.
- 2026-12-20. Target run finished: 17,110 s (4 h 45 min), peak 5.6 GB,
  slot cap reached in at most 0.06% of a tile's draws. Run once.
- 2026-12-20. Deviation, in the scoring only, made after the target was
  first scored. The first score showed precision and recall far below the
  synthetic images' (0.19 against 0.31). The cause: the catalog's positions
  are 0.46 pixel from the image's (first pass, outside the target: -0.20
  rows, -0.42 columns; M71 and M2: below 0.1), which the fits allowed for
  but the scoring catalog did not, and matching allows 0.5 pixel. The
  scoring catalog is now moved by the first pass's offset (TRUTH_OFFSET in
  field.py, truth.position_offset). The sampler does not use catalog
  positions, so no run changed; the fits were not redone. First score
  (logs/before_offset): count ratio 19-23 0.980, 90% coverage 0.854
  (counts) and 0.774 (flux), precision 0.188, recall 0.187. With the
  offset: 0.981 (0.015), 0.863 (0.013), 0.833 (0.014), 0.293, 0.291; total
  flux 0.996 (0.007) of the catalog's. The datasets' original reference
  stars are in data/datasets/truth_before_offset.
- 2026-12-20. Practice windows rescored the same way. Dense: 1.03 (0.02),
  0.857, 0.863, precision 0.227, recall 0.234. Sparse: 1.13 (0.11), 0.862,
  0.831, 0.325, 0.369.

## Fewer particles (approved by the user 2026-12-20, exploratory)

25 x 100 and 50 x 50 (2,500 catalogs each) against the reported 25 x 200,
everything else unchanged: the same 32 synthetic images and seed, the two
practice windows, and the target (the user: "You can run it on the real
target tonight as well"). The 25 x 200 target run stays the reported
result; these target runs are exploratory and are disclosed as such.
Rule fixed before the runs: a setting is as good if its count ratio at
magnitude 19-23 on synthetic images rises by less than 0.01 and no coverage
figure worsens by more than two standard errors of the paired difference.
- 2026-12-21. Fewer particles, results. Synthetic images (32, paired with
  25 x 200; differences with paired bootstrap se): 25 x 100: count ratio
  19-23 1.022 against 1.017 (+0.004, se 0.002); 90% coverage 0.901 counts
  (-0.004, se 0.006), 0.896 flux (-0.005, se 0.007); no coverage figure
  worse by more than two se. PASSES the rule. 50 x 50: count ratio 1.025
  (+0.007, se 0.002); 90% flux coverage 0.889 (-0.012, se 0.006), and in
  one of the four tile classes 90% coverage falls by 0.027 (se 0.009) for
  both counts and flux. FAILS the rule (coverage), narrowly. Both lose
  0.006-0.008 in precision and recall. Runtime 9.2 minutes per image
  against 17.6. (Some twenty coverage figures were compared, so one
  two-se difference could be chance; the tile-class drop is three se.)
- 2026-12-21. Exploratory target runs (not the reported result): 25 x 100:
  count ratio 0.987 (0.016), 90% coverage 0.867 / 0.839, precision 0.291,
  recall 0.289, flux 0.997; 8,693 s, 2.8 GB. 50 x 50: 0.986 (0.016),
  0.860 / 0.831, 0.291, 0.291, 0.997; 8,754 s, 2.8 GB. Reported 25 x 200:
  0.981, 0.863 / 0.833, 0.293, 0.291, 0.996; 17,110 s, 5.6 GB.
- 2026-12-21. Practice windows (count ratio, 90% coverage counts / flux):
  dense 25 x 100 1.024, 0.868 / 0.890; 50 x 50 1.030, 0.863 / 0.863
  (25 x 200: 1.030, 0.857 / 0.863). Sparse 25 x 100 1.144, 0.841 / 0.785;
  50 x 50 1.141, 0.846 / 0.774 (25 x 200: 1.129, 0.862 / 0.831).
