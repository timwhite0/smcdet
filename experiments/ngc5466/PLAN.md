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
