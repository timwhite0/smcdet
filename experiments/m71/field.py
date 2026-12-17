"""M71 (NGC 6838): the cluster's definition, read by experiments/messier_shared.

Coordinates are (row, col) pixel coordinates of the SDSS frame, with (0, 0)
the corner of the first pixel. Rectangles are (row0, row1, col0, col1).
"""

NAME = "M71"

# survey files, under the folder SMCDET_SURVEY_DATA
SDSS_RUN, SDSS_CAMCOL, SDSS_FIELD = 6895, 3, 52  # r band
HUBBLE_FILE = "hlsp_acsggct_hst_acs-wfc_ngc6838_r.rdviq.cal.adj.zpt"

# The target. Frozen: nothing is fitted, tuned or inspected inside it or
# within regions.GAP pixels of it.
TARGET = (900, 1220, 1728, 1888)  # 320 x 160
# two 64 x 64 parts of the target without a masked pixel, above and below
# its saturated stars, for the detection map (paper_figures.py maps)
MAP_REGIONS = ((945, 1009, 1774, 1838), (1118, 1182, 1774, 1838))
MAP_LABELS = ("Above the saturated stars", "Below the saturated stars")

# development windows, outside the target and its gap
DEV = dict(
    dense=(896, 1216, 1908, 2020),  # 320 x 112
    sparse=(1240, 1320, 1744, 2016),  # 80 x 272
)

DETECTION_MAG = 24.0  # stars brighter than this are the objects of inference

# the sampler configuration of the paper's results (study.CONFIGS): tile 16,
# image padding 4, latent padding 8, 40 slots per tile, 25 histories x 200
# particles, 10 sweeps, one history per group, Poisson count prior
OFFICIAL = "S40H_t16_i4_l8_k25m200_pois"
FIRST_OFFICIAL = "S40H_t16_i4_l8_k50m50"  # binomial, until 2026-12-15

# What the reported runs read (study.py looks these up): the prior and pixel
# model with the target's local density and background (fit_local.py official),
# the synthetic images (final_eval.py) and the target's dataset (target_eval.py).
# The runs of 2026-12-11 to 12-14 read params_r, final_syn_<k> and
# new_real_target under FIRST_OFFICIAL; those of 2026-12-15 and 12-16 read
# params_r_official, rerun_syn_<k> and rerun_real_target.
PARAMS, SYNTHETIC, TARGET_DATA = "params_refit_official", "refit_syn", "refit_real_target"  # fmt: skip
# The refit of 2026-12-17 (a wider mask around saturated pixels, a PSF that
# depends on the row, the preparation's light on masked pixels) writes its
# other files under these names (messier_shared/cluster.py); the earlier
# fit's intermediate files are kept in data/archive_2026-12-17.
PRIOR_PARAMS, TARGET_PREPARED = "params_refit", "refit_prepared_target"
DEV_PREFIX, SEMI_DATA = "refit_real_", "refit_semi_target"

# Pixels within 20 steps of a saturated pixel are left out of every fit and
# of the likelihood (regions.masked; the default is 10). With 10, the model
# over-predicted the light just outside the masks of the target's three
# saturated stars; 20 is twice that, not tuned.
SAT_MASK = 20

# The PSF's core depends on the star's frame row (pixfit.RowCore): three
# shape terms, each a quadratic in the row over the rows the analysis pixels
# span, constant beyond them. psf_row_check.py scores it on the two parts of
# the analysis pixels that "split" separates (columns below the first value,
# and from the second on).
PSF_ROW = dict(degree=2, rows=(820, 1340), split=(1968, 1972))

# the target's prior, as fitted; target_eval.py checks it
TARGET_PRIOR = dict(counts_rate=0.0327, flux_lower=0.2512, noise_c=0.0207)

# light of stars fainter than the limit, in counts per pixel per star per
# pixel above it (messier_shared/fit_local.py): the fitted slope (-1.4 in the
# first fit, -7.6 in the refit of 2026-12-17) is negative, which starlight
# cannot be, and predicts held-out squares no better than no term at all, so
# the background carries no such term
FAINT_LIGHT_SLOPE = 0.0

# model fitting (messier_shared/fit_first_pass.py, fit_pixel_model.py)
# first guess of a star's SDSS flux over 10^((22.5 - V) / 2.5): the scale
# fitted in 2024 over SDSS's calibration (the default is 1)
FLUX_GUESS_SCALE = 241.008056640625 / 204.54912
# where the pipeline's PSF is taken as the empirical PSF's starting value
# (the default is the target's centre)
PSF_START = (1000, 1800)

# How the stored fits were made, with the scripts of messier_shared run from
# this folder:
#   fit_first_pass.py
#   fit_pixel_model.py --guess-law LAW
#   psf_row_check.py                     (the refit)
#   fit_prior.py
# First fit (2026-12-09): LAW was the conversion of an earlier fit of the
# pixel model (kept as the "colour_law" entry of data/pixel_model_world.pkl),
# not the first pass's, which is the default. Rerun this way, the three
# scripts reproduced the stored files (checked 2026-12-13).
# Refit (2026-12-17): LAW was the first fit's conversion,
# data/archive_2026-12-17/colour_law.json.
