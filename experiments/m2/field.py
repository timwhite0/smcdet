"""M2 (NGC 7089): the cluster's definition, read by experiments/messier_shared.

Coordinates are (row, col) pixel coordinates of the SDSS frame, with (0, 0)
the corner of the first pixel. Rectangles are (row0, row1, col0, col1).
"""

NAME = "M2"

# survey files, under the folder SMCDET_SURVEY_DATA
SDSS_RUN, SDSS_CAMCOL, SDSS_FIELD = 2583, 2, 136  # r band
HUBBLE_FILE = "hlsp_acsggct_hst_acs-wfc_ngc7089_r.rdviq.cal.adj.zpt"

# The target (chosen 2026-12-13 from the catalog and the pipeline's masks,
# before any image pixel in it was read). Frozen: nothing is fitted, tuned or
# inspected inside it or within regions.GAP pixels of it. It contains the
# 100 x 100 region of earlier work on this frame (EARLIER_REGION; the BLISS
# case study case_studies/spatial_tiling/m2), which results are also scored on.
TARGET = (630, 742, 298, 410)  # 112 x 112
EARLIER_REGION = (630, 730, 310, 410)  # 100 x 100
# the detection map shows the central 64 x 64 pixels of the earlier work's
# region, which hold no masked pixel (paper_figures.py maps)
MAP_REGIONS = ((648, 712, 328, 392),)

# development windows, outside the target and its gap: one sparser and one
# denser than the target (catalog stars with V < 24 per square pixel: 0.155
# and 0.362, against 0.221 in the target)
DEV = dict(
    dense=(1040, 1152, 256, 368),  # 112 x 112
    sparse=(1016, 1128, 400, 512),  # 112 x 112
)

# The cluster's centre in the frame: the median position of the catalog's
# stars with V < 19 (row 924.0, col 213.3).
CENTRE = (924.0, 213.3)

# Model fitting leaves out the pixels within 200 pixels of the centre, where
# the catalog has more than 0.3 stars with V < 24 per square pixel (the
# target has 0.22), and frees the fluxes of stars with V < 21 in the first
# pass (M71: 23). Both keep the number of free fluxes near 10,000; the fits
# solve a dense system in them. Chosen from the catalog alone.
FIT_EXCLUDE = (*CENTRE, 200.0)
FIRST_PASS_FREE_V = 21.0

# The density falls steeply with distance from the centre, so the prior of a
# region is fitted from stars at the region's own distances (fit_prior.py).
PRIOR_CENTRE = CENTRE

DETECTION_MAG = 24.0  # stars brighter than this are the objects of inference

# The sampler's PSF patch reaches 8 pixels (the fitted model's reaches 16);
# the light between the two is part of the fixed light (regions_data.py).
PSF_RADIUS = 8

# The configuration of the reported runs: M71's (tile 16, image padding 4,
# latent padding 8, 25 histories x 200 particles, Poisson count prior) with
# 128 slots per 16 x 16 tile, for 58 expected stars per tile in the target
# (about 95 in its densest tile). The dense window (115 per tile, 180 in its
# densest) has 208.
OFFICIAL = "S128H_t16_i4_l8_k25m200_pois"
FIRST_OFFICIAL = "S128H_t16_i4_l8_k50m50"  # binomial, until 2026-12-15

# What the reported runs read (study.py looks these up): the prior and pixel
# model with the target's local density and background (fit_local.py official),
# the synthetic images (final_eval.py) and the target's dataset (target_eval.py).
# The runs of 2026-12-11 to 12-14 read params_r, final_syn_<k> and
# new_real_target under FIRST_OFFICIAL; those of 2026-12-15 and 12-16 read
# params_r_official, rerun_syn_<k> and rerun_real_target.
PARAMS, SYNTHETIC, TARGET_DATA = "params_refit_official", "refit_syn", "refit_real_target"  # fmt: skip
# The rerun of 2026-12-17 (the preparation's light on masked pixels; the
# model and the field-wide prior are as fitted before, so PRIOR_PARAMS stays
# params_r) writes its other files under these names (messier_shared/cluster.py).
TARGET_PREPARED, DEV_PREFIX, SEMI_DATA = "refit_prepared_target", "refit_real_", "refit_semi_target"  # fmt: skip
# region of the count confusion matrix: 4 x 4 pixels hold about as many of
# M2's stars (3.4 expected) as 8 x 8 hold of M71's (2.2)
COUNT_REGION = 4
# the target's prior, as fitted (fit_prior.py); target_eval.py checks it
TARGET_PRIOR = dict(counts_rate=0.2279, flux_lower=0.2512, noise_c=0.0329)
REGION_CONFIG = dict(dense="S208H_t16_i4_l8_k50m50")
