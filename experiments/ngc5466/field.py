"""NGC 5466: the cluster's definition, read by experiments/messier_shared.

Coordinates are (row, col) pixel coordinates of the SDSS frame, with (0, 0)
the corner of the first pixel. Rectangles are (row0, row1, col0, col1).
"""

NAME = "NGC5466"

# survey files, under the folder SMCDET_SURVEY_DATA
SDSS_RUN, SDSS_CAMCOL, SDSS_FIELD = 4623, 1, 324  # r band
HUBBLE_FILE = "hlsp_acsggct_hst_acs-wfc_ngc5466_r.rdviq.cal.adj.zpt"

# The target (chosen 2026-12-20 from the catalog's positions and the SDSS
# database's frame geometry, before the frame was downloaded; confirmed
# against the pipeline's masks before any image pixel in it was read).
# Frozen: nothing is fitted, tuned or inspected inside it or within
# regions.GAP pixels of it.
TARGET = (888, 1128, 1064, 1304)  # 240 x 240
# development windows, outside the target and its gap, chosen from the
# catalog's positions and the masks: the densest and the sparsest 112 x 112
# squares available (catalog stars with V < 24.2 per square pixel: 0.063 and
# 0.028, against 0.036 in the target)
DEV = dict(
    dense=(744, 856, 992, 1104),  # 112 x 112
    sparse=(952, 1064, 784, 896),  # 112 x 112
)

# The cluster's centre in the frame: the median position of the catalog's
# stars with V < 19. The density falls with distance from it (0.064 to 0.028
# over the Hubble coverage), so the prior of a region is fitted from stars at
# the region's own distances (fit_prior.py), as for M2.
CENTRE = (860.5, 1043.9)
PRIOR_CENTRE = CENTRE

# Model fitting leaves out the analysis pixels at columns below about 1004
# (a disc centred far to the left, so its edge is nearly a straight line; it
# bulges at most 8 columns over the rows used). The image model fitted on
# all analysis pixels described the right part well and the left part badly
# (held-out pixels, psf_row_check.py of the first fit: noise term 0.021 and
# chi2/n 1.08 at columns >= 1004, against 0.072 and 1.53 below 1000, where
# the field's brightest giants sit), and the one noise term fitted to both
# (0.047) would be twice too large for the right part, which borders the
# target on two sides. Decided from pixels outside the target only; the
# first fit is kept in data/archive_fit_all.
FIT_EXCLUDE = (846.0, -4000.0, 5004.0)

DETECTION_MAG = 24.0  # stars brighter than this are the objects of inference

# The configuration of the reported runs, fixed before the frame was read:
# M71's (tile 16, image padding 4, latent padding 8, 40 slots per tile, 25
# histories x 200 particles, 10 sweeps, Poisson count prior). The target
# expects about 9.5 stars per tile, M71's 8.4.
OFFICIAL = "S40H_t16_i4_l8_k25m200_pois"
FIRST_OFFICIAL = (
    OFFICIAL  # there was no earlier configuration (padding_study.py asks for the name)
)

# What the reported runs read (study.py looks these up): the prior and pixel
# model with the target's local density and background (fit_local.py
# official), the synthetic images (final_eval.py) and the target's dataset
# (target_eval.py).
PARAMS, SYNTHETIC, TARGET_DATA = "params_r_official", "final_syn", "real_target"
# the target's prior, as fitted (fit_local.py official); target_eval.py checks it
TARGET_PRIOR = dict(counts_rate=0.0369, flux_lower=0.2512, noise_c=0.0278)

# The catalog's positions are moved to where this image has them before any
# scoring (truth.position_offset): the first pass measured the image's stars
# 0.20 rows and 0.42 columns from the catalog's positions, outside the
# target. Set after the target was first scored (see PLAN.md); the sampler
# does not use the catalog's positions, so no run changed.
TRUTH_OFFSET = True
