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

# development windows, outside the target and its gap
DEV = dict(
    dense=(896, 1216, 1908, 2020),  # 320 x 112
    sparse=(1240, 1320, 1744, 2016),  # 80 x 272
)

DETECTION_MAG = 24.0  # stars brighter than this are the objects of inference

# the sampler configuration of the paper's results (study.CONFIGS): tile 16,
# image padding 4, latent padding 8, 40 slots per tile, 50 histories x 50
# particles, 10 sweeps, one history per group
OFFICIAL = "S40H_t16_i4_l8_k50m50"
