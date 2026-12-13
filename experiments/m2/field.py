"""M2 (NGC 7089): the cluster's definition, read by experiments/messier_shared.

Coordinates are (row, col) pixel coordinates of the SDSS frame, with (0, 0)
the corner of the first pixel. Rectangles are (row0, row1, col0, col1).
"""

NAME = "M2"

# survey files, under the folder SMCDET_SURVEY_DATA
SDSS_RUN, SDSS_CAMCOL, SDSS_FIELD = 2583, 2, 136  # r band
HUBBLE_FILE = "hlsp_acsggct_hst_acs-wfc_ngc7089_r.rdviq.cal.adj.zpt"

# The target and the development windows are not chosen yet. Until TARGET is
# set, the shared code only reads the frame, masks and catalog: fitting,
# dataset building and the sampler refuse to run.
TARGET = None
DEV = {}

DETECTION_MAG = 24.0  # provisional (M71's); set when the prior is fitted
