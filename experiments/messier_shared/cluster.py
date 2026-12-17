"""Which cluster the shared code is working on.

A cluster is a folder (experiments/m71, experiments/m2) holding

    field.py    the cluster's definition: survey files, target and
                development windows, magnitude limits, official configuration
    data/       fitted models and datasets (untracked)
    results/    sampler runs, scores and figures (untracked)
    logs/

The folder is, in order: the one given to use() (the scripts kept in a
cluster's folder name their own); the environment variable SMCDET_CLUSTER;
the current directory, if it holds a field.py (the shared tools are run from
a cluster's folder). It is looked up when first needed, so importing the
shared modules does not require one.

The downloaded SDSS files and Hubble catalogs of all clusters are in one
folder, set by the environment variable SMCDET_SURVEY_DATA.
"""

import importlib.util
import os

SURVEY_DATA = os.environ.get("SMCDET_SURVEY_DATA", "/data/scratch/twhit/m71")

_root = None
_field = None


def _has_field(path):
    return os.path.isfile(os.path.join(path, "field.py"))


def use(path):
    """Work on the cluster in this folder (before anything has used another)."""
    global _root
    path = os.path.abspath(path)
    if not _has_field(path):
        raise FileNotFoundError(f"no field.py in {path}")
    if _root is not None and _root != path:
        raise RuntimeError(f"already working on {_root}; cannot switch to {path}")
    _root = path


def root():
    """The cluster's folder."""
    global _root
    if _root is None:
        env = os.environ.get("SMCDET_CLUSTER")
        if env:
            use(env)
        elif _has_field(os.getcwd()):
            _root = os.getcwd()
        else:
            raise RuntimeError(
                "no cluster selected: run from a cluster's folder (one holding a "
                "field.py, such as experiments/m71) or set SMCDET_CLUSTER to it"
            )
    return _root


def field():
    """The cluster's definition (its field.py, as a module)."""
    global _field
    if _field is None:
        spec = importlib.util.spec_from_file_location("messier_field", os.path.join(root(), "field.py"))  # fmt: skip
        _field = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_field)
    return _field


def target():
    """The cluster's target rectangle (row0, row1, col0, col1). Raises if it
    has not been chosen: nothing is fitted, built or sampled before then."""
    t = getattr(field(), "TARGET", None)
    if t is None:
        raise RuntimeError(f"the target of {field().NAME} is not set in {os.path.join(root(), 'field.py')}")  # fmt: skip
    return tuple(t)


# Files a refit of the model writes under new names, so that the earlier
# fit's files stay as they were: a cluster's field.py may name
#   PRIOR_PARAMS     the field-wide prior and pixel model (fit_prior.py)
#   TARGET_PREPARED  the target prepared with them (target_eval.py)
#   DEV_PREFIX       the development windows' datasets, <prefix><window>
#   SEMI_DATA        the target's semi-synthetic image (semi_synthetic.py)
_NAMES = dict(
    PRIOR_PARAMS="params_r",
    TARGET_PREPARED="new_real_target",
    DEV_PREFIX="new_real_",
    SEMI_DATA="semi_target",
)


def named(what):
    """The cluster's name for one of the files above (its field.py's, or the
    first fit's)."""
    return getattr(field(), what, _NAMES[what])


def data(*parts):
    return os.path.join(root(), "data", *parts)


def results(*parts):
    return os.path.join(root(), "results", *parts)


def logs(*parts):
    return os.path.join(root(), "logs", *parts)


def survey(*parts):
    return os.path.join(SURVEY_DATA, *parts)


def sdss_files(band="r"):
    """Paths of the SDSS frame, PSF and mask files of the cluster's field."""
    run, camcol, fld = field().SDSS_RUN, field().SDSS_CAMCOL, field().SDSS_FIELD
    d = survey(str(run), str(camcol), str(fld))
    return dict(
        frame=os.path.join(d, f"frame-{band}-{run:06d}-{camcol}-{fld:04d}.fits"),
        psfield=os.path.join(d, f"psField-{run:06d}-{camcol}-{fld:04d}.fits"),
        fpm=os.path.join(d, f"fpM-{run:06d}-{band}{camcol}-{fld:04d}.fits"),
    )


def hubble_file():
    return survey(field().HUBBLE_FILE)
