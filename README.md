### Probabilistic stellar cataloging with sequential Monte Carlo

`smcdet` draws posterior samples of star catalogs (the number of stars and each star's location and flux) from astronomical images of crowded fields. The image is divided into tiles, and a tempered sequential Monte Carlo sampler is run on each tile in a checkerboard order, conditional on the tiles already sampled. The output is a set of catalogs of the whole image, from which credible intervals for any quantity of interest can be computed.

This repository holds the sampler and the code for the experiments of the accompanying manuscript, *Spatially Autoregressive Sequential Monte Carlo for Probabilistic Stellar Cataloging*: synthetic images, and a region of the globular cluster M71 imaged by the Sloan Digital Sky Survey (SDSS), with a Hubble Space Telescope catalog of the same field as the reference.

#### Installation

The code requires Python 3.12 or later. The experiments expect a GPU.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone `smcdet`
```
git clone git@github.com:timwhite0/smcdet.git
```

3. Create and activate a virtual environment
```
cd smcdet
uv venv .venv
source .venv/bin/activate
```

4. Install dependencies
```
uv sync
```

#### Repository structure

| Path | Contents |
|---|---|
| `smcdet/` | The package. `checkerboard.py` holds the checkerboard sampler (`run_checkerboard`); `tempered.py` the tempered SMC sampler run on each tile, with its pixel model and Metropolis–Hastings moves; `cells.py` the layout of source slots; `prior.py` and `distributions.py` the catalog prior and flux distributions. |
| `experiments/messier_shared/` | Code shared by the globular-cluster experiments: it does not depend on which cluster is analyzed (see below). |
| `experiments/m71/` | The M71 experiments of the manuscript: the cluster's definition (`field.py`) and the scripts that record how its model and sampler settings were chosen. |
| `tests/` | Unit tests. Run them with `python -m pytest tests`. |
| `manuscript/` | The LaTeX source of the manuscript. |

A cluster is a folder that holds a `field.py`, which names its SDSS field and Hubble catalog, its target region and development regions, and its sampler configuration. The scripts of `experiments/messier_shared/` are run from a cluster's folder (or with the environment variable `SMCDET_CLUSTER` set to it), for example

```
cd experiments/m71
python ../messier_shared/run_sampler.py DATASET --gpu 0
```

The main scripts of `experiments/messier_shared/`, in the order they are used:

| Script | Purpose |
|---|---|
| `cluster.py` | Finds the cluster's folder and reads its `field.py`. |
| `regions.py` | The regions of the SDSS frame: the target, the pixels used for fitting and for checking the fits. |
| `fit_first_pass.py`, `fit_pixel_model.py`, `fit_prior.py` | Fit the pixel model (PSF, background, noise), the conversion from Hubble magnitudes to the SDSS r band, and the catalog prior, on pixels outside the target. `truth.py` applies the conversion to the Hubble catalog. |
| `regions_data.py` | Build the datasets: real regions and synthetic images drawn from the fitted model. |
| `study.py` | The sampler configurations. `study.OFFICIAL` names the one used for the cluster's reported results. |
| `run_sampler.py` | Run the sampler on one or more datasets. |
| `evaluate.py`, `score_runs.py`, `padding_study.py`, `real_eval.py` | Score the runs (calibration, source counts, precision and recall) for synthetic images and for real regions. |
| `paper_figures.py` | Draw the manuscript's figures. |

Datasets, results and figures are written in the cluster's folder under `data/`, `results/` and `results/figures/`, which are not tracked.

#### Data

The experiments use public data, which are not included in the repository. For M71:

- the SDSS frame of run 6895, camera column 3, field 52 (the calibrated `frame` files, the `fpM` masks and the `psField` file);
- the catalog of NGC 6838 (M71) from the ACS Survey of Galactic Globular Clusters, a Hubble Space Telescope treasury program.

Set the environment variable `SMCDET_SURVEY_DATA` to the folder that holds them, with the SDSS files under `6895/3/52/` and the Hubble catalog at the top level.

#### License

MIT; see `LICENSE.md`.
