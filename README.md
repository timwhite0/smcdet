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
| `experiments/m71region/` | The experiments of the manuscript (see below). |
| `tests/` | Unit tests. Run them with `python -m pytest tests`. |
| `manuscript/` | The LaTeX source of the manuscript. |

The main scripts of `experiments/m71region/`, in the order they are used:

| Script | Purpose |
|---|---|
| `regions.py`, `regions_data.py` | Define the regions of the SDSS frame and build the datasets: real regions and synthetic images drawn from the fitted model. |
| `pixfit.py`, `fit_prior.py`, `truth.py` | Fit the pixel model (PSF, background, noise) and the catalog prior, and convert Hubble magnitudes to the SDSS r band. |
| `study.py` | The sampler configurations. `study.OFFICIAL` names the one used for the manuscript's results. |
| `misspec_run.py` | Run the sampler on one or more datasets. |
| `evaluate.py`, `padding_study.py`, `real_eval.py` | Score the runs (calibration, source counts, precision and recall) for synthetic images and for real regions. |
| `paper_figures.py` | Draw the manuscript's figures. |

Datasets, results and figures are written under `experiments/m71region/` in `data/`, `results/` and `results/figures/`, which are not tracked.

#### Data

The M71 experiments use two public datasets, which are not included in the repository:

- the SDSS frame of run 6895, camera column 3, field 52 (the calibrated `frame` files, the `fpM` masks and the `psField` file);
- the catalog of NGC 6838 (M71) from the ACS Survey of Galactic Globular Clusters, a Hubble Space Telescope treasury program.

Set the environment variable `SMCDET_M71_DATA` to the folder that holds them, with the SDSS files under `6895/3/52/` and the Hubble catalog at the top level.

#### License

MIT; see `LICENSE.md`.
