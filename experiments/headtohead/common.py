"""Shared setup for the head-to-head experiment."""

import os
import pickle

import torch
from omegaconf import OmegaConf

from smcdet.cells import TileLayout
from smcdet.tempered import PixelModel

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(overrides=(), name=None):
    """Load config.yaml, or the file named by `name` or the H2H_CONFIG
    environment variable (e.g. config32.yaml), plus dotlist overrides."""
    name = name or os.environ.get("H2H_CONFIG", "config.yaml")
    cfg = OmegaConf.load(os.path.join(HERE, name))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    for k in cfg.paths:
        cfg.paths[k] = os.path.normpath(os.path.join(HERE, cfg.paths[k]))
    return cfg


def load_params(cfg):
    with open(cfg.paths.params, "rb") as f:
        return pickle.load(f)


def make_layout(cfg):
    return TileLayout(**cfg.layout)


def make_pixel_model(params):
    return PixelModel(
        background=params["background"],
        adu_per_nmgy=params["adu_per_nmgy"],
        psf_params=params["psf_params"],
        psf_radius=params["psf_radius"],
        noise_additive=params["noise_additive"],
        noise_multiplicative=params["noise_multiplicative"],
    )


def flux_kwargs(cfg, params):
    return dict(
        flux_alpha=params["flux_alpha"],
        flux_lower=cfg.prior.flux_lower,
        flux_upper=params["flux_upper"],
    )


def smc_kwargs(cfg):
    s = cfg.smc
    return dict(
        locs_stdev=s.locs_stdev,
        fluxes_stdev=s.fluxes_stdev,
        num_sweeps=s.num_sweeps,
        ess_threshold_prop=s.ess_threshold_prop,
        max_iters=s.max_iters,
        flux_proposal=s.flux_proposal,
        prior_proposal_prob=s.prior_proposal_prob,
    )


def detections(locs, fluxes, threshold, region_dim):
    """Detected sources (flux above threshold, inside the image) as a flat list.

    Args:
        locs [N, d, 2], fluxes [N, d]

    Returns:
        dict with particle [n_det] (int), locs [n_det, 2], fluxes [n_det], and
        the number of particles N
    """
    inside = ((locs > 0) & (locs < region_dim)).all(-1)
    mask = inside & (fluxes > threshold)
    particle, slot = torch.nonzero(mask, as_tuple=True)
    return dict(
        particle=particle.int().cpu(),
        locs=locs[particle, slot].cpu(),
        fluxes=fluxes[particle, slot].cpu(),
        num_particles=locs.shape[0],
    )
