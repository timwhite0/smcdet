"""Divide-and-conquer SMC over a grid of tiles (Lindsten et al., 2017).

Leaves: one tempered SMC run per tile, batched. A leaf owns the slots of its
tile's block (see smcdet/cells.py) and also has auxiliary padding slots over
neighboring blocks. It sees only its own core pixels, so every pixel enters
exactly one leaf likelihood.

Merges: sibling populations are paired (after an independent random permutation
of each) and bridged with tempered SMC on the joint state (all slots of both
children) with target

    pi_tau(z) ∝ p(z) * [prod_c p(x_c | z_c)]^(1 - tau) * p(x_parent | z_parent)^tau.

At tau = 0 this is exactly the product of the children's targets, because the
cell prior factorizes over slots; so the paired particles need no initial
weight. z_c is all of child c's slots (own and padding). z_parent excludes
padding slots that now lie inside the parent's own blocks: at tau = 1 those
slots carry no information and are discarded, which marginalizes them out.
Padding slots that still point outside the parent are kept as the parent's
padding.

With naive=True a merge instead applies the tau = 0 -> 1 importance weight in a
single step and resamples, with no MCMC (the "D0" baseline).
"""

import time
from dataclasses import dataclass, field

import torch

from smcdet.cells import Rect
from smcdet.prior import CellPrior
from smcdet.tempered import PixelTerm, TemperedSMC, crop


@dataclass
class NodeBatch:
    """A batch of B nodes of the divide-and-conquer tree with N particles each.

    kinds and the drop rule must be identical across the batch; pad_blocks and
    tiles may differ (they name different tiles in the same roles).
    """

    tiles: list  # B frozensets of tiles owned by each node
    windows: list  # B Rects: pixels seen by each node
    kinds: list  # d strings, "own" or "pad"
    pad_blocks: list  # B lists of d tiles (None for own slots)
    low: torch.Tensor  # [B, d, 2]
    high: torch.Tensor  # [B, d, 2]
    locs: torch.Tensor  # [B, N, d, 2]
    fluxes: torch.Tensor  # [B, N, d]
    diagnostics: list = field(default_factory=list)

    def select(self, idx):
        return NodeBatch(
            tiles=[self.tiles[i] for i in idx],
            windows=[self.windows[i] for i in idx],
            kinds=self.kinds,
            pad_blocks=[self.pad_blocks[i] for i in idx],
            low=self.low[idx],
            high=self.high[idx],
            locs=self.locs[idx],
            fluxes=self.fluxes[idx],
            diagnostics=self.diagnostics,
        )


def _term(image, windows, slot_mask, a, b):
    return PixelTerm(
        image=torch.stack([crop(image, r) for r in windows]),
        origin=torch.tensor([[r.h0, r.w0] for r in windows]).float(),
        slot_mask=slot_mask,
        a=a,
        b=b,
    )


def _ess(logw):
    return (2 * logw.logsumexp(-1) - (2 * logw).logsumexp(-1)).exp()


def run_leaves(image, layout, pixel_model, flux_kwargs, num_particles, smc_kwargs):
    tiles = layout.tiles
    slots = [layout.own_slots(t) + layout.pad_slots(t) for t in tiles]
    kinds = slots[0].per_slot("kinds")
    for s in slots:
        if s.per_slot("kinds") != kinds:
            raise ValueError("leaves must share the same slot structure")
    lows, highs = zip(*[s.low_high() for s in slots])
    prior = CellPrior(torch.stack(lows), torch.stack(highs), **flux_kwargs)
    windows = [layout.core(t) for t in tiles]
    term = _term(image, windows, torch.ones(prior.num_slots, dtype=torch.bool), 0, 1)

    start = time.perf_counter()
    smc = TemperedSMC(prior, pixel_model, [term], num_particles, **smc_kwargs)
    locs, fluxes = smc.run()
    diag = dict(
        stage="leaves",
        seconds=time.perf_counter() - start,
        num_iters=smc.num_iters,
        log_normalizing_constant=smc.log_normalizing_constant.tolist(),
    )
    return NodeBatch(
        tiles=[frozenset([t]) for t in tiles],
        windows=windows,
        kinds=kinds,
        pad_blocks=[
            [b if k == "pad" else None for k, b in zip(kinds, s.per_slot("blocks"))]
            for s in slots
        ],
        low=prior.low,
        high=prior.high,
        locs=locs,
        fluxes=fluxes,
        diagnostics=[diag],
    )


def _bounding(r1, r2):
    r = Rect(min(r1.h0, r2.h0), max(r1.h1, r2.h1), min(r1.w0, r2.w0), max(r1.w1, r2.w1))
    if r.area != r1.area + r2.area or r1.intersect(r2).area != 0:
        raise ValueError("sibling windows must tile a rectangle")
    return r


def merge(
    A,
    Bn,
    image,
    pixel_model,
    flux_kwargs,
    num_particles,
    smc_kwargs,
    naive=False,
    label="merge",
):
    """Merge two batches of sibling nodes elementwise (A[b] with Bn[b])."""
    nb = len(A.tiles)
    N = num_particles
    dA, dB = len(A.kinds), len(Bn.kinds)
    kinds = A.kinds + Bn.kinds
    tiles = [A.tiles[b] | Bn.tiles[b] for b in range(nb)]
    pad_blocks = [A.pad_blocks[b] + Bn.pad_blocks[b] for b in range(nb)]
    drop = [
        [k == "pad" and pb in tiles[b] for k, pb in zip(kinds, pad_blocks[b])]
        for b in range(nb)
    ]
    if any(drop[b] != drop[0] for b in range(nb)):
        raise ValueError("drop rule must be identical across the batch")
    drop = torch.tensor(drop[0])
    keep = ~drop
    windows = [_bounding(A.windows[b], Bn.windows[b]) for b in range(nb)]

    # pair the two (equally weighted) populations after random permutations
    pa = torch.stack([torch.randperm(N) for _ in range(nb)])
    pb = torch.stack([torch.randperm(N) for _ in range(nb)])
    locs = torch.cat(
        [
            torch.gather(A.locs, 1, pa[..., None, None].expand(-1, -1, dA, 2)),
            torch.gather(Bn.locs, 1, pb[..., None, None].expand(-1, -1, dB, 2)),
        ],
        dim=2,
    )
    fluxes = torch.cat(
        [
            torch.gather(A.fluxes, 1, pa[..., None].expand(-1, -1, dA)),
            torch.gather(Bn.fluxes, 1, pb[..., None].expand(-1, -1, dB)),
        ],
        dim=2,
    )

    low = torch.cat([A.low, Bn.low], dim=1)
    high = torch.cat([A.high, Bn.high], dim=1)
    prior = CellPrior(low, high, **flux_kwargs)
    mask_A = torch.cat([torch.ones(dA), torch.zeros(dB)]).bool()
    terms = [
        _term(image, A.windows, mask_A, 1, -1),
        _term(image, Bn.windows, ~mask_A, 1, -1),
        _term(image, windows, keep, 0, 1),
    ]

    start = time.perf_counter()
    smc = TemperedSMC(
        prior, pixel_model, terms, N, init_state=(locs, fluxes), **smc_kwargs
    )
    # ESS of the one-step (tau = 0 -> 1) importance weights, for diagnostics
    smc.locs, smc.fluxes = locs.clone(), fluxes.clone()
    smc.tau = torch.zeros(nb)
    smc._recompute()
    slope = smc._loglik_slope()
    initial_ess = (_ess(slope) / N).tolist()
    if naive:
        smc.weights = slope.softmax(-1)
        smc._resample()
        smc.num_iters = 0
        out_locs, out_fluxes = smc.locs, smc.fluxes
    else:
        out_locs, out_fluxes = smc.run()
    diag = dict(
        stage=label,
        seconds=time.perf_counter() - start,
        num_iters=smc.num_iters,
        initial_ess_prop=initial_ess,
        num_slots=prior.num_slots,
        num_dropped=int(drop.sum()),
    )

    return NodeBatch(
        tiles=tiles,
        windows=windows,
        kinds=[k for k, d in zip(kinds, drop.tolist()) if not d],
        pad_blocks=[
            [pb for pb, d in zip(pad_blocks[b], drop.tolist()) if not d]
            for b in range(nb)
        ],
        low=low[:, keep],
        high=high[:, keep],
        locs=out_locs[:, :, keep],
        fluxes=out_fluxes[:, :, keep],
        diagnostics=A.diagnostics + [diag],
    )


def run_dcsmc(
    image,
    layout,
    pixel_model,
    flux_kwargs,
    num_particles,
    naive=False,
    **smc_kwargs,
):
    """DC-SMC on a 2x2 grid of tiles: leaves, two horizontal merges (batched),
    then one vertical merge.

    Returns:
        locs [N, 72, 2], fluxes [N, 72] in the layout's global slot order, and
        a list of per-stage diagnostics
    """
    if layout.n != 2:
        raise NotImplementedError("run_dcsmc currently supports a 2x2 grid")
    args = (image, pixel_model, flux_kwargs, num_particles, smc_kwargs)
    leaves = run_leaves(
        image, layout, pixel_model, flux_kwargs, num_particles, smc_kwargs
    )
    # layout.tiles is row-major: (0,0), (0,1), (1,0), (1,1)
    halves = merge(
        leaves.select([0, 2]), leaves.select([1, 3]), *args, naive=naive, label="level1"
    )
    root = merge(
        halves.select([0]), halves.select([1]), *args, naive=naive, label="level2"
    )
    if any(k != "own" for k in root.kinds):
        raise RuntimeError("padding slots survived the final merge")
    if root.locs.shape[2] != layout.global_slots().num_slots:
        raise RuntimeError("root does not have the global slot count")
    # slot order at the root is TL, TR, BL, BR own slots = layout.global_slots()
    low, _ = layout.global_slots().low_high()
    if not torch.equal(root.low[0].cpu(), low.cpu()):
        raise RuntimeError("root slot order differs from layout.global_slots()")
    return root.locs[0], root.fluxes[0], root.diagnostics
