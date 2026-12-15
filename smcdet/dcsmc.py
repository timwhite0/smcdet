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


def _stack(nodes):
    """Concatenate single-structure NodeBatches into one batch."""
    kinds = nodes[0].kinds
    if any(n.kinds != kinds for n in nodes):
        raise ValueError("can only stack nodes with the same slot structure")
    return NodeBatch(
        tiles=[t for n in nodes for t in n.tiles],
        windows=[w for n in nodes for w in n.windows],
        kinds=kinds,
        pad_blocks=[p for n in nodes for p in n.pad_blocks],
        low=torch.cat([n.low for n in nodes]),
        high=torch.cat([n.high for n in nodes]),
        locs=torch.cat([n.locs for n in nodes]),
        fluxes=torch.cat([n.fluxes for n in nodes]),
    )


def _split(batch):
    return [batch.select([b]) for b in range(len(batch.tiles))]


def run_leaves(image, layout, pixel_model, flux_kwargs, num_particles, smc_kwargs):
    """One tempered SMC per tile, batched over tiles with the same slot
    structure. Returns ({tile: single-node NodeBatch}, [diagnostics])."""
    if getattr(layout, "count_prior", "binomial") == "poisson":
        raise ValueError("DC-SMC does not support a Poisson count prior")
    slots = {t: layout.own_slots(t) + layout.pad_slots(t) for t in layout.tiles}
    groups = {}
    for t in layout.tiles:
        groups.setdefault(tuple(slots[t].per_slot("kinds")), []).append(t)
    nodes, diags = {}, []
    for kinds, tiles in groups.items():
        kinds = list(kinds)
        lows, highs = zip(*[slots[t].low_high() for t in tiles])
        prior = CellPrior(torch.stack(lows), torch.stack(highs), **flux_kwargs)
        windows = [layout.core(t) for t in tiles]
        mask = torch.ones(prior.num_slots, dtype=torch.bool)
        term = _term(image, windows, mask, 0, 1)
        start = time.perf_counter()
        smc = TemperedSMC(prior, pixel_model, [term], num_particles, **smc_kwargs)
        locs, fluxes = smc.run()
        diags.append(
            dict(
                stage="leaves",
                num_nodes=len(tiles),
                seconds=time.perf_counter() - start,
                num_iters=smc.num_iters,
                num_slots=prior.num_slots,
                cost=dict(smc.cost),
                log_normalizing_constant=smc.log_normalizing_constant.tolist(),
            )
        )
        batch = NodeBatch(
            tiles=[frozenset([t]) for t in tiles],
            windows=windows,
            kinds=kinds,
            pad_blocks=[
                [
                    b if k == "pad" else None
                    for k, b in zip(kinds, slots[t].per_slot("blocks"))
                ]
                for t in tiles
            ],
            low=prior.low,
            high=prior.high,
            locs=locs,
            fluxes=fluxes,
        )
        for t, node in zip(tiles, _split(batch)):
            nodes[t] = node
    return nodes, diags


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
        num_nodes=nb,
        cost=dict(smc.cost),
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


def _drop_signature(A, Bn):
    """The merge's batching key: slot structures and drop pattern."""
    tiles = A.tiles[0] | Bn.tiles[0]
    kinds = A.kinds + Bn.kinds
    pads = A.pad_blocks[0] + Bn.pad_blocks[0]
    drop = tuple(k == "pad" and pb in tiles for k, pb in zip(kinds, pads))
    return (tuple(A.kinds), tuple(Bn.kinds), drop)


def merge_pairs(pairs, image, pixel_model, flux_kwargs, N, smc_kwargs, naive, label):
    """Merge a list of (A, B) single-node pairs, batching pairs that share a
    slot structure and drop pattern. Returns (merged nodes in order, diags)."""
    groups = {}
    for idx, (a, b) in enumerate(pairs):
        groups.setdefault(_drop_signature(a, b), []).append(idx)
    out, diags = [None] * len(pairs), []
    for idxs in groups.values():
        A = _stack([pairs[i][0] for i in idxs])
        Bn = _stack([pairs[i][1] for i in idxs])
        m = merge(
            A,
            Bn,
            image,
            pixel_model,
            flux_kwargs,
            N,
            smc_kwargs,
            naive=naive,
            label=label,
        )
        diags.append(m.diagnostics[-1])
        for i, node in zip(idxs, _split(m)):
            out[i] = node
    return out, diags


def run_dcsmc(
    image,
    layout,
    pixel_model,
    flux_kwargs,
    num_particles,
    naive=False,
    **smc_kwargs,
):
    """DC-SMC on an n x n grid of tiles.

    Leaves are merged pairwise along rows (adjacent columns), then along
    columns (adjacent rows), alternating until one node remains; an odd node
    at the end of a row or column is carried to the next level unmerged.
    Merges at a level are batched when they share a slot structure.

    Returns:
        locs [N, d, 2], fluxes [N, d] in the layout's global slot order
        (layout.global_slots()), and a list of per-stage diagnostics
    """
    args = (image, pixel_model, flux_kwargs, num_particles, smc_kwargs)
    leaves, diags = run_leaves(
        image, layout, pixel_model, flux_kwargs, num_particles, smc_kwargs
    )
    grid = [[leaves[(i, j)] for j in range(layout.n)] for i in range(layout.n)]
    level, axis = 0, 1  # 1: merge adjacent columns; 0: adjacent rows
    while len(grid) > 1 or len(grid[0]) > 1:
        if (axis == 1 and len(grid[0]) == 1) or (axis == 0 and len(grid) == 1):
            axis = 1 - axis
            continue
        level += 1
        if axis == 1:
            pairs = [
                (row[c], row[c + 1]) for row in grid for c in range(0, len(row) - 1, 2)
            ]
        else:
            pairs = [
                (grid[r][c], grid[r + 1][c])
                for r in range(0, len(grid) - 1, 2)
                for c in range(len(grid[0]))
            ]
        merged, d = merge_pairs(pairs, *args, naive=naive, label=f"level{level}")
        diags += d
        it = iter(merged)
        if axis == 1:
            grid = [
                [next(it) for _ in range(0, len(row) - 1, 2)]
                + ([row[-1]] if len(row) % 2 else [])
                for row in grid
            ]
        else:
            new = [[next(it) for _ in grid[0]] for _ in range(0, len(grid) - 1, 2)]
            if len(grid) % 2:
                new.append(grid[-1])
            grid = new
        axis = 1 - axis
    root = grid[0][0]

    if any(k != "own" for k in root.kinds):
        raise RuntimeError("padding slots survived the final merge")
    g = layout.global_slots()
    low, high = g.low_high()
    if root.locs.shape[2] != g.num_slots:
        raise RuntimeError("root does not have the global slot count")
    # map root slots to the global order; slots in the same cell are
    # exchangeable, so matching by cell bounds suffices
    pool = {}
    rl, rh = root.low[0].cpu(), root.high[0].cpu()
    for k in range(rl.shape[0]):
        pool.setdefault((tuple(rl[k].tolist()), tuple(rh[k].tolist())), []).append(k)
    order = []
    for k in range(low.shape[0]):
        key = (tuple(low[k].tolist()), tuple(high[k].tolist()))
        if not pool.get(key):
            raise RuntimeError(f"no root slot for global cell {key}")
        order.append(pool[key].pop(0))
    if any(pool.values()):
        raise RuntimeError("unmatched root slots")
    order = torch.tensor(order, device=root.locs.device)
    return root.locs[0][:, order], root.fluxes[0][:, order], diags
