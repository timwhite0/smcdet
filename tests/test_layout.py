"""Tests for the conditional (checkerboard) window/padding rule in cells.py.

The rule: when tile k is sampled given the processed tiles, every source that
can put light into its pixel window W (i.e., lies within the PSF reach r of a
pixel of W) must be fixed (a processed tile's), owned by tile k, or a padding
source. Otherwise the likelihood of W is misspecified.
"""

import itertools
import math

import pytest
import torch

from smcdet.cells import Rect, TileLayout, _disjoint_union, _largest_remainder
from smcdet.checkerboard import checkerboard_color
from smcdet.tempered import PixelModel

from test_tempered import M71

LAYOUTS = [
    TileLayout(region_dim=16, tile_dim=8, pad=4, slots_per_core=8),
    TileLayout(region_dim=24, tile_dim=8, pad=4, slots_per_core=8),  # 3x3 tiles
    TileLayout(region_dim=4, tile_dim=2, pad=2, slots_per_core=2),
]
PARAMS = [(w, r, wp) for w in (0, 1, 2, 4) for r in (2, 4, 6) for wp in (None, 8)]


def _order(lay):
    return sorted(lay.tiles, key=lambda t: checkerboard_color(*t))


def _stages(lay, w, r, wp):
    """Yield (tile, processed, window, pads) along the checkerboard order."""
    wp = r if wp is None else wp
    order = _order(lay)
    for k, t in enumerate(order):
        processed = order[:k]
        window = lay.cond_window(t, processed, w, wp)
        pads = lay.cond_pad_slots(t, processed, window, r)
        yield t, processed, window, pads


def _in(rect, h, w):
    return rect.h0 <= h < rect.h1 and rect.w0 <= w < rect.w1


@pytest.mark.parametrize("lay", LAYOUTS, ids=["16x16", "24x24", "4x4"])
@pytest.mark.parametrize("w,r,wp", PARAMS)
def test_every_source_lighting_the_window_is_modeled(lay, w, r, wp):
    """Points on a fine grid of the latent region: if a source there can light
    a window pixel, it must lie in a processed block, the own block, or a
    padding cell."""
    lr = lay.latent_rect
    step = 0.25
    hs = torch.arange(lr.h0 + step / 2, lr.h1, step)
    for t, processed, window, pads in _stages(lay, w, r, wp):
        _, mask = lay.window_mask(window)
        pixels = [
            (h, ww)
            for h in range(lay.region_dim)
            for ww in range(lay.region_dim)
            if any(_in(x, h, ww) for x in window)
        ]
        assert len(pixels) == int(mask.sum())
        for qh, qw in itertools.product(hs.tolist(), hs.tolist()):
            fh, fw = math.floor(qh), math.floor(qw)
            lights = any(abs(fh - h) <= r and abs(fw - ww) <= r for h, ww in pixels)
            if not lights:
                continue
            ok = (
                any(_in(lay.block(p), qh, qw) for p in processed)
                or _in(lay.block(t), qh, qw)
                or any(_in(x, qh, qw) for x in pads.rects)
            )
            assert ok, (t, processed, (qh, qw))


@pytest.mark.parametrize("lay", LAYOUTS, ids=["16x16", "24x24", "4x4"])
@pytest.mark.parametrize("w,r,wp", PARAMS)
def test_padding_is_disjoint_and_only_over_unprocessed_blocks(lay, w, r, wp):
    for t, processed, window, pads in _stages(lay, w, r, wp):
        rects = pads.rects
        for a, b in itertools.combinations(rects, 2):
            assert a.intersect(b).area == 0
        for x, u in zip(rects, pads.blocks):
            assert u != t and u not in processed
            assert lay.block(u).contains(x)
            assert lay.block(t).intersect(x).area == 0
        # slot counts: every cell has a slot; the total per block is within
        # 1/2 of area * density, plus at most one per cell raised to one slot
        assert all(n >= 1 for n in pads.counts)
        for u in set(pads.blocks):
            cells = [
                (x, n) for x, n, b in zip(rects, pads.counts, pads.blocks) if b == u
            ]
            exact = sum(x.area * lay.density for x, _ in cells)
            got = sum(n for _, n in cells)
            assert exact - 0.5 - 1e-9 <= got <= exact + 0.5 + len(cells) + 1e-9
        # the window lies inside the image and contains the core
        for x in window:
            assert lay.image_rect.contains(x)
        assert window[0].contains(lay.core(t))


@pytest.mark.parametrize("lay", LAYOUTS, ids=["16x16", "24x24", "4x4"])
def test_last_tile_needs_no_padding(lay):
    *_, (t, processed, window, pads) = _stages(lay, 2, 4, None)
    assert len(processed) == len(lay.tiles) - 1
    assert pads.num_slots == 0


def test_windows_and_padding_16x16_by_hand():
    """Hand-checked geometry for w = 2, r = 4, w_processed = 4."""
    lay = LAYOUTS[0]
    stages = list(_stages(lay, 2, 4, None))
    tl, bl, br, tr = stages
    assert tl[0] == (0, 0) and bl[0] == (1, 0) and br[0] == (1, 1)
    assert tr[0] == (0, 1)
    # first tile: core + 2, clipped; padding = (core + 6) n each other block
    assert tl[2] == (Rect(0, 10, 0, 10),)
    assert dict(zip(tl[3].rects, tl[3].counts)) == {
        Rect(-4, 8, 8, 14): 9,
        Rect(8, 14, -4, 8): 9,
        Rect(8, 14, 8, 14): 5,  # 36 px * 1/8 = 4.5, rounded half up
    }
    # second tile: + 4 rows into the processed top-left tile
    assert bl[2] == (Rect(6, 16, 0, 10), Rect(4, 8, 0, 8))
    assert set(bl[3].blocks) == {(0, 1), (1, 1)}
    # last tile: core + 2 plus 4 px into each processed block
    assert tr[2][0] == Rect(0, 10, 6, 16)
    assert tr[3].num_slots == 0


def test_window_mask():
    lay = LAYOUTS[0]
    bb, mask = lay.window_mask((Rect(8, 16, 0, 8), Rect(4, 8, 0, 8)))
    assert bb == Rect(4, 16, 0, 8)
    assert mask.all()
    bb, mask = lay.window_mask((Rect(0, 8, 8, 16), Rect(8, 12, 4, 8)))
    assert bb == Rect(0, 12, 4, 16)
    assert int(mask.sum()) == 64 + 16
    assert not mask[0, 0] and mask[8, 0] and mask[0, 4]


def test_disjoint_union_random():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        rects = []
        for _ in range(int(torch.randint(1, 5, (1,), generator=g))):
            h0, w0 = torch.randint(-5, 10, (2,), generator=g).tolist()
            dh, dw = torch.randint(1, 8, (2,), generator=g).tolist()
            rects.append(Rect(h0, h0 + dh, w0, w0 + dw))
        out = _disjoint_union(rects)
        for a, b in itertools.combinations(out, 2):
            assert a.intersect(b).area == 0
        pts = {
            (h, w) for x in rects for h in range(x.h0, x.h1) for w in range(x.w0, x.w1)
        }
        assert sum(x.area for x in out) == len(pts)
        for x in out:
            assert all(
                (h, w) in pts for h in range(x.h0, x.h1) for w in range(x.w0, x.w1)
            )


def test_largest_remainder():
    assert _largest_remainder([4.5]) == [5]
    assert _largest_remainder([1.0, 4.5]) == [1, 5]
    assert _largest_remainder([0.3, 0.3, 0.3]) == [1, 0, 0]
    assert _largest_remainder([2.0, 3.0]) == [2, 3]


def _rate_mismatch(lay, pm, w, r, pad_reach):
    """Max |global rate - modeled rate| over window pixels, over all stages,
    with padding computed for reach ``pad_reach``."""
    torch.manual_seed(0)
    g = lay.global_slots()
    low, high = g.low_high()
    locs = low + torch.rand(low.shape) * (high - low)  # dense: every slot used
    fluxes = torch.rand(low.shape[0]) * 50 + 1
    blocks = g.per_slot("blocks")
    worst = 0.0
    order = _order(lay)
    for k, t in enumerate(order):
        processed = order[:k]
        window = lay.cond_window(t, processed, w, r)
        pads = lay.cond_pad_slots(t, processed, window, pad_reach)
        win, mask = lay.window_mask(window)
        h, ww = win.h1 - win.h0, win.w1 - win.w0
        origin = torch.tensor([[win.h0, win.w0]]).float()
        full = pm.render(locs[None, None], fluxes[None, None], origin, h, ww)[0, 0]
        keep = [
            i
            for i, b in enumerate(blocks)
            if b in processed
            or b == t
            or any(_in(x, *locs[i].tolist()) for x in pads.rects)
        ]
        keep = torch.tensor(keep)
        part = pm.render(
            locs[keep][None, None], fluxes[keep][None, None], origin, h, ww
        )[0, 0]
        worst = max(worst, (full - part)[mask].abs().max().item())
    return worst


@pytest.mark.parametrize("w,r", [(0, 2), (2, 3), (4, 4)])
def test_window_rate_matches_global_rate(w, r):
    """End to end: with the PSF truncated at radius r, the expected image in
    the window computed from (fixed processed sources + own sources + the
    global catalog's sources that fall in padding cells) equals the expected
    image of the full global catalog. Negative control: padding computed for
    a shorter reach leaves light unexplained."""
    lay = LAYOUTS[0]
    pm = PixelModel(**{**M71, "psf_radius": r})
    assert _rate_mismatch(lay, pm, w, r, r) < 1e-2
    assert _rate_mismatch(lay, pm, w, r, r - 1) > 1.0
