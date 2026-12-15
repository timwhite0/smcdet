"""Cell-based latent layout shared by all samplers in the head-to-head study.

The image region is [0, H) x [0, W) (``region_dim`` for a square region, or
``region_shape`` = (H, W)), split into a grid of square tiles of side
``tile_dim``. The latent region extends ``pad`` pixels beyond the image on every
side. It is partitioned into one *block* per tile: the tile's core plus the
adjacent pieces of the outer ring. Each block is partitioned into rectangular
*cells*, and each cell holds a fixed number of source slots proportional to its
area (``slots_per_core / tile_dim**2`` slots per square pixel). Every slot is
uniform within its cell and has an independent flux, so the global prior is a
product over cells and therefore also a product over blocks/tiles. That is what
lets the reference sampler, DC-SMC, and the checkerboard target exactly the same
posterior.

Two slot priors are supported. By default (``on_rate`` is None) every slot is
a source with a flux from the flux prior, and cells must hold an integer number
of slots (``slots_per_core / tile_dim**2`` per square pixel). With ``on_rate``
(sources per square pixel), slots are spike-and-slab: a cell of area A gets
S = ceil(A * slots_per_core / tile_dim**2) slots, each "on" (a source) with
probability q = on_rate * A / S and otherwise of flux exactly 0, so the number
of sources in the cell is Binomial(S, q) with mean on_rate * A.

With ``count_prior="poisson"`` (and an ``on_rate``) the number of sources in a
cell is instead Poisson(on_rate * A), truncated at the cell's S slots, and
given the number every set of that many slots is equally likely to be the one
that is on. Cells are independent, so up to the truncation the sources are a
Poisson process of intensity ``on_rate`` on the latent region, whatever the
partition into cells (``Slots.truncation`` gives the probability lost to it).
The slots and their cells are the same as for the binomial prior; see
``smcdet.prior.CellPrior`` for the distribution.

Samplers that work on one tile at a time may add *padding* slots: extra slots
covering parts of other tiles' blocks within ``pad`` pixels of the tile's core.
Padding slots are auxiliary (they explain light from sources that the tile does
not own) and are discarded later; they are not part of the global model.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rect:
    h0: int
    h1: int
    w0: int
    w1: int

    @property
    def area(self):
        return max(self.h1 - self.h0, 0) * max(self.w1 - self.w0, 0)

    def intersect(self, other):
        return Rect(
            max(self.h0, other.h0),
            min(self.h1, other.h1),
            max(self.w0, other.w0),
            min(self.w1, other.w1),
        )

    def contains(self, other):
        return (
            self.h0 <= other.h0
            and other.h1 <= self.h1
            and self.w0 <= other.w0
            and other.w1 <= self.w1
        )


@dataclass(frozen=True)
class Slots:
    """A list of rectangles with slot counts, expanded to per-slot metadata.

    Attributes:
        rects: one Rect per cell
        counts: number of slots in each cell
        kinds: "own" or "pad" for each cell
        blocks: tile index (i, j) of the block each cell lies in
        on_probs: per-cell probability that a slot is on (spike-and-slab
            prior), or None if every slot is a source
        count_prior: "binomial" (slots are on independently) or "poisson"
            (the number of slots that are on in a cell is Poisson with mean
            counts x on_probs, truncated at counts)
    """

    rects: tuple
    counts: tuple
    kinds: tuple
    blocks: tuple
    on_probs: tuple = None
    count_prior: str = "binomial"

    @property
    def num_slots(self):
        return sum(self.counts)

    def low_high(self):
        """Return per-slot bounds as two [d, 2] float tensors."""
        low, high = [], []
        for r, n in zip(self.rects, self.counts):
            low += [[r.h0, r.w0]] * n
            high += [[r.h1, r.w1]] * n
        return torch.tensor(low).float(), torch.tensor(high).float()

    def per_slot(self, attr):
        out = []
        for v, n in zip(getattr(self, attr), self.counts):
            out += [v] * n
        return out

    def on_prob(self):
        """Per-slot on-probabilities as a [d] float tensor, or None.

        Not available for a Poisson count prior, whose slots are not
        independent: build the prior from ``prior_kwargs`` instead.
        """
        if self.count_prior == "poisson":
            raise ValueError(
                "the slots of a Poisson count prior are not independent: "
                "use Slots.prior_kwargs() to build the CellPrior"
            )
        return self._on_prob()

    def _on_prob(self):
        if self.on_probs is None:
            return None
        return torch.tensor(self.per_slot("on_probs")).float()

    def cell_index(self):
        """The index of each slot's cell (its position in ``rects``): [d] long."""
        out = []
        for c, n in enumerate(self.counts):
            out += [c] * n
        return torch.tensor(out, dtype=torch.long)

    def prior_kwargs(self):
        """The count-prior arguments of ``smcdet.prior.CellPrior`` for these
        slots, unbatched: ``on_prob`` [d] (None if every slot is a source) and,
        for a Poisson count prior, ``cell_index`` [d]."""
        out = dict(on_prob=self._on_prob())
        if self.count_prior == "poisson":
            out["cell_index"] = self.cell_index()
        return out

    def truncation(self):
        """Per cell, the probability that a Poisson count with the cell's mean
        (counts x on_probs) exceeds its number of slots: a tuple of floats."""
        if self.on_probs is None:
            raise ValueError("slots without on-probabilities have no count prior")
        out = []
        for n, q in zip(self.counts, self.on_probs):
            lam = torch.tensor(n * q, dtype=torch.float64)
            if lam <= 0:
                out.append(0.0)
                continue
            # P(N > n) = P(n + 1, lam), the regularized lower incomplete gamma
            k = torch.tensor(n + 1.0, dtype=torch.float64)
            out.append(float(torch.special.gammainc(k, lam)))
        return tuple(out)

    def __add__(self, other):
        if not self.rects:
            return other
        if not other.rects:
            return self
        if (self.on_probs is None) != (other.on_probs is None):
            raise ValueError("cannot combine spike-and-slab and plain slots")
        if self.count_prior != other.count_prior:
            raise ValueError("cannot combine slots with different count priors")
        return Slots(
            self.rects + other.rects,
            self.counts + other.counts,
            self.kinds + other.kinds,
            self.blocks + other.blocks,
            None if self.on_probs is None else self.on_probs + other.on_probs,
            self.count_prior,
        )


class TileLayout:
    def __init__(
        self,
        region_dim=16,
        tile_dim=8,
        pad=4,
        slots_per_core=8,
        region_shape=None,
        on_rate=None,
        count_prior="binomial",
    ):
        H, W = region_shape if region_shape is not None else (region_dim, region_dim)
        if H % tile_dim != 0 or W % tile_dim != 0:
            raise ValueError("region dimensions must be multiples of tile_dim")
        if pad > tile_dim:
            raise ValueError("pad must not exceed tile_dim")
        self.region_shape = (H, W)
        self.region_dim = H if H == W else None  # square regions only
        self.tile_dim = tile_dim
        self.pad = pad
        self.nh, self.nw = H // tile_dim, W // tile_dim
        self.n = self.nh if self.nh == self.nw else None  # square grids only
        self.density = slots_per_core / tile_dim**2
        self.on_rate = on_rate
        if on_rate is not None and on_rate > self.density:
            raise ValueError("on_rate exceeds the slot density (q > 1)")
        if count_prior not in ("binomial", "poisson"):
            raise ValueError("count_prior must be 'binomial' or 'poisson'")
        if count_prior == "poisson":
            if on_rate is None:
                raise ValueError("a Poisson count prior needs an on_rate")
            if on_rate >= self.density:
                # a cell's mean must be below its number of slots
                raise ValueError("on_rate must be below the slot density")
        self.count_prior = count_prior
        self.tiles = [(i, j) for i in range(self.nh) for j in range(self.nw)]

    def _num_slots(self, rect):
        n = rect.area * self.density
        if self.on_rate is not None:
            return max(1, math.ceil(n - 1e-9))
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"Cell {rect} has non-integer slot count {n}")
        return int(round(n))

    def _on_probs(self, rects, counts):
        if self.on_rate is None:
            return None
        return tuple(self.on_rate * r.area / n for r, n in zip(rects, counts))

    @property
    def image_rect(self):
        return Rect(0, self.region_shape[0], 0, self.region_shape[1])

    @property
    def latent_rect(self):
        p, (H, W) = self.pad, self.region_shape
        return Rect(-p, H + p, -p, W + p)

    def core(self, tile):
        i, j = tile
        td = self.tile_dim
        return Rect(i * td, (i + 1) * td, j * td, (j + 1) * td)

    def block(self, tile):
        """The tile's core plus adjacent pieces of the outer latent ring."""
        i, j = tile
        c, p = self.core(tile), self.pad
        return Rect(
            c.h0 - (p if i == 0 else 0),
            c.h1 + (p if i == self.nh - 1 else 0),
            c.w0 - (p if j == 0 else 0),
            c.w1 + (p if j == self.nw - 1 else 0),
        )

    def padded_core(self, tile):
        c, p = self.core(tile), self.pad
        return Rect(c.h0 - p, c.h1 + p, c.w0 - p, c.w1 + p)

    def own_slots(self, tile):
        """Cells partitioning the tile's block: core first, then ring pieces."""
        b, c = self.block(tile), self.core(tile)
        hs = sorted({b.h0, c.h0, c.h1, b.h1})
        ws = sorted({b.w0, c.w0, c.w1, b.w1})
        cells = [c]
        for h0, h1 in zip(hs[:-1], hs[1:]):
            for w0, w1 in zip(ws[:-1], ws[1:]):
                r = Rect(h0, h1, w0, w1)
                if r.area > 0 and r != c:
                    cells.append(r)
        counts = tuple(self._num_slots(r) for r in cells)
        return Slots(
            tuple(cells),
            counts,
            ("own",) * len(cells),
            (tile,) * len(cells),
            self._on_probs(cells, counts),
            self.count_prior,
        )

    def neighbors(self, tile):
        """Other tiles whose blocks intersect this tile's padded core, ordered
        by role: same-row neighbors, then same-column, then diagonal."""
        i, j = tile
        out = []
        for other in self.tiles:
            if other == tile:
                continue
            if self.padded_core(tile).intersect(self.block(other)).area > 0:
                out.append(other)
        return sorted(
            out, key=lambda t: (abs(t[0] - i), abs(t[1] - j), t[0] - i, t[1] - j)
        )

    def pad_slots(self, tile, exclude=()):
        """Padding cells: padded core intersected with each neighbor's block,
        skipping neighbors in ``exclude`` (e.g., already-processed tiles)."""
        rects, blocks = [], []
        for other in self.neighbors(tile):
            if other in exclude:
                continue
            r = self.padded_core(tile).intersect(self.block(other))
            rects.append(r)
            blocks.append(other)
        counts = tuple(self._num_slots(r) for r in rects)
        return Slots(
            tuple(rects),
            counts,
            ("pad",) * len(rects),
            tuple(blocks),
            self._on_probs(rects, counts),
            self.count_prior,
        )

    def global_slots(self):
        """All own slots of all tiles, in tile order (row-major)."""
        out = Slots(
            (), (), (), (), None if self.on_rate is None else (), self.count_prior
        )
        for t in self.tiles:
            out = out + self.own_slots(t)
        return out

    def window(self, tile, image_pad):
        """Pixel window for a tile: core +/- image_pad, clipped to the image."""
        c = self.core(tile)
        r = Rect(c.h0 - image_pad, c.h1 + image_pad, c.w0 - image_pad, c.w1 + image_pad)
        return r.intersect(self.image_rect)

    # ------------------------------------------------------------------
    # Conditional (checkerboard) windows and padding.
    #
    # When tile k is sampled conditionally on the already-processed tiles, its
    # pixel window W and its padding P must satisfy
    #
    #     every source that can put light into W is either fixed (it belongs
    #     to a processed tile), owned by tile k, or a padding source,
    #
    # i.e. P must cover (W dilated by the PSF reach r) intersected with the
    # blocks of unprocessed tiles. Otherwise the likelihood of W is
    # misspecified: light from unmodeled sources must be explained by the
    # modeled ones.
    # ------------------------------------------------------------------

    def cond_window(self, tile, processed, w, w_processed):
        """Pixel window for tile k given the processed tiles.

        W = (core + w) U U_{p in processed} ((core + w_processed) n block(p)),
        clipped to the image. Returns a tuple of (possibly overlapping) Rects
        whose union is W; the first is core + w.
        """
        c = self.core(tile)
        rects = [_dilate(c, w).intersect(self.image_rect)]
        for p in processed:
            r = _dilate(c, w_processed).intersect(self.block(p))
            r = r.intersect(self.image_rect)
            if r.area > 0:
                rects.append(r)
        return tuple(rects)

    def cond_pad_slots(self, tile, processed, window, r):
        """Padding over unprocessed blocks covering (window dilated by r).

        For each unprocessed tile u != tile, the region
        (U_i window_i + r) n block(u) is split into disjoint rectangles.
        Plain slots: the block's padding gets round(area * density) slots in
        total, distributed over its rectangles by largest remainder, except
        that every rectangle gets at least one slot (a rectangle without slots
        would leave part of the region uncovered). So slot counts are integers
        and the padding density is close to, never much below, the model's.
        Spike-and-slab slots: each rectangle is a cell with its own cap and
        on-probability, so the expected number of sources is exactly
        on_rate * area.
        """
        rects, counts, blocks = [], [], []
        for u in self.tiles:
            if u == tile or u in processed:
                continue
            pieces = [_dilate(x, r).intersect(self.block(u)) for x in window]
            cells = _disjoint_union([p for p in pieces if p.area > 0])
            if not cells:
                continue
            if self.on_rate is not None:
                # spike-and-slab: each rectangle is a cell with its own cap
                alloc = [self._num_slots(x) for x in cells]
            else:
                exact = [x.area * self.density for x in cells]
                alloc = [max(n, 1) for n in _largest_remainder(exact)]
            for x, n in zip(cells, alloc):
                rects.append(x)
                counts.append(n)
                blocks.append(u)
        return Slots(
            tuple(rects),
            tuple(counts),
            ("pad",) * len(rects),
            tuple(blocks),
            self._on_probs(rects, counts),
            self.count_prior,
        )

    def window_mask(self, window):
        """Bounding Rect of a union of Rects and a [h, w] bool pixel mask."""
        bb = Rect(
            min(x.h0 for x in window),
            max(x.h1 for x in window),
            min(x.w0 for x in window),
            max(x.w1 for x in window),
        )
        mask = torch.zeros(bb.h1 - bb.h0, bb.w1 - bb.w0, dtype=torch.bool)
        for x in window:
            mask[x.h0 - bb.h0 : x.h1 - bb.h0, x.w0 - bb.w0 : x.w1 - bb.w0] = True
        return bb, mask


def _dilate(rect, r):
    return Rect(rect.h0 - r, rect.h1 + r, rect.w0 - r, rect.w1 + r)


def _disjoint_union(rects):
    """Partition the union of axis-aligned integer Rects into disjoint Rects.

    Elementary grid cells from all breakpoints are merged into horizontal runs
    within each row band, then runs with identical column spans are merged
    across consecutive bands. Deterministic.
    """
    if not rects:
        return []
    hs = sorted({v for x in rects for v in (x.h0, x.h1)})
    ws = sorted({v for x in rects for v in (x.w0, x.w1)})

    def covered(h0, h1, w0, w1):
        return any(
            x.h0 <= h0 and h1 <= x.h1 and x.w0 <= w0 and w1 <= x.w1 for x in rects
        )

    bands = []  # (h0, h1, tuple of (w0, w1) runs)
    for h0, h1 in zip(hs[:-1], hs[1:]):
        runs, start = [], None
        for w0, w1 in zip(ws[:-1], ws[1:]):
            if covered(h0, h1, w0, w1):
                start = w0 if start is None else start
                end = w1
            elif start is not None:
                runs.append((start, end))
                start = None
        if start is not None:
            runs.append((start, end))
        bands.append((h0, h1, tuple(runs)))

    out, open_ = [], {}  # open_: (w0, w1) -> h0 of the rectangle being grown
    prev_h1 = None
    for h0, h1, runs in bands:
        if prev_h1 is not None and h0 != prev_h1:  # never happens (contiguous)
            raise AssertionError
        for span in list(open_):
            if span not in runs:
                out.append(Rect(open_.pop(span), h0, *span))
        for span in runs:
            open_.setdefault(span, h0)
        prev_h1 = h1
    for span, h0 in open_.items():
        out.append(Rect(h0, prev_h1, *span))
    return sorted(out, key=lambda x: (x.h0, x.w0))


def _largest_remainder(exact):
    """Integers summing to round(sum(exact)), each floor or ceil of its value."""
    total = int(math.floor(sum(exact) + 0.5 + 1e-9))
    base = [int(math.floor(v + 1e-9)) for v in exact]
    rem = sorted(
        range(len(exact)), key=lambda i: (-(exact[i] - base[i]), i)
    )  # stable tie-break by index
    for i in rem[: total - sum(base)]:
        base[i] += 1
    return base
