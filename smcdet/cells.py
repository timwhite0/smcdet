"""Cell-based latent layout shared by all samplers in the head-to-head study.

The image region is [0, region_dim)^2, split into a grid of square tiles of side
``tile_dim``. The latent region extends ``pad`` pixels beyond the image on every
side. It is partitioned into one *block* per tile: the tile's core plus the
adjacent pieces of the outer ring. Each block is partitioned into rectangular
*cells*, and each cell holds a fixed number of source slots proportional to its
area (``slots_per_core / tile_dim**2`` slots per square pixel). Every slot is
uniform within its cell and has an independent flux, so the global prior is a
product over cells and therefore also a product over blocks/tiles. That is what
lets the reference sampler, DC-SMC, and the checkerboard target exactly the same
posterior.

Samplers that work on one tile at a time may add *padding* slots: extra slots
covering parts of other tiles' blocks within ``pad`` pixels of the tile's core.
Padding slots are auxiliary (they explain light from sources that the tile does
not own) and are discarded later; they are not part of the global model.
"""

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
    """

    rects: tuple
    counts: tuple
    kinds: tuple
    blocks: tuple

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

    def __add__(self, other):
        return Slots(
            self.rects + other.rects,
            self.counts + other.counts,
            self.kinds + other.kinds,
            self.blocks + other.blocks,
        )


class TileLayout:
    def __init__(self, region_dim=16, tile_dim=8, pad=4, slots_per_core=8):
        if region_dim % tile_dim != 0:
            raise ValueError("region_dim must be a multiple of tile_dim")
        if pad > tile_dim:
            raise ValueError("pad must not exceed tile_dim")
        self.region_dim = region_dim
        self.tile_dim = tile_dim
        self.pad = pad
        self.n = region_dim // tile_dim
        self.density = slots_per_core / tile_dim**2
        self.tiles = [(i, j) for i in range(self.n) for j in range(self.n)]

    def _num_slots(self, rect):
        n = rect.area * self.density
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"Cell {rect} has non-integer slot count {n}")
        return int(round(n))

    @property
    def image_rect(self):
        return Rect(0, self.region_dim, 0, self.region_dim)

    @property
    def latent_rect(self):
        p, r = self.pad, self.region_dim
        return Rect(-p, r + p, -p, r + p)

    def core(self, tile):
        i, j = tile
        td = self.tile_dim
        return Rect(i * td, (i + 1) * td, j * td, (j + 1) * td)

    def block(self, tile):
        """The tile's core plus adjacent pieces of the outer latent ring."""
        i, j = tile
        c, p, last = self.core(tile), self.pad, self.n - 1
        return Rect(
            c.h0 - (p if i == 0 else 0),
            c.h1 + (p if i == last else 0),
            c.w0 - (p if j == 0 else 0),
            c.w1 + (p if j == last else 0),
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
        return Slots(
            tuple(cells),
            tuple(self._num_slots(r) for r in cells),
            ("own",) * len(cells),
            (tile,) * len(cells),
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
        return Slots(
            tuple(rects),
            tuple(self._num_slots(r) for r in rects),
            ("pad",) * len(rects),
            tuple(blocks),
        )

    def global_slots(self):
        """All own slots of all tiles, in tile order (row-major)."""
        out = Slots((), (), (), ())
        for t in self.tiles:
            out = out + self.own_slots(t)
        return out

    def window(self, tile, image_pad):
        """Pixel window for a tile: core +/- image_pad, clipped to the image."""
        c = self.core(tile)
        r = Rect(c.h0 - image_pad, c.h1 + image_pad, c.w0 - image_pad, c.w1 + image_pad)
        return r.intersect(self.image_rect)
