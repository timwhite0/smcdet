import math
from copy import deepcopy
from types import SimpleNamespace

import torch

from smcdet.sampler import SMCsampler


def checkerboard_color(i, j):
    """Return the color (0-3) of tile at row i, col j.

    Pattern (counter-clockwise within each 2x2 block, color 1 south of color 0):
        0 3 0 3 ...
        1 2 1 2 ...
        0 3 0 3 ...
        1 2 1 2 ...
    """
    return (i % 2) + (j % 2) * (3 - 2 * (i % 2))


def _color_subgrid(color, R, C):
    """Return (numH, numW, mapping) for a given color.

    mapping: list of (si, sj, gi, gj) tuples mapping sub-grid to global indices.
    """
    tiles = []
    for i in range(R):
        for j in range(C):
            if checkerboard_color(i, j) == color:
                tiles.append((i, j))

    if not tiles:
        return 0, 0, []

    # Determine sub-grid dimensions from the color pattern
    if color == 0:
        numH, numW = math.ceil(R / 2), math.ceil(C / 2)
    elif color == 1:
        numH, numW = R // 2, math.ceil(C / 2)
    elif color == 2:
        numH, numW = R // 2, C // 2
    elif color == 3:
        numH, numW = math.ceil(R / 2), C // 2

    # Build mapping from sub-grid to global
    mapping = []
    for si in range(numH):
        for sj in range(numW):
            if color == 0:
                gi, gj = 2 * si, 2 * sj
            elif color == 1:
                gi, gj = 2 * si + 1, 2 * sj
            elif color == 2:
                gi, gj = 2 * si + 1, 2 * sj + 1
            elif color == 3:
                gi, gj = 2 * si, 2 * sj + 1
            mapping.append((si, sj, gi, gj))

    return numH, numW, mapping


class BatchPrior:
    """Wraps a 2D grid of individual Prior instances for batched SMCsampler."""

    def __init__(self, priors_grid):
        """priors_grid: list of lists of Prior instances, shape [numH][numW]."""
        self.priors_grid = priors_grid
        self.numH = len(priors_grid)
        self.numW = len(priors_grid[0])
        self._ref = priors_grid[0][0]

        # Forward attributes from the reference prior
        self.max_objects = self._ref.max_objects

    @property
    def loc_prior(self):
        """Returns a namespace with .low/.high as [numH, numW, 2] tensors."""
        lows = torch.stack(
            [
                torch.stack(
                    [self.priors_grid[i][j].loc_prior.low for j in range(self.numW)]
                )
                for i in range(self.numH)
            ]
        )
        highs = torch.stack(
            [
                torch.stack(
                    [self.priors_grid[i][j].loc_prior.high for j in range(self.numW)]
                )
                for i in range(self.numH)
            ]
        )
        return SimpleNamespace(low=lows, high=highs)

    def sample(self, num_tiles_h=None, num_tiles_w=None, **kwargs):
        """Sample from each prior, stack into [numH, numW, n, d, ...]."""
        results = []
        for i in range(self.numH):
            row = []
            for j in range(self.numW):
                row.append(
                    self.priors_grid[i][j].sample(
                        num_tiles_h=1, num_tiles_w=1, **kwargs
                    )
                )
            results.append(row)

        # Each result is a list [counts, locs, fluxes] with shapes [1, 1, n, ...]
        num_fields = len(results[0][0])
        stacked = []
        for f in range(num_fields):
            # Stack [1,1,...] tiles into [numH, numW, ...]
            rows = []
            for i in range(self.numH):
                cols = torch.cat([results[i][j][f] for j in range(self.numW)], dim=1)
                rows.append(cols)
            stacked.append(torch.cat(rows, dim=0))

        # Aggregate counts_mask from individual priors
        cm_rows = []
        for i in range(self.numH):
            cm_cols = torch.cat(
                [self.priors_grid[i][j].counts_mask for j in range(self.numW)], dim=1
            )
            cm_rows.append(cm_cols)
        self.counts_mask = torch.cat(cm_rows, dim=0)

        # Store self.num from the reference prior (all should be the same)
        self.num = self._ref.num

        return stacked

    def log_prob(self, counts, locs, fluxes):
        """Compute log_prob per tile, return [numH, numW, n]."""
        result = torch.zeros(self.numH, self.numW, counts.shape[-1])
        for i in range(self.numH):
            for j in range(self.numW):
                result[i, j] = (
                    self.priors_grid[i][j]
                    .log_prob(
                        counts[i : i + 1, j : j + 1],
                        locs[i : i + 1, j : j + 1],
                        fluxes[i : i + 1, j : j + 1],
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
        return result


class CheckerboardSMC:
    def __init__(
        self,
        image,
        tile_dim,
        pad,
        image_pad,
        PriorClass,
        prior_kwargs,
        ImageModelClass,
        image_model_kwargs,
        MutationKernelClass,
        kernel_kwargs,
        num_catalogs,
        ess_threshold_prop,
        resample_method,
        max_smc_iters,
        prune_flux_lower,
        print_every=5,
    ):
        self.image = image
        self.H, self.W = image.shape[-2], image.shape[-1]
        self.tile_dim = tile_dim
        self.pad = pad
        self.image_pad = image_pad

        self.num_rows = self.H // tile_dim
        self.num_cols = self.W // tile_dim

        self.PriorClass = PriorClass
        self.prior_kwargs = prior_kwargs
        self.ImageModelClass = ImageModelClass
        self.image_model_kwargs = image_model_kwargs
        self.MutationKernelClass = MutationKernelClass
        self.kernel_kwargs = kernel_kwargs

        self.num_catalogs = num_catalogs
        self.ess_threshold_prop = ess_threshold_prop
        self.resample_method = resample_method
        self.max_smc_iters = max_smc_iters
        self.prune_flux_lower = prune_flux_lower
        self.print_every = print_every

        # How far away (in tiles) a neighbor's sources can still contribute
        self.neighbor_radius = math.ceil(self.pad / self.tile_dim)

        # Pre-pad the full image with background
        bg = image_model_kwargs["background"]
        self.padded_image = torch.full(
            (self.H + 2 * image_pad, self.W + 2 * image_pad), bg
        )
        self.padded_image[
            image_pad : image_pad + self.H, image_pad : image_pad + self.W
        ] = image

        # Storage for pruned results per tile: (counts, locs, fluxes)
        # Used during run() for conditioning between colors
        self.tile_results = {}

    def _get_tile_bounds(self, i, j):
        """Compute pixel, prior, and image model bounds for tile (i, j)."""
        td = self.tile_dim

        # Tile pixel region (strict)
        tile_h0 = i * td
        tile_h1 = (i + 1) * td
        tile_w0 = j * td
        tile_w1 = (j + 1) * td

        # Prior bounds (padded latent space)
        prior_h_lower = tile_h0 - self.pad
        prior_h_upper = tile_h1 + self.pad
        prior_w_lower = tile_w0 - self.pad
        prior_w_upper = tile_w1 + self.pad

        # ImageModel bounds (using image_pad, no clipping needed — image is pre-padded)
        img_h_lower = tile_h0 - self.image_pad
        img_h_upper = tile_h1 + self.image_pad
        img_w_lower = tile_w0 - self.image_pad
        img_w_upper = tile_w1 + self.image_pad

        return {
            "tile_h0": tile_h0,
            "tile_h1": tile_h1,
            "tile_w0": tile_w0,
            "tile_w1": tile_w1,
            "prior_h_lower": prior_h_lower,
            "prior_h_upper": prior_h_upper,
            "prior_w_lower": prior_w_lower,
            "prior_w_upper": prior_w_upper,
            "img_h_lower": img_h_lower,
            "img_h_upper": img_h_upper,
            "img_w_lower": img_w_lower,
            "img_w_upper": img_w_upper,
        }

    def _gather_conditioning(self, i, j):
        """Gather locs_cond/fluxes_cond from previously-sampled nearby tiles.

        Returns (locs_cond, fluxes_cond, provenance) where provenance is a list
        of (ni, nj, num_sources) tuples tracking which global tiles contributed.
        """
        all_locs, all_fluxes, provenance = [], [], []

        nr = self.neighbor_radius
        for di in range(-nr, nr + 1):
            for dj in range(-nr, nr + 1):
                ni, nj = i + di, j + dj
                if (ni, nj) == (i, j) or (ni, nj) not in self.tile_results:
                    continue

                _, locs, fluxes = self.tile_results[(ni, nj)]
                provenance.append((ni, nj, locs.shape[-2]))
                all_locs.append(locs)
                all_fluxes.append(fluxes)

        if not all_locs:
            return None, None, []

        return torch.cat(all_locs, dim=-2), torch.cat(all_fluxes, dim=-1), provenance

    def _extract_tile_image(self, i, j):
        """Extract tile image from padded image. Returns [tile_dim+2*image_pad, ...]."""
        td = self.tile_dim
        ip = self.image_pad
        # In padded image, tile (i,j) starts at (i*td, j*td) (the padding offset is built in)
        h0 = i * td
        h1 = i * td + td + 2 * ip
        w0 = j * td
        w1 = j * td + td + 2 * ip
        return self.padded_image[h0:h1, w0:w1]

    def run(self):
        for color in range(4):
            numH, numW, mapping = _color_subgrid(color, self.num_rows, self.num_cols)

            if numH == 0 or numW == 0:
                print(f"Color {color}: 0 tile(s)")
                continue

            print(f"Color {color}: {numH * numW} tile(s) ({numH}x{numW} sub-grid)")

            # Build tile images tensor [numH, numW, imgH, imgW]
            tile_images = torch.zeros(
                numH,
                numW,
                self.tile_dim + 2 * self.image_pad,
                self.tile_dim + 2 * self.image_pad,
            )

            # Build per-tile priors, bounds, and conditioning
            priors_grid = [[None] * numW for _ in range(numH)]
            prune_h_lower = torch.zeros(numH, numW)
            prune_h_upper = torch.zeros(numH, numW)
            prune_w_lower = torch.zeros(numH, numW)
            prune_w_upper = torch.zeros(numH, numW)
            img_h_lower = torch.zeros(numH, numW)
            img_h_upper = torch.zeros(numH, numW)
            img_w_lower = torch.zeros(numH, numW)
            img_w_upper = torch.zeros(numH, numW)

            # Gather per-tile conditioning
            per_tile_locs_cond = {}
            per_tile_fluxes_cond = {}
            per_tile_provenance = {}
            max_cond = 0

            for si, sj, gi, gj in mapping:
                bounds = self._get_tile_bounds(gi, gj)

                # Extract tile image
                tile_images[si, sj] = self._extract_tile_image(gi, gj)

                # Prior
                pkw = dict(self.prior_kwargs)
                pkw["h_lower"] = bounds["prior_h_lower"]
                pkw["h_upper"] = bounds["prior_h_upper"]
                pkw["w_lower"] = bounds["prior_w_lower"]
                pkw["w_upper"] = bounds["prior_w_upper"]
                priors_grid[si][sj] = self.PriorClass(**pkw)

                # Prune bounds
                prune_h_lower[si, sj] = bounds["tile_h0"]
                prune_h_upper[si, sj] = bounds["tile_h1"]
                prune_w_lower[si, sj] = bounds["tile_w0"]
                prune_w_upper[si, sj] = bounds["tile_w1"]

                # Image model bounds
                img_h_lower[si, sj] = bounds["img_h_lower"]
                img_h_upper[si, sj] = bounds["img_h_upper"]
                img_w_lower[si, sj] = bounds["img_w_lower"]
                img_w_upper[si, sj] = bounds["img_w_upper"]

                # Conditioning
                locs_c, fluxes_c, prov = self._gather_conditioning(gi, gj)
                per_tile_locs_cond[(si, sj)] = locs_c
                per_tile_fluxes_cond[(si, sj)] = fluxes_c
                per_tile_provenance[(si, sj)] = prov
                if locs_c is not None:
                    max_cond = max(max_cond, locs_c.shape[-2])

                print(
                    f"  Tile ({gi}, {gj}) -> sub-grid ({si}, {sj}): "
                    f"prior [{bounds['prior_h_lower']}, {bounds['prior_h_upper']}] x "
                    f"[{bounds['prior_w_lower']}, {bounds['prior_w_upper']}], "
                    f"image [{bounds['img_h_lower']}, {bounds['img_h_upper']}] x "
                    f"[{bounds['img_w_lower']}, {bounds['img_w_upper']}]"
                    + (
                        f", cond sources: {locs_c.shape[-2]}"
                        if locs_c is not None
                        else ""
                    )
                )

            # Build BatchPrior
            batch_prior = BatchPrior(priors_grid)

            # Build ImageModel with per-tile tensor bounds
            ikw = dict(self.image_model_kwargs)
            ikw["h_lower"] = img_h_lower
            ikw["h_upper"] = img_h_upper
            ikw["w_lower"] = img_w_lower
            ikw["w_upper"] = img_w_upper
            tile_image_model = self.ImageModelClass(**ikw)

            # Build MutationKernel
            tile_kernel = deepcopy(self.MutationKernelClass(**self.kernel_kwargs))

            # Build batched conditioning tensors
            locs_cond = None
            fluxes_cond = None
            if max_cond > 0:
                # Pad each tile's conditioning to max_cond sources with zeros
                # (zero-flux sources are inert in PSF)
                locs_cond = torch.zeros(numH, numW, self.num_catalogs, max_cond, 2)
                fluxes_cond = torch.zeros(numH, numW, self.num_catalogs, max_cond)
                for si, sj, gi, gj in mapping:
                    lc = per_tile_locs_cond[(si, sj)]
                    fc = per_tile_fluxes_cond[(si, sj)]
                    if lc is not None:
                        nc = lc.shape[-2]
                        # lc shape: [1, 1, num_catalogs, nc, 2]
                        locs_cond[si, sj, :, :nc, :] = lc.squeeze(0).squeeze(0)
                        fluxes_cond[si, sj, :, :nc] = fc.squeeze(0).squeeze(0)

            # Run one SMCsampler for all tiles of this color
            sampler = SMCsampler(
                image=tile_images,
                Prior=batch_prior,
                ImageModel=tile_image_model,
                MutationKernel=tile_kernel,
                num_catalogs=self.num_catalogs,
                ess_threshold_prop=self.ess_threshold_prop,
                resample_method=self.resample_method,
                max_smc_iters=self.max_smc_iters,
                prune_flux_lower=self.prune_flux_lower,
                prune_h_lower=prune_h_lower,
                prune_h_upper=prune_h_upper,
                prune_w_lower=prune_w_lower,
                prune_w_upper=prune_w_upper,
                print_every=self.print_every,
                locs_cond=locs_cond,
                fluxes_cond=fluxes_cond,
            )
            sampler.run()

            # Store pruned results per tile for conditioning by subsequent colors
            for si, sj, gi, gj in mapping:
                self.tile_results[(gi, gj)] = (
                    sampler.pruned_counts[si : si + 1, sj : sj + 1].clone(),
                    sampler.pruned_locs[si : si + 1, sj : sj + 1].clone(),
                    sampler.pruned_fluxes[si : si + 1, sj : sj + 1].clone(),
                )

            # Track the final color's state for catalog assembly
            self._final_sampler = sampler
            self._final_mapping = mapping
            self._final_cond_provenance = per_tile_provenance
            self._final_prune_bounds = (
                prune_h_lower,
                prune_h_upper,
                prune_w_lower,
                prune_w_upper,
            )

        # Combine all tiles' pruned and raw results
        self._combine_results()
        self._combine_raw_results()

        print("All tiles complete!")

    def _prune_tile(self, locs, fluxes, h_lo, h_hi, w_lo, w_hi):
        """Apply spatial bounds and flux pruning to a single tile's sources."""
        lower = torch.tensor([h_lo, w_lo])
        upper = torch.tensor([h_hi, w_hi])
        while lower.dim() < locs.dim():
            lower = lower.unsqueeze(0)
        while upper.dim() < locs.dim():
            upper = upper.unsqueeze(0)
        mask = torch.all(torch.logical_and(locs > lower, locs < upper), dim=-1)
        mask = mask * (fluxes > self.prune_flux_lower)
        counts = mask.sum(-1)

        locs = mask.unsqueeze(-1) * locs
        locs_mask = (locs != 0).int()
        locs_index = torch.sort(locs_mask, dim=3, descending=True)[1]
        locs = torch.gather(locs, dim=3, index=locs_index)

        fluxes = mask * fluxes
        fluxes_mask = (fluxes != 0).int()
        fluxes_index = torch.sort(fluxes_mask, dim=3, descending=True)[1]
        fluxes = torch.gather(fluxes, dim=3, index=fluxes_index)

        return counts, locs, fluxes

    def _append_conditioning(self, si, sj, all_locs, all_fluxes, claimed):
        """Append resampled conditioning sources from the final sampler,
        skipping already-claimed global tiles."""
        provenance = self._final_cond_provenance.get((si, sj), [])
        if not provenance or self._final_sampler.locs_cond is None:
            return
        offset = 0
        for ni, nj, nsrc in provenance:
            if (ni, nj) not in claimed:
                lc = self._final_sampler.locs_cond[si, sj, :, offset : offset + nsrc, :]
                fc = self._final_sampler.fluxes_cond[si, sj, :, offset : offset + nsrc]
                all_locs.append(lc.unsqueeze(0).unsqueeze(0))
                all_fluxes.append(fc.unsqueeze(0).unsqueeze(0))
                claimed.add((ni, nj))
            offset += nsrc

    def _combine_results(self):
        """Combine pruned catalogs from the final color's joint state."""
        all_locs = []
        all_fluxes = []
        claimed = set()
        ph_lo, ph_hi, pw_lo, pw_hi = self._final_prune_bounds

        for si, sj, gi, gj in self._final_mapping:
            # Prune the final-color tile's own sources to strict tile bounds
            tile_locs = self._final_sampler.locs[si : si + 1, sj : sj + 1]
            tile_fluxes = self._final_sampler.fluxes[si : si + 1, sj : sj + 1]
            _, pruned_locs, pruned_fluxes = self._prune_tile(
                tile_locs,
                tile_fluxes,
                ph_lo[si, sj],
                ph_hi[si, sj],
                pw_lo[si, sj],
                pw_hi[si, sj],
            )
            all_locs.append(pruned_locs)
            all_fluxes.append(pruned_fluxes)
            claimed.add((gi, gj))
            # Conditioning sources are already pruned — pass through
            self._append_conditioning(si, sj, all_locs, all_fluxes, claimed)

        self.combined_locs = torch.cat(all_locs, dim=-2)
        self.combined_fluxes = torch.cat(all_fluxes, dim=-1)
        self.combined_counts = (self.combined_fluxes > 0).sum(-1)

    def _combine_raw_results(self):
        """Combine raw (unpruned) catalogs from the final color's joint state."""
        all_locs = []
        all_fluxes = []
        claimed = set()

        for si, sj, gi, gj in self._final_mapping:
            # Final-color tile's own unpruned sources
            all_locs.append(self._final_sampler.locs[si : si + 1, sj : sj + 1])
            all_fluxes.append(self._final_sampler.fluxes[si : si + 1, sj : sj + 1])
            claimed.add((gi, gj))
            # Resampled conditioning from earlier tiles
            self._append_conditioning(si, sj, all_locs, all_fluxes, claimed)

        self.combined_raw_locs = torch.cat(all_locs, dim=-2)
        self.combined_raw_fluxes = torch.cat(all_fluxes, dim=-1)
        self.combined_raw_counts = (self.combined_raw_fluxes > 0).sum(-1)


def run_grouped_checkerboard(
    image,
    layout,
    pixel_model,
    flux_kwargs,
    num_groups,
    particles_per_group,
    w,
    r,
    w_processed=None,
    **smc_kwargs,
):
    """Grouped conditional checkerboard SMC (one tile per SMC run).

    Samples the chain-rule factorization
        p(z_1, ..., z_T | x) = prod_k p(z_k | z_<k, x),
    approximating factor k by p(z_k | z_<k, x_W), where the pixel window W is
    the tile's core + w, plus the parts of core + w_processed (default: r)
    that lie in processed tiles' blocks (their sources are fixed, so their
    light is known). Tile k's latent state is its own block's slots plus
    padding slots covering (W dilated by r) intersected with the blocks of
    unprocessed tiles, so every source that can put light into W (within the
    PSF reach r) is modeled: fixed, owned, or padding. Padding is discarded
    afterwards. Tiles are visited in checkerboard color order.

    Exactness of the ancestral sampling: earlier tiles must not be reweighted by
    later tiles' likelihoods. So for k > 1 we draw K histories uniformly from the
    current joint particles and run K independent groups of M particles, each
    conditioned on one history (fixed light from all of its earlier sources,
    at every flux) and resampled only within the group.

    Returns:
        locs [K*M, d_global, 2], fluxes [K*M, d_global] in the layout's global
        slot order, and a list of per-tile diagnostics
    """
    import time

    from smcdet.prior import CellPrior
    from smcdet.tempered import PixelTerm, TemperedSMC, crop

    if getattr(layout, "count_prior", "binomial") == "poisson":
        raise ValueError("a Poisson count prior needs run_checkerboard")
    if w_processed is None:
        w_processed = r
    K, M = num_groups, particles_per_group
    order = sorted(layout.tiles, key=lambda t: checkerboard_color(*t))
    history = {}  # tile -> (locs [P, d_own, 2], fluxes [P, d_own])
    diagnostics = []

    for c, tile in enumerate(order):
        processed = list(history)
        own = layout.own_slots(tile)
        window = layout.cond_window(tile, processed, w, w_processed)
        pads = layout.cond_pad_slots(tile, processed, window, r)
        slots = own + pads
        low, high = slots.low_high()
        win, pixel_mask = layout.window_mask(window)
        h, w_ = win.h1 - win.h0, win.w1 - win.w0
        origin = torch.tensor([[win.h0, win.w0]]).float()

        if c == 0:
            B, n, base, idx = 1, K * M, None, None
        else:
            B, n = K, M
            P = next(iter(history.values()))[0].shape[0]
            idx = torch.randperm(P)[:K]
            cond_locs = torch.cat([history[t][0][idx] for t in processed], dim=1)
            cond_fluxes = torch.cat([history[t][1][idx] for t in processed], dim=1)
            base = pixel_model.render(
                cond_locs[:, None], cond_fluxes[:, None], origin.expand(K, 2), h, w_
            )  # [K, 1, h, w]

        prior = CellPrior(
            low[None].expand(B, -1, -1), high[None].expand(B, -1, -1), **flux_kwargs
        )
        term = PixelTerm(
            image=crop(image, win)[None].expand(B, h, w_),
            origin=origin.expand(B, 2),
            slot_mask=torch.ones(slots.num_slots, dtype=torch.bool),
            a=0.0,
            b=1.0,
            base_rate=base,
            pixel_mask=pixel_mask,
        )
        start = time.perf_counter()
        smc = TemperedSMC(prior, pixel_model, [term], n, **smc_kwargs)
        locs, fluxes = smc.run()
        diagnostics.append(
            dict(
                stage=f"tile{tile}",
                color=checkerboard_color(*tile),
                seconds=time.perf_counter() - start,
                num_iters=smc.num_iters,
                num_slots=slots.num_slots,
                num_pad_slots=pads.num_slots,
                num_cond_slots=0 if c == 0 else int(cond_locs.shape[1]),
                window=[(x.h0, x.h1, x.w0, x.w1) for x in window],
                num_window_pixels=int(pixel_mask.sum()),
                pad_rects=[(x.h0, x.h1, x.w0, x.w1) for x in pads.rects],
            )
        )

        d_own = own.num_slots
        if c > 0:
            # group k's M particles all share history k (row-major flatten)
            for t in processed:
                history[t] = (
                    history[t][0][idx].repeat_interleave(M, dim=0),
                    history[t][1][idx].repeat_interleave(M, dim=0),
                )
        history[tile] = (
            locs[:, :, :d_own].reshape(B * n, d_own, 2),
            fluxes[:, :, :d_own].reshape(B * n, d_own),
        )

    locs = torch.cat([history[t][0] for t in layout.tiles], dim=1)
    fluxes = torch.cat([history[t][1] for t in layout.tiles], dim=1)
    return locs, fluxes, diagnostics


# lower corner of the cell that holds dummy (padding-to-batch) slots: far
# outside every image, so beyond any PSF reach
DUMMY_CELL = -1.0e4


def _cap_hit(own, fluxes):
    """Posterior probability that all slots of one of the tile's own cells are
    on, maximized over its cells (spike-and-slab slots). Large values mean the
    cap (slots per cell) may be truncating the tile's count posterior.

    Args:
        own: the tile's own Slots; fluxes [B1, n, d_own] in own-slot order
    """
    on = fluxes > 0
    out, k = 0.0, 0
    for c in own.counts:
        out = max(out, on[..., k : k + c].all(-1).float().mean().item())
        k += c
    return out


def _non_interacting(layout, tiles, windows, r):
    """True if no tile's own sources (its block, dilated by the PSF reach r)
    can light another tile's window."""
    from smcdet.cells import _dilate

    for a in tiles:
        reach = _dilate(layout.block(a), r)
        for b in tiles:
            if a != b and any(reach.intersect(x).area > 0 for x in windows[b]):
                return False
    return True


def _run_tile_batch(
    ts,
    spec,
    B1,
    n,
    image,
    valid,
    fixed_light,
    pixel_model,
    flux_kwargs,
    cond_light,
    smc_kwargs,
    smc_class=None,
):
    """One TemperedSMC run over a batch of tiles, B1 batch elements per tile.

    Tiles differ in slot count and window shape, so each is padded to the
    batch's largest: extra "dummy" slots are placed in a cell far outside
    every window (their light there is exactly zero, so they are independent
    of the data and of the tile's own slots and leave its target unchanged),
    and the window is zero-filled to a common bounding box with the extra
    pixels masked out of the likelihood. Tempering is per batch element, so
    each tile keeps its own schedule.

    Args:
        ts: the tiles of the batch
        spec: tile -> dict(own, pads, win, mask) (slots, bounding Rect of the
            window and its pixel mask)
        B1, n: batch elements per tile and particles per batch element
        cond_light: None, or a function (tile, origin [1, 2], h, w) ->
            [B1, 1, h, w] light (ADU above background) of the sources the
            tile is conditioned on, for each batch element
        smc_class: the sampler class (default TemperedSMC)

    Returns:
        locs [len(ts) * B1, n, d_max, 2], fluxes [len(ts) * B1, n, d_max]
        (tile q's batch elements are rows q * B1 to (q + 1) * B1; its own
        slots come first), the number of own slots of each tile, and a dict
        of diagnostics
    """
    import time

    from smcdet.prior import CellPrior
    from smcdet.tempered import PixelTerm, TemperedSMC, _sync, crop

    setup_start = time.perf_counter()
    d_max = max(spec[t]["own"].num_slots + spec[t]["pads"].num_slots for t in ts)
    h = max(spec[t]["win"].h1 - spec[t]["win"].h0 for t in ts)
    ww = max(spec[t]["win"].w1 - spec[t]["win"].w0 for t in ts)
    lows, highs, images, masks, origins, bases, d_owns, ons = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    cells = []  # per tile: each slot's cell (Poisson count prior only)
    need_base = cond_light is not None or fixed_light is not None
    for t in ts:
        s = spec[t]
        slots = s["own"] + s["pads"]
        lo, hi = slots.low_high()
        extra = d_max - lo.shape[0]
        lo = torch.cat([lo, torch.full((extra, 2), DUMMY_CELL)])
        hi = torch.cat([hi, torch.full((extra, 2), DUMMY_CELL + 1.0)])
        count = slots.prior_kwargs()
        on = count["on_prob"]
        if on is not None:
            # dummy slots are never on
            ons.append(torch.cat([on, torch.zeros(extra)])[None].expand(B1, -1))
        if "cell_index" in count:
            # dummy slots are a cell of their own, with mean 0
            cell = count["cell_index"]
            dummy = torch.full((extra,), len(slots.rects), dtype=torch.long)
            cells.append(torch.cat([cell, dummy])[None].expand(B1, -1))
        lows.append(lo[None].expand(B1, -1, -1))
        highs.append(hi[None].expand(B1, -1, -1))
        th = s["win"].h1 - s["win"].h0
        tw = s["win"].w1 - s["win"].w0
        img = torch.zeros(h, ww)
        img[:th, :tw] = crop(image, s["win"])
        msk = torch.zeros(h, ww, dtype=torch.bool)
        msk[:th, :tw] = s["mask"]
        if valid is not None:
            msk[:th, :tw] &= crop(valid, s["win"])
        images.append(img[None].expand(B1, h, ww))
        masks.append(msk[None, None].expand(B1, 1, h, ww))
        o = torch.tensor([[s["win"].h0, s["win"].w0]]).float()
        origins.append(o.expand(B1, 2))
        d_owns.append(s["own"].num_slots)
        if need_base:
            # fixed light: background, known sources, conditioned-on sources
            base = torch.full((B1, 1, h, ww), float(pixel_model.background))
            if fixed_light is not None:
                fl = torch.zeros(h, ww)
                fl[:th, :tw] = crop(fixed_light, s["win"])
                base = base + fl
            if cond_light is not None:
                base = base + cond_light(t, o, h, ww)
            bases.append(base)
    prior = CellPrior(
        torch.cat(lows),
        torch.cat(highs),
        **flux_kwargs,
        on_prob=torch.cat(ons) if ons else None,
        cell_index=torch.cat(cells) if cells else None,
    )
    term = PixelTerm(
        image=torch.cat(images),
        origin=torch.cat(origins),
        slot_mask=torch.ones(prior.num_slots, dtype=torch.bool),
        a=0.0,
        b=1.0,
        base_rate=torch.cat(bases) if need_base else None,
        pixel_mask=torch.cat(masks),
    )
    _sync()
    start = time.perf_counter()
    setup_seconds = start - setup_start  # windows, priors, fixed light
    smc = (smc_class or TemperedSMC)(prior, pixel_model, [term], n, **smc_kwargs)
    locs, fluxes = smc.run()  # [len(ts) * B1, n, d_max]
    _sync()
    diag = dict(
        tiles=list(ts),
        seconds=time.perf_counter() - start,
        num_iters=smc.num_iters,
        num_slots=[spec[t]["own"].num_slots + spec[t]["pads"].num_slots for t in ts],
        num_pad_slots=[spec[t]["pads"].num_slots for t in ts],
        num_dummy_slots=[
            d_max - spec[t]["own"].num_slots - spec[t]["pads"].num_slots for t in ts
        ],
        num_window_pixels=[int(spec[t]["mask"].sum()) for t in ts],
        batch_window=(h, ww),
        cost=dict(smc.cost),
        setup_seconds=setup_seconds,
        num_particles=n,
        batch_size=len(ts) * B1,
        timers=dict(getattr(smc, "timers", {})),
        stats=list(getattr(smc, "stats_history", [])),
        # per SMC run of the batch (tile q, group k -> column q * B1 + k):
        # the tempering exponent before and after each iteration, and the MH
        # acceptance rate (all moves, per slot update) in each iteration
        taus=_stack_history(smc, "tau_history"),  # [num_iters + 1, batch]
        acceptance=_stack_history(smc, "acceptance_history"),  # [num_iters, batch]
        cap_hit=[
            _cap_hit(spec[t]["own"], fluxes[q * B1 : (q + 1) * B1, :, : d_owns[q]])
            for q, t in enumerate(ts)
        ]
        if ons
        else None,
    )
    return locs, fluxes, d_owns, diag


def _stack_history(smc, name):
    """A sampler's per-iteration record as one CPU tensor [iterations, batch];
    None if the sampler has none (no iterations, or a stand-in in tests)."""
    history = getattr(smc, name, None)
    return torch.stack(history).cpu() if history else None


def _select_histories(K, M, per_group):
    """Rows of the K * M joint catalogs that become the K histories of the
    next color.

    per_group False: K rows at random, without replacement. per_group True
    (only when the rows are K groups of M, group k in rows k * M .. k * M +
    M - 1, as after any color but the first): one row at random from each
    group. Either way a row is chosen without regard to its content, so each
    history is still a draw from the joint distribution of the tiles sampled
    so far. They differ in what survives: the M rows of a group share their
    earlier tiles, so K random rows repeat some groups' earlier tiles and
    drop others' (about K (1 - 1/e) distinct remain, fewer after each color),
    while one row per group keeps all K.
    """
    if per_group:
        return torch.arange(K) * M + torch.randint(M, (K,))
    return torch.randperm(K * M)[:K]


def run_checkerboard(
    image,
    layout,
    pixel_model,
    flux_kwargs,
    num_groups,
    particles_per_group,
    w,
    r,
    w_processed=None,
    tiles_per_batch=None,
    valid=None,
    fixed_light=None,
    history_selection="per_group",
    smc_class=None,
    **smc_kwargs,
):
    """Grouped conditional checkerboard SMC on a grid of tiles.

    Same target and window/padding rule as run_grouped_checkerboard, with the
    tiles of one color sampled in parallel. Validity:
      - Tiles of a color must not interact: no tile's own sources (within the
        PSF reach r) light another's window. Checked; raises otherwise. Then,
        given the earlier colors, they are conditionally independent under the
        approximate target.
      - Histories: for each color after the first, K global histories (joint
        catalogs of all earlier tiles) are drawn once, and group k of every
        tile of the color is conditioned on history k. history_selection
        "per_group" (the default) draws one from each of the K groups from
        the third color on, so the earlier tiles keep K distinct draws;
        "random" draws them at random from all K * M catalogs, as runs made
        before the option existed did (see _select_histories; the first
        color is a single population, so the second color's histories are
        drawn at random from it either way). Within group k, the M
        particles of different tiles are paired after independent random
        permutations, so every final particle has one consistent history.
      - Fixed light: all processed tiles whose block lies within the full PSF
        radius of a window are rendered at every flux.
    The tiles of a color are batched into TemperedSMC runs of up to
    tiles_per_batch tiles (default: all of them), padded to a common slot
    count and window (see the batching comment below).

    If the layout has an on_rate, slots are spike-and-slab (smcdet/prior.py):
    "off" slots have flux exactly 0, and smc_kwargs must include
    prior_proposal_prob > 0.

    Args:
        image: [H, W] pixels (layout.region_shape)
        valid: optional [H, W] bool; pixels where it is False (e.g. near
            saturated stars) are excluded from every likelihood
        fixed_light: optional [H, W] light (ADU above background) of known
            sources that are not inferred, added to every window's rate
        smc_class: the sampler class of each tile batch (default TemperedSMC;
            smcdet.tempered_local.LocalTemperedSMC has the same kernel and
            scores each move on the pixels it changes)

    Returns:
        locs [K*M, d_global, 2], fluxes [K*M, d_global] in the layout's global
        slot order, and a list of per-run diagnostics
    """
    from smcdet.cells import _dilate

    if w_processed is None:
        w_processed = r
    if history_selection not in ("random", "per_group"):
        raise ValueError(f"unknown history_selection {history_selection!r}")
    K, M = num_groups, particles_per_group
    P = K * M
    R = pixel_model.psf_radius
    colors = sorted({checkerboard_color(*t) for t in layout.tiles})
    history = {}  # tile -> (locs [P, d_own, 2], fluxes [P, d_own]), aligned
    diagnostics = []
    grouped = False  # are the rows of `history` K groups of M?

    for c in colors:
        tiles = [t for t in layout.tiles if checkerboard_color(*t) == c]
        processed = list(history)
        first = not processed
        spec = {}
        for t in tiles:
            own = layout.own_slots(t)
            window = layout.cond_window(t, processed, w, w_processed)
            pads = layout.cond_pad_slots(t, processed, window, r)
            win, mask = layout.window_mask(window)
            spec[t] = dict(own=own, window=window, pads=pads, win=win, mask=mask)
        if not _non_interacting(
            layout, tiles, {t: spec[t]["window"] for t in tiles}, r
        ):
            raise ValueError(f"tiles of color {c} interact at w={w}, r={r}")

        # K global histories
        idx = None if first else _select_histories(K, M, grouped and history_selection == "per_group")  # fmt: skip

        # Batch the tiles of this color into runs of up to tiles_per_batch
        # (see _run_tile_batch).
        step = tiles_per_batch or len(tiles)
        new = {}
        B1 = 1 if first else K  # batch size per tile
        n = P if first else M

        def cond_light(t, o, h, ww):
            # light of the processed tiles within the PSF radius, per history
            s = spec[t]
            reach = [
                p
                for p in processed
                if _dilate(layout.block(p), R).intersect(s["win"]).area > 0
            ]
            cl = torch.cat([history[p][0][idx] for p in reach], dim=1)
            cf = torch.cat([history[p][1][idx] for p in reach], dim=1)
            return (
                pixel_model.render(cl[:, None], cf[:, None], o.expand(K, 2), h, ww)
                - pixel_model.background
            )

        for b0 in range(0, len(tiles), step):
            ts = tiles[b0 : b0 + step]
            locs, fluxes, d_owns, diag = _run_tile_batch(
                ts,
                spec,
                B1,
                n,
                image,
                valid,
                fixed_light,
                pixel_model,
                flux_kwargs,
                None if first else cond_light,
                smc_kwargs,
                smc_class,
            )
            diagnostics.append(dict(stage=f"color{c}", color=c, **diag))
            for q, t in enumerate(ts):
                d_own = d_owns[q]
                lt = locs[q * B1 : (q + 1) * B1, :, :d_own]  # [B1, n, d_own, 2]
                ft = fluxes[q * B1 : (q + 1) * B1, :, :d_own]
                # independent random permutation within each group
                perm = torch.argsort(torch.rand(B1, n), dim=1)
                lt = torch.gather(lt, 1, perm[..., None, None].expand_as(lt))
                ft = torch.gather(ft, 1, perm[..., None].expand_as(ft))
                new[t] = (lt.reshape(P, d_own, 2), ft.reshape(P, d_own))

        if not first:
            # group k's M particles share history k (row-major flatten)
            for p in processed:
                history[p] = (
                    history[p][0][idx].repeat_interleave(M, dim=0),
                    history[p][1][idx].repeat_interleave(M, dim=0),
                )
            grouped = True
        history.update(new)

    locs = torch.cat([history[t][0] for t in layout.tiles], dim=1)
    fluxes = torch.cat([history[t][1] for t in layout.tiles], dim=1)
    return locs, fluxes, diagnostics


def run_oracle_tiles(
    image,
    layout,
    pixel_model,
    flux_kwargs,
    true_locs,
    true_fluxes,
    num_groups,
    particles_per_group,
    w,
    w_processed,
    tiles_per_batch=None,
    valid=None,
    fixed_light=None,
    **smc_kwargs,
):
    """Sample every tile given the TRUE sources of all other tiles.

    A diagnostic of the within-tile sampler that is free of tiling error. For
    each tile, the sources of every other block are fixed at the truth (as if
    all other tiles were processed and their history were the true catalog),
    so there is no padding, and the target is the tile's exact conditional
    given the others and the pixels of its window. If the image was simulated
    from the layout's model, the tile's true sources are a draw from that
    conditional, so its samples must be calibrated against the truth. The
    window is the one cond_window gives when all other tiles are processed:
    core + w, plus core + w_processed inside the other blocks.

    Each tile is sampled by num_groups independent TemperedSMC runs of
    particles_per_group particles, like the later colors of run_checkerboard.

    Args:
        true_locs [n, 2], true_fluxes [n]: the true sources (flux > 0), in any
            order; a source belongs to the tile whose block contains it

    Returns:
        locs [K*M, d_global, 2], fluxes [K*M, d_global] in the layout's global
        slot order, and a list of per-run diagnostics. Tiles are sampled
        independently of each other, so only functions of a single tile's
        sources are draws from a posterior; the rows are not joint catalogs.
    """
    K, M = num_groups, particles_per_group
    keep = true_fluxes > 0
    true_locs, true_fluxes = true_locs[keep], true_fluxes[keep]

    def in_block(t):
        b = layout.block(t)
        return (
            (true_locs[:, 0] >= b.h0)
            & (true_locs[:, 0] < b.h1)
            & (true_locs[:, 1] >= b.w0)
            & (true_locs[:, 1] < b.w1)
        )

    spec = {}
    for t in layout.tiles:
        others = [u for u in layout.tiles if u != t]
        window = layout.cond_window(t, others, w, w_processed)
        pads = layout.cond_pad_slots(t, others, window, 0)  # empty
        assert pads.num_slots == 0
        win, mask = layout.window_mask(window)
        spec[t] = dict(
            own=layout.own_slots(t), window=window, pads=pads, win=win, mask=mask
        )

    def cond_light(t, o, h, ww):
        other = ~in_block(t)
        light = (
            pixel_model.render(
                true_locs[other][None, None], true_fluxes[other][None, None], o, h, ww
            )
            - pixel_model.background
        )  # [1, 1, h, ww]
        return light.expand(K, 1, h, ww)

    step = tiles_per_batch or len(layout.tiles)
    out, diagnostics = {}, []
    for b0 in range(0, len(layout.tiles), step):
        ts = layout.tiles[b0 : b0 + step]
        locs, fluxes, d_owns, diag = _run_tile_batch(
            ts,
            spec,
            K,
            M,
            image,
            valid,
            fixed_light,
            pixel_model,
            flux_kwargs,
            cond_light,
            smc_kwargs,
        )
        diagnostics.append(dict(stage="oracle", color=None, **diag))
        for q, t in enumerate(ts):
            d_own = d_owns[q]
            out[t] = (
                locs[q * K : (q + 1) * K, :, :d_own].reshape(K * M, d_own, 2),
                fluxes[q * K : (q + 1) * K, :, :d_own].reshape(K * M, d_own),
            )
    locs = torch.cat([out[t][0] for t in layout.tiles], dim=1)
    fluxes = torch.cat([out[t][1] for t in layout.tiles], dim=1)
    return locs, fluxes, diagnostics
