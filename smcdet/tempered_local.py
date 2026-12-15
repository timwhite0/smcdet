"""A sweep for TemperedSMC that scores each move on the pixels it changes.

A source lights only the (2R+1)^2 pixels of its PSF patch (R = the pixel
model's psf_radius), so a move of one source changes the expected image only
on the patch of its old position and the patch of its new one. TemperedSMC
rescores the whole window for every move; LocalTemperedSMC keeps the
log-likelihood of every pixel and rescores only those patches. The Markov
kernel is the same: the same proposals, the same order of updates, the same
acceptance probabilities (up to floating-point rounding in the sum of the
log-likelihood difference). It pays off when the patch is much smaller than
the window.

The factor of a Poisson count prior for moves that switch a slot is
TemperedSMC's (_switch_term), applied here in the same place.
"""

import math

import torch

from smcdet.tempered import TemperedSMC


class LocalTemperedSMC(TemperedSMC):
    """TemperedSMC with moves scored on local boxes of pixels.

    A move is scored on one box of (2R + 1 + box_margin)^2 pixels that holds
    both patches when the source moves by at most box_margin pixels in each
    direction (counted between the pixels the old and new positions fall in);
    otherwise on two such boxes, one around each position, the pixels they
    share counted once. A source that is switched on or off has one position.

    Applies when the target has a single pixel term over all slots (as in the
    checkerboard sampler); otherwise the sweep is TemperedSMC's.
    """

    box_margin = 2

    def _local(self):
        return len(self.terms) == 1 and bool(self.terms[0].slot_mask.all())

    def _pixel_loglik(self, x, rate):
        """Log-likelihood of each pixel (as PixelModel.loglik, before the sum)."""
        var = self.pm.variance(rate)
        return -0.5 * ((x - rate) ** 2 / var + var.log() + math.log(2 * math.pi))

    def _recompute(self):
        super()._recompute()
        if not self._local():
            return
        t = self.terms[0]
        h, w = t.shape
        # the rates and the per-pixel log-likelihoods as flat buffers with one
        # spare element at the end, which stands in for pixels of a box that
        # lie outside the window (read and written, never used)
        rate = self.rates[0]
        self._flat_rate = torch.cat([rate.reshape(-1), rate.new_zeros(1)])
        self.rates = [self._flat_rate[:-1].view(self.B, self.N, h, w)]
        ll = self._pixel_loglik(t.image.unsqueeze(1), self.rates[0])
        self._flat_ll = torch.cat([ll.reshape(-1), ll.new_zeros(1)])
        if not hasattr(self, "_flat_image"):
            m = t.pixel_mask
            if m is None:
                m = torch.ones(self.B, h, w, dtype=torch.bool)
            elif m.dim() == 4:
                m = m.expand(self.B, 1, h, w)[:, 0]
            else:
                m = m.expand(self.B, h, w)
            self._flat_mask = m.reshape(-1).clone()
            self._flat_image = t.image.expand(self.B, h, w).reshape(-1).clone()

    def _sweep(self):
        """One MH sweep; see TemperedSMC._sweep, whose kernel this is."""
        if not self._local():
            return super()._sweep()
        t0 = self._tick()
        lp, fp, lr0, use_prior = self._propose_sweep()
        counts = self._cell_counts()
        need = (self.fluxes > 0) | (fp > 0)  # [B, N, d]: the light may change
        free = ~need
        if self.profile:
            self._record_free(free, lp, use_prior)
        acc = free.float().mean(1).sum(-1)  # [B]
        self.locs = torch.where(free[..., None], lp, self.locs)

        b_i, n_i, j_i = torch.nonzero(need, as_tuple=True)  # sorted by (b, n, j)
        if b_i.numel() == 0:
            self._tock("proposal", t0)
            return acc
        rank = (need.cumsum(-1) - 1)[b_i, n_i, j_i]
        order = torch.argsort(rank, stable=True)
        b_i, n_i, j_i = b_i[order], n_i[order], j_i[order]
        ends = torch.bincount(rank).cumsum(0).tolist()  # pairs with rank <= s
        t0 = self._tock("proposal", t0)

        term = self.terms[0]
        h, w = term.shape
        R = self.pm.psf_radius
        m = self.box_margin
        Q = 2 * R + 1 + m
        ar = torch.arange(Q)
        trash = self._flat_rate.numel() - 1
        coef = self._coef(term)[:, 0]  # [B]
        ll_tot = self.logliks[0]
        # memory per pair: up to two boxes
        hw = 2 * Q * Q
        s = 0
        while s < len(ends):
            # a block of ranks whose pairs' boxes fit in CHUNK_ELEMENTS
            start = ends[s - 1] if s > 0 else 0
            s1 = s + 1
            while s1 < len(ends) and (ends[s1] - start) * hw <= self.CHUNK_ELEMENTS:
                s1 += 1
            stop = ends[s1 - 1]
            bb, nn, jj = b_i[start:stop], n_i[start:stop], j_i[start:stop]
            old_l, old_f = self.locs[bb, nn, jj], self.fluxes[bb, nn, jj]
            new_l, new_f = lp[bb, nn, jj], fp[bb, nn, jj]
            lr = lr0[bb, nn, jj]
            use = use_prior[bb, nn, jj] if use_prior is not None else None
            self._count(h, w, 2 * (stop - start) / (self.B * self.N))

            # the pixels the old and new positions fall in (a source that is
            # off lights nothing: it takes the other position)
            go = torch.where((old_f > 0)[:, None], old_l, new_l).floor()
            gn = torch.where((new_f > 0)[:, None], new_l, old_l).floor()
            far = ((gn - go).abs() > m).any(-1)  # [pairs]: needs two boxes
            if self.profile:
                self._stat("pairs", torch.ones_like(far))
                self._stat("two_boxes", far)
            first = torch.where(far[:, None], go, torch.minimum(go, gn)) - R
            # pieces (boxes), ordered by pair; a far pair's second box follows
            # its first
            upto = (1 + far.long()).cumsum(0)  # pieces of pairs 0 .. p
            pp = torch.repeat_interleave(torch.arange(stop - start), 1 + far.long())
            second = torch.zeros(pp.shape[0], dtype=torch.bool)
            second[upto[far] - 1] = True
            org = torch.where(second[:, None], gn[pp] - R, first[pp])  # box corner
            pb = bb[pp]
            dl = self.pm.contribution_flat(
                new_l[pp], new_f[pp], org, Q, Q
            ) - self.pm.contribution_flat(old_l[pp], old_f[pp], org, Q, Q)
            # where the box's pixels are in the window
            rel = (org - term.origin[pb]).long()
            iy, ix = rel[:, 0:1] + ar, rel[:, 1:2] + ar  # [pieces, Q]
            inwin = ((iy >= 0) & (iy < h))[:, :, None] & ((ix >= 0) & (ix < w))[
                :, None, :
            ]
            pix = iy.clamp(0, h - 1)[:, :, None] * w + ix.clamp(0, w - 1)[:, None, :]
            ipix = pb[:, None, None] * (h * w) + pix
            idx = torch.where(
                inwin, (pb * self.N + nn[pp])[:, None, None] * (h * w) + pix, trash
            )
            x = self._flat_image[ipix]
            # pixels scored: in the window, not masked, and for a second box
            # not already in the pair's first box
            rel1 = (org - first[pp]).long()
            jy, jx = rel1[:, 0:1] + ar, rel1[:, 1:2] + ar
            in_first = ((jy >= 0) & (jy < Q))[:, :, None] & ((jx >= 0) & (jx < Q))[
                :, None, :
            ]
            scored = inwin & self._flat_mask[ipix]
            scored = scored & ~(second[:, None, None] & in_first)
            # piece boundaries of the ranks of this block
            cut = torch.tensor([e - start - 1 for e in ends[s:s1]])
            bounds = upto[cut].tolist()
            t0 = self._tock("psf", t0)

            for k, step in enumerate(range(s, s1)):
                p0 = (ends[step - 1] if step > 0 else 0) - start
                p1 = ends[step] - start
                q0 = bounds[k - 1] if k > 0 else 0
                q1 = bounds[k]
                b, n, j = bb[p0:p1], nn[p0:p1], jj[p0:p1]
                i = idx[q0:q1]
                r = self._flat_rate[i] + dl[q0:q1]
                l_new = self._pixel_loglik(x[q0:q1], r)
                dp = torch.where(scored[q0:q1], l_new - self._flat_ll[i], 0.0)
                dp = dp.sum((-1, -2))  # [pieces]
                if q1 - q0 == p1 - p0:  # one box per pair
                    diff, of_piece = dp, None
                else:
                    of_piece = pp[q0:q1] - p0
                    diff = torch.zeros(p1 - p0).index_add_(0, of_piece, dp)
                log_ratio = lr[p0:p1] + coef[b] * diff
                if counts is not None:
                    log_ratio = log_ratio + self._switch_term(
                        counts, b, n, j, old_f[p0:p1], new_f[p0:p1]
                    )
                t0 = self._tock("loglik", t0)

                accept = torch.rand_like(log_ratio).log() < log_ratio  # [S]
                if self.profile:
                    self._record_stats(
                        old_f[p0:p1],
                        new_f[p0:p1],
                        None if use is None else use[p0:p1],
                        accept,
                    )
                self.locs[b, n, j] = torch.where(
                    accept[:, None], new_l[p0:p1], old_l[p0:p1]
                )
                self.fluxes[b, n, j] = torch.where(accept, new_f[p0:p1], old_f[p0:p1])
                if counts is not None:
                    self._switch_update(
                        counts, b, n, j, old_f[p0:p1], new_f[p0:p1], accept
                    )
                # write the accepted boxes (a far pair's two boxes hold the
                # same values on the pixels they share)
                ap = accept if of_piece is None else accept[of_piece]
                sel = torch.where(ap[:, None, None], i, trash)
                self._flat_rate[sel] = r
                self._flat_ll[sel] = l_new
                ll_tot[b, n] = ll_tot[b, n] + torch.where(accept, diff, 0.0)
                acc = (
                    acc + torch.zeros(self.B).index_add_(0, b, accept.float()) / self.N
                )
                t0 = self._tock("accept", t0)
            s = s1
        return acc
