"""FFTW-style plans: decide once how to evaluate a mask bank, then execute many times."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np

from . import wisdom
from .bank import EMPTY, MaskBank
from .gpu import cp, require_cupy
from .tree import EsamTree

RAW = -1                                    # pseudo-level: the input data
FLAGS = ('estimate', 'measure', 'patient')
DTYPES = ('float32', 'float16', 'uint8', 'int8', 'uint16', 'int16')
ALIGN = 32                                  # pool rows start on 128-byte boundaries
MAX_STEP_LEVELS = 6                         # merge at most 2**6 pool terms in one step

# 'estimate' cost model: seconds per 1e9 samples written, read from global memory, and added,
# fitted to an RTX A4500.
# Only the ratios matter for the choice of steps. See docs/usage/planning.
COST_WRITE, COST_READ, COST_ADD = 8.0e-3, 6.0e-3, 1.6e-3
COST_LAUNCH = 15e-6
MEASURE_BYTES = 1 << 30                     # scratch memory for timing one step
# Untimed plans use tiles with about this much workspace. Larger ones run slower, although
# they need fewer launches: 1.8 to 2.4 times slower at 2.5 GiB on an RTX A4500.
ESTIMATE_BYTES = 1 << 28
MIN_TILE = 2048


class SearchResult(NamedTuple):
    """Output of a plan with ``output='max'``; every array has the shape of the data without the row axis."""
    snr: cp.ndarray      #: maximum over masks and boxcar widths
    mask: cp.ndarray     #: index of the mask that gave the maximum
    width: cp.ndarray    #: index into ``plan.widths`` of the boxcar that gave the maximum


class LorentzianResult(SearchResult):
    """A ``SearchResult`` of Lorentzian templates: ``width`` indexes ``LorentzianPlan.widths``.

    Templates are centred on their channel, while a boxcar starts at it.
    """
    __slots__ = ()


class JointResult(NamedTuple):
    """Output of a plan with ``output='both'``: two searches from one pass over the masks."""
    narrow: SearchResult     #: best mask at a width of one sample, chosen by ``rank`` if the plan has it
    wide: SearchResult       #: best mask and boxcar width, chosen by value


@dataclass
class _Layout:
    """Placement of the rows of one level in the pool, for one tile width."""
    lo: np.ndarray       # first shift covered by each row, relative to the tile
    len: np.ndarray      # samples in each row
    ptr: np.ndarray      # position of each row in the pool
    size: int            # samples per batch element


def boxcar_norms(bank: MaskBank, widths: tuple[int, ...]) -> np.ndarray:
    """Noise of each mask's output after a running sum of each width, for unit white noise.

    A boxcar of the output equals a mask whose kernels are convolved with that boxcar, so the
    variance is the sum of the squared weights of the convolved kernels.

    Returns:
        array: float64, shape (n_mask, n_width).
    """
    out = np.empty((bank.n_mask, len(widths)))
    for i, w in enumerate(widths):
        var = np.array([np.sum(np.convolve(k.astype(np.float64), np.ones(w))**2) for k in bank.kernels])
        out[:, i] = np.sqrt(bank._per_kernel(var))
    return out


class EsamPlan:
    """A reusable recipe, with its GPU workspace, for evaluating a mask bank.

    Create plans with ``plan_masks``. Call the plan, or its ``execute`` method, on each block
    of data. The plan holds GPU memory until ``destroy`` is called or the plan is deleted.

    Attributes:
        tree (EsamTree): Lookup tables of the bank.
        steps (list of int): Levels that are written to memory, starting at -1 (the input)
            and ending at the output. ``[-1, out]`` is brute force; ``[-1, 0, 1, ..., out]``
            is the algorithm of the paper.
        bank (MaskBank): Masks that the plan evaluates.
        widths (tuple of int): Boxcar widths searched. ``SearchResult.width`` is an index into it.
        rank (cp.ndarray): Weight of each mask in the choice of the best one, or None.
        rank_threshold (float): S/N above which ``rank`` applies. It may be changed between
            executions.
    """

    def __init__(self, bank: MaskBank, n_shift: int, n_batch: int | None = None, *, dtype: str = 'float32',
                 output: str = 'plane', widths: tuple[int, ...] = (1,), normalize: bool | None = None,
                 mode: str = 'same', flags: str = 'measure', steps: list[int] | None = None,
                 tuning: dict | None = None, max_workspace: int | None = None, tile: int | None = None,
                 rank: np.ndarray | None = None, rank_threshold: float = 10.0):
        require_cupy('EsamPlan')
        from .kernels.gather import DEFAULT_TUNINGS, KernelTable, Tuning
        dtype = np.dtype(dtype).name
        if dtype not in DTYPES:
            raise ValueError(f"dtype {dtype} is not supported: expected one of {DTYPES}")
        if output not in ('plane', 'max', 'both'):
            raise ValueError("output must be 'plane', 'max' or 'both'")
        if flags not in FLAGS:
            raise ValueError(f"unknown planner flag '{flags}': expected one of {FLAGS}")
        if mode not in ('same', 'valid'):
            raise ValueError("mode must be 'same' or 'valid'")
        widths = tuple(int(w) for w in widths)
        if widths != tuple(2**i for i in range(len(widths))):
            raise ValueError("widths must be consecutive powers of two starting at 1: (1, 2, 4, ...)")
        if len(widths) > 1 and output == 'plane':
            raise ValueError("boxcar widths are searched only with output='max' or 'both'")
        if len(widths) > 11:
            raise ValueError("the widest boxcar is 1024 samples (11 widths); downsample the data to go wider")

        if rank is not None:
            rank = np.asarray(rank, dtype=np.float32)
            if output == 'plane':
                raise ValueError("rank chooses the best mask, so it needs output='max' or 'both'")
            if rank.shape != (bank.n_mask,) or not np.all(np.isfinite(rank)) or rank.min() <= 0:
                raise ValueError(f"rank must hold a positive weight for each of the {bank.n_mask} masks")
            if rank_threshold < 0:
                raise ValueError("rank_threshold must not be negative")
        self.rank, self.rank_threshold = None if rank is None else cp.asarray(rank), float(rank_threshold)

        self.bank, self.dtype, self.output, self.widths, self.flags, self.mode = bank, dtype, output, widths, flags, mode
        self.n_shift = int(n_shift)
        self.has_batch = n_batch is not None
        self.n_batch = 1 if n_batch is None else int(n_batch)
        self.normalize = (output != 'plane') if normalize is None else bool(normalize)
        self._tail = widths[-1] - 1                          # extra output samples read by the boxcars

        # Output samples: all of them, or only those whose masks lie fully inside the data
        self.out_start, out_stop = 0, self.n_shift
        if mode == 'valid':
            lo, hi = bank.extent
            self.out_start = max(0, -lo)
            out_stop = min(self.n_shift, self.n_shift - hi - self._tail + 1)
        self.n_out = out_stop - self.out_start
        if self.n_out < 1:
            raise ValueError(f"no output samples: masks span {bank.extent}, data have {self.n_shift} samples")

        self.tree = EsamTree(bank)
        self.kernels = KernelTable(bank.kernels)
        self._ranges = {}
        self._terms = {}
        self._row_starts = {}                                # first element of each mask's row in a plane
        self._sk_tables = None                               # lookup tables of the spectral kurtosis
        self._pools = None
        self._valid = None                                   # workspace of searches with a validity mask
        self._destroyed = False
        self._groups = {}
        self.tunings: dict[tuple[int, int], Tuning] = {}     # kernel variant and geometry of each step
        self.step_times: dict[tuple[int, int], float] = {}   # measured seconds, by (src, dst)
        self._fixed = Tuning(**tuning) if tuning else None
        self._max_workspace = max_workspace

        out = self.tree.out_level
        if steps is not None:
            steps = [out if s == 'out' else int(s) for s in steps]
            if not steps or steps[0] != RAW or steps[-1] != out or sorted(set(steps)) != steps:
                raise ValueError(f"steps must increase from {RAW} (input) to {out} (output)")
            self.steps, self.planned_by = steps, 'user'
            for e in self._pairs():
                options = [t for t in (self._fixed, *DEFAULT_TUNINGS) if t is not None and self._can_run(*e, t)]
                self.tunings[e] = (options[0] if self._fixed in options
                                   else min(options, key=lambda t, e=e: self._estimate(*e, t)))
        else:
            self._choose_steps()
        self._allocate(tile)

    # ------------------------------------------------------------ planning
    @property
    def _wisdom_key(self) -> str:
        gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.device.get_device_id())['name'].decode()
        return '|'.join([self.bank.digest(), f'n{self.n_shift}', f'b{self.n_batch}', self.dtype, self.output,
                         f'w{len(self.widths)}', self.mode, gpu])

    def _choose_steps(self) -> None:
        """Pick the fastest chain of steps by dynamic programming over tree levels.

        The time of a step depends only on its source and destination level and on how it is
        run, so the fastest chain is a shortest path from the input to the output.
        """
        from .kernels.gather import DEFAULT_TUNINGS, PATIENT_TUNINGS, Tuning
        known = None if self._fixed else wisdom.recall(self._wisdom_key)
        if known is not None and not (self.flags == 'patient' and known['flags'] == 'measure'):
            steps = list(known['steps'])
            tunings = {e: Tuning(**t) for e, t in zip(zip(steps[:-1], steps[1:]), known['tunings'])}
            # Wisdom from another version may need more shared memory than there is now
            if all(self._can_run(*e, t) for e, t in tunings.items()):
                self.steps, self.tunings, self.planned_by = steps, tunings, 'wisdom'
                return
        options = (self._fixed,) if self._fixed else DEFAULT_TUNINGS
        cost = {(*e, t): self._estimate(*e, t) for e in self._edges()
                for t in {*options, DEFAULT_TUNINGS[0]} if self._can_run(*e, t)}
        total = self._adopt(cost)
        self.planned_by = 'estimate'
        if self.flags == 'estimate':
            return

        # Time every step that could be part of a better plan than the estimate
        times = self._measure([k for k, c in cost.items() if c < 1.5 * total])
        total = self._adopt(times)
        if self.flags == 'patient' and not self._fixed:
            # Try more geometries on the steps that are at all competitive
            edges = {(a, b) for (a, b, _), c in times.items() if c < total}
            times |= self._measure([(*e, t) for e in sorted(edges) for t in PATIENT_TUNINGS if self._can_run(*e, t)])
            self._adopt(times)
        self.planned_by = self.flags
        if not self._fixed:
            wisdom.remember(self._wisdom_key, {
                'steps': [int(s) for s in self.steps], 'flags': self.flags,
                'tunings': [asdict(self.tunings[e]) for e in self._pairs()]})

    def _pairs(self) -> list[tuple[int, int]]:
        """(source, destination) of each step."""
        return list(zip(self.steps[:-1], self.steps[1:]))

    def _adopt(self, cost: dict[tuple, float]) -> float:
        """Use the cheapest chain of steps, each run in its cheapest way; return the total cost."""
        edges = {}
        for (a, b, t), c in cost.items():
            if c < edges.get((a, b), (np.inf, None))[0]:
                edges[a, b] = c, t
        self.steps, total = self._shortest({e: c for e, (c, _) in edges.items()})
        self.tunings = {e: t for e, (_, t) in edges.items()}
        self.step_times = {e: c for e, (c, _) in edges.items()}
        return total

    def _can_run(self, src: int, dst: int, tuning) -> bool:
        """The shared variant needs the source windows of every product to fit in shared memory."""
        return tuning.variant == 'direct' or self._grouping(src, dst, tuning) is not None

    def _grouping(self, src: int, dst: int, tuning, n_source: int = 1):
        """Groups of the shared variant (see ``make_groups``), or None if they do not fit.

        ``n_source`` is 2 if shared memory must hold the windows of a validity mask as well.
        """
        from .kernels.gather import MAX_GRID_YZ, make_groups
        final_max = self.output != 'plane' and dst == self.tree.out_level
        tail = self._tail if final_max else 0
        budget = tuning.smem
        if final_max and tail:                      # the boxcar search needs two buffers of its own
            budget = min(budget, 12000 // n_source - 2 * (tuning.block + tail + 1))
        elif n_source > 1:
            budget = min(budget, 12000 // n_source)
        if budget < 1:
            return None
        whole_warps = tuning.block // tuning.unroll % 32 == 0     # needed to scan the windows (see ``stage``)
        key = src, dst, tuning.block, budget, whole_warps
        if key not in self._groups:
            ids, offs, kid = self._expand(src, dst)
            if dst != self.tree.out_level:
                offs = offs + self._level_ranges(dst)[0][:, None]
            klen, prefix = None, False
            if src == RAW and not self.kernels.unit:
                klen = np.append(self.bank.kernel_len, 1)[kid]
                prefix = whole_warps and self.kernels.binary and float(klen[ids != EMPTY].mean()) > 2
            elif src != RAW:
                offs = np.where(ids != EMPTY, offs - self._level_ranges(src)[0][ids], 0)
            made = None if ids.size > 20_000_000 else make_groups(ids, offs, klen, tuning.block, tail, budget, prefix)
            if made is not None and final_max and made[0]['n_group'] > MAX_GRID_YZ:
                made = None
            self._groups[key] = None if made is None else (*made, prefix)
        return self._groups[key]

    def _edges(self) -> list[tuple[int, int]]:
        """All allowed steps. The root level is skipped: the output already holds its rows."""
        out = self.tree.out_level
        nodes = [RAW, *range(max(out - 1, 1)), out]
        return [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]
                if a == RAW or min(b, self.tree.depth) - a <= MAX_STEP_LEVELS]

    @staticmethod
    def _shortest(cost: dict[tuple[int, int], float]) -> tuple[list[int], float]:
        """Cheapest chain of steps from the input to the output."""
        out = max(b for _, b in cost)
        best = {RAW: (0.0, [RAW])}
        for b in sorted({b for _, b in cost}):
            options = [(best[a][0] + c, best[a][1] + [b]) for (a, bb), c in cost.items() if bb == b and a in best]
            if options:
                best[b] = min(options)
        return best[out][1], best[out][0]

    def _estimate(self, src: int, dst: int, tuning) -> float:
        """Cost model for one step: samples written, read from global memory, and added."""
        ids, _, kid = self._expand(src, dst)
        present = ids != EMPTY
        n_add = int(present.sum())
        if tuning.variant == 'shared':
            groups, _, _ = self._grouping(src, dst, tuning)
            n_read, n_group = float(np.sum(groups['w_extra'] + tuning.block)) / tuning.block, groups['n_group']
        else:
            # The L1 cache catches rows that are read more than once by the products of a tile
            tile = np.broadcast_to(np.arange(len(ids))[:, None] // tuning.p_tile, ids.shape)[present]
            n_read = np.unique(tile * (int(ids.max()) + 1) + ids[present]).size
            n_group = tile[-1] + 1
            if src == RAW:
                n_add = int(np.append(self.bank.kernel_len, 0)[kid].sum())
        n_write = 2 * self._n_best * n_group if dst == self.tree.out_level and self._n_best else len(ids)
        n = self.n_out * self.n_batch * 1e-9
        return COST_LAUNCH + n * (COST_WRITE * n_write + COST_READ * n_read + COST_ADD * n_add)

    def _measure(self, candidates: list[tuple]) -> dict[tuple, float]:
        """Time each candidate (source, destination, tuning) on scratch data.

        The tiles are small, so that one launch usually takes less than the time slice of a
        GPU that other processes are using, and the fastest of several launches is kept.
        """
        n_batch = min(self.n_batch, 4)
        lo, hi = self.bank.extent
        budget = min(MEASURE_BYTES, 0.4 * _free_memory())
        times = {}
        for src, dst, tuning in candidates:
            final = dst == self.tree.out_level
            rows = (self.bank.n_mask if final and self.output == 'plane' else 0) + sum(
                self.tree.n_rows(lv) for lv in (src, dst) if 0 <= lv < self.tree.out_level)
            width = int(min(self.n_out, 2**14, max(budget / (4 * n_batch * max(rows, 1)), 2048)))
            size = [self._layout(lv, width).size * n_batch if 0 <= lv < self.tree.out_level else 0
                    for lv in (src, dst)]
            x = cp.zeros((self.bank.n_row, n_batch, min(self.n_shift, width + hi - lo)) if src == RAW
                         else (1, n_batch, 1), dtype=self.dtype)
            pools = cp.zeros(size[0], cp.float32), cp.zeros(size[1], cp.float32)
            out = self._empty_output(width, n_batch) if final else None
            step = self._prepare_step(src, dst, width, n_batch, tuning)
            part = self._partial_buffers(*step[2:], width, n_batch) if final and self._n_best else None
            run = lambda: self._run_step(step, x, *pools, out, 0, 0, width, n_batch, 0, part)   # noqa: E731, B023
            best = _fastest(run)
            # Scale up by the samples written; rows carry margins, so this is not just n_out / width
            grow = (self.n_out / width if final else
                    self._layout(dst, self.n_out).size / self._layout(dst, width).size)
            times[src, dst, tuning] = best * grow * (self.n_batch / n_batch)
        return times

    # ------------------------------------------------------------ tables
    def _level_ranges(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        if level not in self._ranges:
            lo, hi = self.tree.ranges(level)
            self._ranges[level] = lo, hi + self._tail
        return self._ranges[level]

    def _layout(self, level: int, width: int) -> _Layout:
        """Pack the rows of a level one after another."""
        lo, hi = self._level_ranges(level)
        length = width + hi - lo
        ptr = np.concatenate([[0], np.cumsum(-(-length // ALIGN) * ALIGN)])
        return _Layout(lo, length, ptr[:-1], int(ptr[-1]))

    def _expand(self, src: int, dst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Terms of a step as (row or product id, offset, kernel id); the kernel id is None for pool sources."""
        if (src, dst) not in self._terms:
            level0 = self.tree.levels[0]
            if src != RAW:
                self._terms[src, dst] = (*self.tree.expand(src, dst), None)
            elif dst == 0:
                n = len(level0)
                self._terms[src, dst] = level0.first[:, None], np.zeros((n, 1), np.int64), level0.second[:, None]
            else:
                ids, offs = self.tree.expand(0, dst)
                present = ids != EMPTY
                self._terms[src, dst] = (np.where(present, level0.first[ids], EMPTY), offs,
                                         np.where(present, level0.second[ids], EMPTY))
        return self._terms[src, dst]

    def _prepare_step(self, src: int, dst: int, width: int, n_batch: int, tuning, n_source: int = 1):
        """Build the GPU tables of one step for tiles of ``width`` samples."""
        from .kernels.gather import GroupTables, StepTables
        final = dst == self.tree.out_level
        ids, offs, kid = self._expand(src, dst)
        if final:
            n = self.bank.n_mask
            lo, length, ptr = np.zeros(n, np.int64), np.full(n, width), None
        else:
            lay = self._layout(dst, width)
            lo, length, ptr = lay.lo, lay.len, lay.ptr
        offs = offs + lo[:, None]                    # offsets are now relative to the start of the row
        if src != RAW:
            source = self._layout(src, width)
            pos = np.where(ids != EMPTY, source.ptr[ids] - source.lo[ids] + offs, EMPTY)
            if source.size >= 2**31:
                raise MemoryError("tile too large for 32-bit pool addresses")
            ids = pos
        groups = None
        if tuning.variant == 'shared':
            made, ids, prefix = self._grouping(src, dst, tuning, n_source)
            w_id, avail = made['w_id'], np.zeros(1, np.int32)
            if src != RAW:
                w_id = source.ptr[made['w_id']] + made['w_off']
                avail = source.len[made['w_id']] - made['w_off']
            as_gpu = lambda a: cp.asarray(a, cp.int32)   # noqa: E731
            groups = GroupTables(as_gpu(made['prod']), as_gpu(made['win']), as_gpu(w_id), as_gpu(made['w_off']),
                                 as_gpu(made['w_extra']), as_gpu(avail), as_gpu(made['w_pos']),
                                 made['n_group'], made['smem'], prefix)
        tables = StepTables(
            groups=groups,
            id=cp.asarray(ids.ravel().astype(np.int32)),
            off=None if src != RAW else cp.asarray(offs.ravel(), cp.int32),
            kid=None if src != RAW else cp.asarray(kid.ravel(), cp.int32),
            n_prod=len(ids), n_term=ids.shape[1], len=cp.asarray(length, cp.int32), max_len=int(length.max()),
            dst_pos=None if ptr is None else cp.asarray(ptr, cp.int64))
        if final:
            if self._n_best:
                norm = boxcar_norms(self.bank, self.widths) if self.normalize else np.ones((n, len(self.widths)))
                tables.scale = cp.asarray(1 / norm.ravel(), cp.float32)
            elif self.normalize:
                tables.scale = cp.asarray(1 / self.bank.norm, cp.float32)
        return src, dst, tables, tuning

    # ------------------------------------------------------------ memory
    def _tile_bytes(self, width: int, n_batch: int = 1) -> int:
        """Pool memory for one tile: the largest pair of consecutive levels, plus the partial maxima."""
        sizes = [0 if lv in (RAW, self.tree.out_level) else self._layout(lv, width).size for lv in self.steps]
        # Two buffers hold the even and odd steps
        total = 4 * (max(sizes[0::2], default=0) + max(sizes[1::2], default=0)) * n_batch
        return total + 8 * self._n_best * self._n_partial() * width * n_batch

    @property
    def _n_best(self) -> int:
        """Number of maxima that the final step keeps at each shift."""
        return {'plane': 0, 'max': 1, 'both': 2}[self.output]

    def _n_partial(self) -> int:
        """Number of partial maxima computed by the final step of a search."""
        edge = self._pairs()[-1]
        tuning = self.tunings[edge]
        if tuning.variant == 'shared':
            return self._grouping(*edge, tuning)[0]['n_group']
        return -(-self.bank.n_mask // tuning.p_tile)

    def _allocate(self, tile: int | None) -> None:
        """Choose the tile width and the number of batch elements per pass, and allocate the workspace."""
        from .kernels.gather import MAX_GRID_YZ
        limit = self._max_workspace or int(min(0.5 * _free_memory(), 8 * 2**30))

        def fits(width: int, n_batch: int, limit: int = limit) -> bool:
            inter = (self._layout(lv, width).size for lv in self.steps if 0 <= lv < self.tree.out_level)
            return self._tile_bytes(width, n_batch) <= limit and max(inter, default=0) < 2**31

        if tile is not None:
            tile = int(tile)
            if tile < 1:
                raise ValueError("tile must be at least 1")
            widths = [min(tile, self.n_out)]
        else:
            # Tiles of equal width that cover the output with little overlap. Powers of two would compute
            # up to twice the samples: a block just over 2**18 long would take three tiles of 2**17.
            limits = [w for w in (2**k for k in range(30, 0, -1)) if MIN_TILE <= w < self.n_out]
            even = [-(-self.n_out // -(-self.n_out // w)) for w in limits]
            widths = sorted({self.n_out, *(min(-(-e // 512) * 512, w) for e, w in zip(even, limits))}, reverse=True)
        max_batch = min(self.n_batch, MAX_GRID_YZ)
        batches = sorted({max_batch, *(b for b in (1, 4, 16, 64) if b < max_batch)}, reverse=True)
        options = [(w, b) for w in widths for b in batches if fits(w, b)]
        if not options:
            need = self._tile_bytes(widths[-1], 1)
            raise MemoryError(f"the plan needs {need / 2**20:.0f} MiB of workspace for one tile of {widths[-1]} "
                              f"samples, more than the limit of {limit / 2**20:.0f} MiB")
        tuned = tile is None and self.planned_by != 'user' and not self._fixed
        known = wisdom.recall(self._wisdom_key) if tuned else None
        best = tuple(known['tile']) if known and 'tile' in known else None
        if best not in options:
            # Largest tile of moderate size, or failing that the smallest tile
            small = [o for o in options if fits(*o, ESTIMATE_BYTES)]
            best = max(small, key=lambda o: o[0] * o[1]) if small else options[-1]
            if self.planned_by != 'estimate' and self.flags != 'estimate' and len(options) > 1:
                best = self._fastest_tile(options, best)
                if known and 'tile' not in known:
                    known['tile'] = [int(v) for v in best]
        self._build(*best)

    def _fastest_tile(self, options: list[tuple[int, int]], first: tuple[int, int]) -> tuple[int, int]:
        """Time whole passes over one tile, for tiles within a factor of 16 of the default size."""
        size = first[0] * first[1]
        times = {}
        lo, hi = self.bank.extent
        for width, n_batch in options:
            if not size / 16 <= width * n_batch <= 16 * size:
                continue
            self._build(width, n_batch)
            x = cp.zeros((self.bank.n_row, n_batch, min(self.n_shift, width + hi - lo)), dtype=self.dtype)
            out = self._empty_output(width, n_batch)
            passes = -(-self.n_out // width) * -(-self.n_batch // n_batch)
            times[width, n_batch] = passes * _fastest(lambda: self._run_pass(x, out, 0, 0, n_batch, 0))   # noqa: B023
            del x, out
        return min(times, key=times.get)

    def _build(self, width: int, n_batch: int) -> None:
        """Allocate the workspace and lookup tables for one tile shape."""
        self._pools = self._part = self._prepared = self._valid = None    # free the old ones first
        self.tile, self.batch_chunk = width, n_batch
        self._prepared = [self._prepare_step(a, b, width, n_batch, self.tunings[a, b]) for a, b in self._pairs()]
        sizes = [0 if lv in (RAW, self.tree.out_level) else self._layout(lv, width).size for lv in self.steps]
        self._pools = [cp.empty(max(sizes[k::2], default=0) * n_batch, cp.float32) for k in (0, 1)]
        self._part = self._partial_buffers(*self._prepared[-1][2:], width, n_batch) if self._n_best else None

    def _partial_buffers(self, tables, tuning, width: int, n_batch: int) -> tuple[cp.ndarray, cp.ndarray]:
        from .kernels.gather import search_groups
        n = self._n_best * search_groups(tables, tuning)[0] * n_batch * width
        return cp.empty(n, cp.float32), cp.empty(n, cp.int32)

    @property
    def workspace_bytes(self) -> int:
        """GPU memory held by the plan: pools, partial maxima and lookup tables."""
        self._check_alive()
        arrays, steps = [*self._pools, *(self._part or ())], list(self._prepared)
        if self._valid:
            pools, step, part, n_full = self._valid
            arrays += [*pools, *part, n_full]
            steps.append(step)
        return sum(a.nbytes for a in arrays) + sum(t.nbytes for _, _, t, _ in steps)

    def _valid_workspace(self) -> tuple:
        """Pools, final step, partial maxima and mask sizes for a validity mask, made on first use."""
        if self._valid is None:
            from .kernels.gather import DEFAULT_TUNINGS
            src, dst = self._pairs()[-1]
            tuning = self.tunings[src, dst]
            if tuning.variant == 'shared' and self._grouping(src, dst, tuning, 2) is None:
                tuning = DEFAULT_TUNINGS[0]                # shared memory cannot hold both sources
            step = self._prepare_step(src, dst, self.tile, self.batch_chunk, tuning, 2)
            self._valid = ([cp.empty_like(p) for p in self._pools], step,
                           self._partial_buffers(*step[2:], self.tile, self.batch_chunk),
                           cp.asarray(self.bank.n_cells, cp.float32))
        return self._valid

    def _incomplete_tiles(self, valid: cp.ndarray, starts: list[int]) -> np.ndarray:
        """Whether the masks of each tile reach a sample that is not valid, or outside the data."""
        lo, hi = self.bank.extent
        first = np.array(starts) + self.out_start + lo
        stop = np.array(starts) + self.out_start + self.tile + hi + self._tail - 1
        bad = cp.zeros(self.n_shift + 1, cp.int32)
        cp.cumsum(~valid.all(axis=tuple(range(valid.ndim - 1))), out=bad[1:])
        inside = [cp.asarray(np.clip(a, 0, self.n_shift)) for a in (first, stop)]
        return (first < 0) | (stop > self.n_shift) | (bad[inside[1]] > bad[inside[0]]).get()

    def destroy(self) -> None:
        """Release the GPU memory of the plan. The plan cannot be executed afterwards."""
        self._pools = self._part = self._prepared = self._sk_tables = self.rank = self._valid = None
        self._row_starts = {}
        self._destroyed = True

    def _check_alive(self) -> None:
        if self._destroyed:
            raise RuntimeError("this plan has been destroyed")

    def __enter__(self) -> EsamPlan:
        return self

    def __exit__(self, *exc) -> None:
        self.destroy()

    # ------------------------------------------------------------ execution
    @property
    def input_shape(self) -> tuple[int, ...]:
        """Shape of the data: (n_row, n_shift), or (n_row, n_batch, n_shift) with a batch."""
        return (self.bank.n_row, *((self.n_batch,) if self.has_batch else ()), self.n_shift)

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape of the output plane, or of each array of a ``SearchResult``."""
        batch = (self.n_batch,) if self.has_batch else ()
        return ((self.bank.n_mask, *batch, self.n_out) if self.output == 'plane' else (*batch, self.n_out))

    def _empty_output(self, width: int | None = None, n_batch: int | None = None):
        if width is None:
            shape = self.output_shape
        elif self._n_best:
            shape = (n_batch, width)
        else:
            shape = (self.bank.n_mask, n_batch, width)
        if self.output == 'plane':
            return cp.empty(shape, cp.float32)
        return tuple(cp.empty(shape, t) for t in (cp.float32, cp.int32) * self._n_best)

    def execute(self, x: cp.ndarray, out: cp.ndarray | None = None, valid: cp.ndarray | None = None,
                min_valid: float = 0.5) -> cp.ndarray | SearchResult | JointResult:
        """Evaluate the bank on one block of data.

        The data may be a strided view (for example ``x.transpose(1, 0, 2)`` to put a leading
        beam axis second) as long as the shift axis is contiguous; no copy is made.

        Args:
            x (cp.ndarray): Data of shape ``input_shape`` and the dtype of the plan.
            out (cp.ndarray): Optional C-contiguous float32 array of shape ``output_shape`` to
                write to. Used only with ``output='plane'``.
            valid (cp.ndarray): Optional boolean array of shape ``input_shape``, for searches
                with binary masks: False marks samples to leave out, which must be zero in ``x``.
                Each S/N is then divided by the noise of the valid samples alone before the best
                mask is chosen, also where masks reach outside the data. The search takes about
                twice as long on tiles where samples are missing, and the plan about twice the
                memory. For widths above 1 the noise is estimated from the fraction of the
                filter's total weight on valid samples, which is exact where the same fraction
                is missing at every position across the filter.
            min_valid (float): Smallest fraction of valid samples. Masks with fewer give 0.

        Returns:
            cp.ndarray, SearchResult or JointResult: The output plane, or for ``output='max'`` the
            maximum over masks and widths at each shift. ``output='both'`` gives two of these.

        Raises:
            ValueError: If the shape, dtype or memory layout does not match the plan.
        """
        self._check_alive()
        if not isinstance(x, cp.ndarray):
            raise TypeError("x must be a CuPy array: use cupy.asarray to copy it to the GPU")
        if x.shape != self.input_shape or x.dtype.name != self.dtype:
            raise ValueError(f"the plan is for {self.dtype} data of shape {self.input_shape}, "
                             f"got {x.dtype} {x.shape}")
        if x.strides[-1] != x.itemsize and self.n_shift > 1:
            raise ValueError("the shift axis (last axis) must be contiguous: use cupy.ascontiguousarray")
        if not 0 < min_valid <= 1:
            raise ValueError("min_valid must be in (0, 1]")
        can_correct = self.output != 'plane' and self.bank.is_binary and self.normalize
        if valid is not None:
            if not can_correct:
                raise ValueError("valid needs a normalized search (output='max' or 'both') with binary masks")
            if not isinstance(valid, cp.ndarray) or valid.shape != self.input_shape or valid.dtype != bool:
                raise ValueError(f"valid must be a boolean CuPy array of shape {self.input_shape}")
        if x.dtype.kind == 'f':
            finite = cp.isfinite(x)
            if not bool(finite.all()):
                x = cp.where(finite, x, x.dtype.type(0))
                if can_correct:
                    valid = finite if valid is None else valid & finite
        if out is None:
            out = self._empty_output()
        elif self.output != 'plane' or out.shape != self.output_shape or out.dtype != np.float32 \
                or not out.flags.c_contiguous:
            raise ValueError(f"out must be a C-contiguous float32 plane of shape {self.output_shape}")

        # The last tile overlaps the one before it, so that all tiles are equally wide
        starts = [min(i, self.n_out - self.tile) for i in range(0, self.n_out, self.tile)]
        missing = np.zeros(len(starts), bool) if valid is None else self._incomplete_tiles(valid, starts)
        counts = valid.astype(self.dtype, order='C') if missing.any() else None
        if counts is not None and len(self.steps) == 2 and not _same_layout(counts, x):
            x = cp.ascontiguousarray(x)                 # one kernel reads both with the same strides
        for b0 in range(0, self.n_batch, self.batch_chunk):
            nb = min(self.batch_chunk, self.n_batch - b0)
            for o0, incomplete in zip(starts, missing):
                self._run_pass(x, out, o0, b0, nb, self.out_start, (counts, min_valid) if incomplete else None)
        if self.output == 'plane':
            return out
        n = len(self.widths)
        results = [SearchResult(snr, arg // n, arg % n) if n > 1 else SearchResult(snr, arg, cp.zeros_like(arg))
                   for snr, arg in zip(out[0::2], out[1::2])]
        return results[0] if self.output == 'max' else JointResult(narrow=results[1], wide=results[0])

    __call__ = execute

    def kurtosis(self, x: cp.ndarray, result: SearchResult | None = None, *, n_acc: float = 1.0,
                 shift_offset=None, row_offset=None) -> cp.ndarray:
        """Spectral kurtosis along the tracks of the plan (see ``jetsum.kurtosis``).

        A plan with ``output='max'`` or 'both' needs a ``result`` of its own and gives the SK along
        the best mask at each shift, widened by its best boxcar. That reads each track once, so it
        adds little to the search. To get the SK only at a list of hits, use ``jetsum.kurtosis_at``.

        A plan with ``output='plane'`` gives the SK of every mask at every shift, and needs
        masks of one sample per slice. It evaluates the tree twice more, on the power and on
        its square, and needs workspace for one more plane (or one tile of it).

        Args:
            x (cp.ndarray): The data that were given to ``execute``.
            result (SearchResult): Output of ``execute``, for a plan with ``output='max'``, or
                either part of it for ``output='both'``.
            n_acc (float): Spectra accumulated in one sample of the data.
            shift_offset (array): Background to add to each sample, shape (n_shift,) or
                (n_batch, n_shift): ``level / scale`` of the normalization.
            row_offset (array): Background to add to each row, shape (n_row,) or (n_batch, n_row).

        Returns:
            cp.ndarray: float32, shape ``output_shape``. NaN where fewer than two samples of the
            track lie inside the data, or where their total power is zero.
        """
        from .kurtosis import _offsets, kurtosis_at
        self._check_alive()
        if x.shape != self.input_shape:
            raise ValueError(f"the plan is for data of shape {self.input_shape}, got {x.shape}")
        if x.strides[-1] != x.itemsize and self.n_shift > 1:
            raise ValueError("the shift axis (last axis) must be contiguous: use cupy.ascontiguousarray")
        offsets = dict(shift_offset=shift_offset, row_offset=row_offset)
        if self.output != 'plane':
            if result is None:
                raise ValueError("pass the result of this plan: the SK is measured along its best masks")
            if isinstance(result, LorentzianResult):
                raise ValueError("the widths of a Lorentzian result are not boxcars of this plan: "
                                 "use NarrowbandSearch.kurtosis on its hits")
            shift = cp.arange(self.out_start, self.out_start + self.n_out)
            batch = cp.arange(self.n_batch)[:, None] if self.has_batch else 0
            width = cp.asarray(self.widths, dtype=cp.int32)[result.width]
            return kurtosis_at(self.bank, x, result.mask, shift, batch, width, n_acc=n_acc, **offsets)
        if not self.kernels.unit:
            raise ValueError("the SK plane needs masks of one sample per slice; for wider masks use output='max' "
                             "or jetsum.kurtosis_at")
        # Restore the background, so that the samples are proportional to power again
        so, ro = _offsets(shift_offset, row_offset, self.n_batch, self.bank.n_row, self.n_shift)
        y = cp.asarray(x, dtype=cp.float32)
        if so is not None:
            y = y + (so if self.has_batch else so[0])
        if ro is not None:
            y = y + (ro.T[:, :, None] if self.has_batch else ro.T)
        out = self._empty_output()
        self._kurtosis_plane(y, out, n_acc)
        return out

    def _kurtosis_plane(self, y: cp.ndarray, out: cp.ndarray, n_acc: float) -> None:
        """Write the SK plane of power ``y`` to ``out``, one tile at a time."""
        from .kernels.gather import MAX_GRID_YZ
        from .kernels.kurtosis import module
        n_mask, n_slice = self.bank.n_mask, self.bank.n_slice
        if self._sk_tables is None:
            present, starts = self.bank.kernel_id != EMPTY, self.bank.starts
            lo = np.where(present, starts, np.iinfo(np.int32).max).min(axis=1)
            hi = np.where(present, starts, np.iinfo(np.int32).min).max(axis=1) + 1
            norm = self.bank.norm if self.normalize else np.ones(n_mask)
            self._sk_tables = [cp.asarray(np.ascontiguousarray(a, dtype=t)) for a, t in (
                (starts, np.int32), (present, np.int32), (lo, np.int32), (hi, np.int32),
                (present.sum(axis=1), np.int32), (norm, np.float32))]
        combine = module('float32', cp.cuda.device.get_device_id()).get_function('esam_kurtosis_plane')
        workspace = cp.empty(n_mask * self.batch_chunk * self.tile, cp.float32)
        square = y * y
        for b0 in range(0, self.n_batch, self.batch_chunk):
            nb = min(self.batch_chunk, self.n_batch - b0)
            part = y[:, b0:b0 + nb] if y.ndim == 3 else y
            total = workspace[:n_mask * nb * self.tile].reshape(n_mask, nb, self.tile)
            for i in range(0, self.n_out, self.tile):
                o0 = min(i, self.n_out - self.tile)
                # Sums go to the workspace and sums of squares to the output, which is then
                # replaced by the SK. Tiles that overlap are simply computed again.
                self._run_pass(part, total, 0, 0, nb, self.out_start + o0)
                self._run_pass(square, out, o0, b0, nb, self.out_start)
                combine((-(-self.tile // 256), min(n_mask, MAX_GRID_YZ), nb), (256, 1, 1),
                        (total, out.ravel()[b0 * self.n_out + o0:], *self._sk_tables,
                         np.int32(n_mask), np.int32(n_slice), np.int32(self.tile),
                         np.int64(self.tile), np.int64(nb * self.tile),
                         np.int64(self.n_out), np.int64(self.n_batch * self.n_out),
                         np.int64(self.out_start + o0), np.int64(self.n_shift), np.float32(n_acc)))

    def _run_pass(self, x, out, o0: int, b0: int, nb: int, start: int, valid: tuple | None = None) -> None:
        """Run every step for one tile. The two pools take turns as source and destination.

        ``valid`` holds the validity mask in the dtype of the data, and ``min_valid``. It goes
        through the same steps as the data, in pools of its own, and joins them in the last.
        """
        for k, step in enumerate(self._prepared):
            cp.cuda.nvtx.RangePush(f'esam {_name(step[0], self.tree)} -> {_name(step[1], self.tree)}')
            where = out, o0, b0, self.tile, nb, start
            source, target, part, extra = self._pools[k % 2], self._pools[1 - k % 2], self._part, None
            if valid is not None:
                pools, last, valid_part, n_full = self._valid_workspace()
                if step[1] == self.tree.out_level:
                    step, part, extra = last, valid_part, (valid[0], pools[k % 2], n_full, valid[1])
                else:
                    self._run_step(step, valid[0], pools[k % 2], pools[1 - k % 2], *where)
            self._run_step(step, x, source, target, *where, part, extra)
            cp.cuda.nvtx.RangePop()

    def _run_step(self, step, x, pool_src, pool_dst, out, o0: int, b0: int, width: int, nb: int,
                  start: int, part=None, valid=None) -> None:
        """Launch one step for the tile of outputs [o0, o0 + width) and batch elements [b0, b0 + nb)."""
        from .kernels import gather as kg
        src, dst, tables, tuning = step
        raw, final = src == RAW, dst == self.tree.out_level
        common = dict(kernels=self.kernels if raw else None, dtype=x.dtype.name if raw else 'float32',
                      tuning=tuning, n_batch=nb)
        if raw:
            size = x.itemsize
            batch = x.strides[1] // size if x.ndim == 3 else 0
            data = x[:, b0:] if x.ndim == 3 else x
            common.update(src_batch=batch, row_stride=x.strides[0] // size, t0=start + o0, n_shift=x.shape[-1])
        else:
            data = pool_src
            common.update(src_batch=self._layout_size(src, width))
        if not final:
            kg.gather(data, pool_dst, tables, dst_batch=self._layout_size(dst, width), **common)
        elif self.output == 'plane':
            n_out, n_batch = out.shape[-1], out.shape[1] if out.ndim == 3 else 1
            stride = n_out * n_batch
            if stride not in self._row_starts:
                self._row_starts[stride] = cp.arange(self.bank.n_mask, dtype=cp.int64) * stride
            tables.dst_pos = self._row_starts[stride]
            kg.gather(data, out.ravel()[b0 * n_out + o0:], tables, dst_batch=n_out, **common)
        else:
            n_out = out[0].shape[-1]
            offset = b0 * n_out + o0
            best = [a.ravel()[offset:] for a in out]
            counts = None
            if valid is not None:
                mask, pool, n_full, min_valid = valid
                if raw and not _same_layout(mask, x):
                    raise ValueError("a plan of a single step needs C-contiguous data when valid is given")
                source = (mask[:, b0:] if x.ndim == 3 else mask) if raw else pool
                counts = source, n_full, min_valid
            kg.search(data, *part, *best[:2], tables, width=width, n_width=len(self.widths), out_batch=n_out,
                      out_narrow=tuple(best[2:]) or None, valid=counts,
                      rank=self.rank, threshold=self.rank_threshold, **common)

    def _layout_size(self, level: int, width: int) -> int:
        key = ('size', level, width)
        if key not in self._ranges:
            self._ranges[key] = self._layout(level, width).size
        return self._ranges[key]

    # ------------------------------------------------------------ reporting
    def describe(self) -> str:
        """Human-readable account of the plan, like ``fftw_print_plan``."""
        self._check_alive()
        lines = [f"EsamPlan ({self.planned_by}): {self.bank.n_mask} masks, data {self.input_shape} {self.dtype}, "
                 f"output {self.output} {self.output_shape}"]
        for a, b, t, tune in self._prepared:
            ids = self._expand(a, b)[0]
            geometry = f"block {tune.block}/{tune.unroll}, " + (
                f"smem {tune.smem}" if tune.variant == 'shared' else f"p_tile {tune.p_tile}")
            took = f", {self.step_times[a, b] * 1e3:.3f} ms" if (a, b) in self.step_times else ''
            lines.append(f"  {_name(a, self.tree):>8} -> {_name(b, self.tree):<8} {tune.variant:<6} {t.n_prod:>7} rows, "
                         f"{(ids != EMPTY).sum() / len(ids):6.1f} terms/row, {geometry}{took}")
        lines.append(f"  tile {self.tile} samples x {self.batch_chunk} batch, "
                     f"workspace {self.workspace_bytes / 2**20:.1f} MiB")
        return "\n".join(lines)

    def __repr__(self) -> str:
        if self._destroyed:
            return "<EsamPlan: destroyed>"
        return f"<EsamPlan: {self.input_shape} -> {self.output_shape}, steps {self.steps}, {self.planned_by}>"


def _name(level: int, tree: EsamTree) -> str:
    """Name of a level in descriptions and profiler ranges."""
    return 'input' if level == RAW else 'output' if level == tree.out_level else f'level {level}'


def _same_layout(a: cp.ndarray, b: cp.ndarray) -> bool:
    """Whether two arrays of equal shape and dtype have the same strides. Those of axes of length 1 do not matter."""
    return all(n == 1 or sa == sb for n, sa, sb in zip(a.shape, a.strides, b.strides))


def _fastest(run, budget: float = 0.06, n_max: int = 12) -> float:
    """Shortest time of several GPU launches, s. The first launch, which may compile, is not counted."""
    run()
    cp.cuda.Device().synchronize()
    best, spent = np.inf, 0.0
    for _ in range(n_max):
        tic = time.perf_counter()
        run()
        cp.cuda.Device().synchronize()
        took = time.perf_counter() - tic
        best, spent = min(best, took), spent + took
        if spent > budget:
            break
    return best


def _free_memory() -> int:
    """Free GPU memory, counting blocks cached by CuPy's memory pool."""
    return cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()


def plan_masks(bank: MaskBank, n_shift: int, n_batch: int | None = None, **kwargs) -> EsamPlan:
    """Plan the evaluation of a mask bank on blocks of ``n_shift`` samples.

    Args:
        bank (MaskBank): Masks to evaluate.
        n_shift (int): Samples along the shift axis of each data block.
        n_batch (int): Number of beams, polarizations or blocks evaluated together. The data
            then have shape (n_row, n_batch, n_shift). None means that there is no batch axis.
        dtype (str): Data type of the input: float32, float16, uint8, int8, uint16 or int16.
        output (str): 'plane' returns every mask at every shift, shape (n_mask, n_shift).
            'max' returns only the best mask at each shift, which is faster and needs far
            less memory. 'both' returns two such results from one pass, as a ``JointResult``:
            the best mask at a width of one sample, and the best mask and width. They equal the
            outputs of two plans with ``output='max'``, one with ``widths=(1,)`` and the ``rank``
            given here, the other with all ``widths`` and no ``rank``.
        widths (tuple of int): With ``output='max'`` or 'both', also search running sums of these widths
            along the shift axis: consecutive powers of two from 1.
        normalize (bool): Divide each mask's output by its noise, so that the output is a S/N
            for white noise of unit variance (default: except for ``output='plane'``).
        mode (str): 'same' returns ``n_shift`` samples, taking data outside the block as zero.
            'valid' returns only samples whose masks all lie inside the block.
        flags (str): 'estimate' chooses the steps from a cost model, without timing anything.
            'measure' (default) times the candidate steps. 'patient' also tunes the launch
            geometry.
        steps (list of int): Evaluate through exactly these tree levels, bypassing the planner.
        tuning (dict): Run every step this way, where it can: ``{'variant': 'direct' or 'shared',
            'block': ..., 'unroll': ..., 'p_tile': ..., 'smem': ...}``.
        max_workspace (int): Limit on workspace memory in bytes (default: half of the free GPU
            memory, up to 8 GiB). Problems are split into tiles along the shift axis to fit.
        tile (int): Tile width in samples (default: chosen by the planner).
        rank (array): With ``output='max'`` or 'both', a positive weight for each mask. Masks whose S/N
            exceeds ``rank_threshold`` are then compared by S/N times weight instead of by S/N.
            The S/N that is returned stays that of the chosen mask. Use this where a wide mask
            and a narrow one collect the same signal, and the narrow one describes it better.
        rank_threshold (float): See ``rank``. It may be changed between calls through the
            ``rank_threshold`` attribute of the plan.

    Returns:
        EsamPlan: Call it on each block of data.
    """
    return EsamPlan(bank, n_shift, n_batch, **kwargs)
