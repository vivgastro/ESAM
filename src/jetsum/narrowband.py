"""Narrowband technosignature searches: drifting, accelerating, pulsed and multi-line tones."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from .bank import EMPTY, MaskBank
from .config import ConfigMixin
from .gpu import cp
from .kurtosis import kurtosis_at
from .lorentzian import DEFAULT_LORENTZIAN_WIDTHS, LorentzianPlan, plan_lorentzian
from .plan import EsamPlan, plan_masks
from .signals import Sweeps, greedy_prune


@dataclass(unsafe_hash=True)
class NarrowbandConfig(ConfigMixin):
    """Settings of a narrowband search.

    Trials are laid out in two parameters that are nearly independent: the total shift over
    the observation, in channels, and the sag, the largest departure of an accelerating track
    from a straight line, also in channels.

    Configurations with equal settings are equal and have the same hash, so they can be used as keys
    of a cache. Make changed copies with ``dataclasses.replace`` rather than changing one in place.

    Args:
        n_time (int): Integrations (rows) per observation.
        tsamp (float): Length of an integration, s.
        foff (float): Channel width, Hz (signed, as in filterbank headers).
        max_drift (float): Largest mean drift rate, Hz/s.
        min_drift (float): Smallest mean drift rate, Hz/s (default: ``-max_drift``).
        max_accel (float): Largest drift acceleration of either sign, Hz/s^2. Zero searches
            straight tracks only.
        smearing (bool or str): Widen the mask in each integration to the channels that the tone
            crosses during it. True or 'exact' finds them from the position of the tone at the
            start and end of each integration, for the best S/N averaged over the position within
            a channel at which the tone starts (see ``exact_masks``). 'boxcar' widens a track of
            one channel per integration, centred, to the number of channels that the tone drifts in
            one integration, rounded down but at least one. On a straight track, every integration
            has the same width. False sums one channel per integration.
        plan (str): Drift trials: 'optimal' (every whole-channel shift, times ``step``), 'stepped'
            (whole-channel shifts whose spacing doubles every ``n_time`` trials, counted from zero
            drift) or 'hybrid' (every whole-channel shift up to 4 channels per integration, then a
            spacing that doubles whenever the drift rate does). At high drift rates smearing widens
            the masks, and larger steps then lose little S/N. 'hybrid' has more trials than
            'stepped' and suits ``tracks='shared'``, which makes it about as fast.
        step (float): Spacing of candidate trials, in channels.
        threshold (float): Thin the candidates, keeping at least this fraction of the S/N of
            each candidate's own mask (see ``jetsum.signals.greedy_prune``). None keeps all.
        n_boxcar (int): Search intrinsic signal widths of 1, 2, 4, ... 2^(n_boxcar-1) channels.
            The running sums are applied on top of the smearing, and the S/N of every
            combination is normalized by its own noise.
        rank (str): How the best trial of a channel is chosen among those above the detection
            threshold. 'snr' takes the highest S/N. 'mean' takes the highest S/N divided by
            the square root of the smearing width. A signal wider than the widest boxcar
            otherwise ends up at high drift rates, where the masks are widest.
        kurtosis (str): Spectral kurtosis (SK) reported for each hit (see ``jetsum.kurtosis``).
            'track' follows one channel per integration, whatever the smearing. 'mask' uses
            all the power that the mask and the boxcar collect in each integration. None skips it.
        pulse_period (float): Period of a pulsed beacon, s. None means a continuous tone.
        pulse_duty (float): Fraction of the period for which the beacon is on.
        pulse_phases (int): Number of pulse phases (default: enough to overlap by half a pulse).
        lines (tuple of float): Offsets of the lines of a multi-line signal, Hz, relative to
            the reported frequency. Their powers are added.
        shifts (array of float): Explicit drift trials, in place of ``max_drift``, ``min_drift``
            and ``plan``, which must keep their defaults. Each is the total shift of a tone from
            the first integration to the last, in channels, positive towards higher channel
            numbers, and need not be whole. Its drift rate is ``shift * foff / span``. The trials
            keep this order in ``NarrowbandSearch.trials`` and in the results. ``step`` then
            spaces only the sags of accelerating tracks. Stored as a tuple.
        tracks (str): 'separate' fits the mask of every trial on its own. 'shared' builds straight
            tracks that drift by more than 2 channels per integration from pieces that
            neighbouring trials have in common, so that a search needs fewer sums (see
            ``shared_masks``). It needs ``smearing=True``. None means 'shared' if ``plan`` is 'hybrid'
            and ``smearing`` is True, otherwise 'separate'.
    """
    n_time: int
    tsamp: float
    foff: float
    max_drift: float = 4.0
    min_drift: float | None = None
    max_accel: float = 0.0
    smearing: bool | str = True
    plan: str = 'optimal'
    step: float = 1.0
    threshold: float | None = None
    n_boxcar: int = 1
    rank: str = 'snr'
    kurtosis: str | None = None
    pulse_period: float | None = None
    pulse_duty: float = 0.5
    pulse_phases: int | None = None
    lines: tuple[float, ...] = (0.0,)
    shifts: tuple[float, ...] | None = None
    tracks: str | None = None

    def __post_init__(self) -> None:
        # Tuples of plain floats can be compared, hashed and written to YAML. Adding 0.0 turns -0.0 into 0.0
        self.lines = tuple((np.atleast_1d(np.asarray(self.lines, float)) + 0.0).tolist())
        if self.shifts is not None:
            shifts = np.asarray(self.shifts, float)
            if shifts.ndim != 1 or shifts.size == 0 or not np.all(np.isfinite(shifts)):
                raise ValueError("shifts must be a 1-D array of at least one finite number of channels")
            self.shifts = tuple((shifts + 0.0).tolist())
            unused = [f.name for f in fields(self)
                      if f.name in ('max_drift', 'min_drift', 'plan') and getattr(self, f.name) != f.default]
            if unused:
                raise ValueError(f"shifts replaces {', '.join(unused)}: give one or the other")
        if self.n_time < 2 or self.tsamp <= 0 or self.foff == 0:
            raise ValueError("n_time must be at least 2, tsamp positive and foff non-zero")
        if self.min_drift is None:
            if self.max_drift < 0:
                raise ValueError("max_drift must be non-negative when min_drift is not given")
        elif self.min_drift > self.max_drift:
            raise ValueError("min_drift is larger than max_drift")
        if self.plan not in ('optimal', 'stepped', 'hybrid'):
            raise ValueError("plan must be 'optimal', 'stepped' or 'hybrid'")
        if self.smearing == 'exact':
            self.smearing = True
        if self.smearing not in (True, False, 'boxcar'):
            raise ValueError("smearing must be True (or 'exact'), 'boxcar' or False")
        if self.tracks not in (None, 'separate', 'shared'):
            raise ValueError("tracks must be 'separate', 'shared' or None")
        if self.tracks == 'shared' and self.smearing is not True:
            raise ValueError("tracks='shared' needs smearing=True: its pieces are as wide as the smearing")
        if self.rank not in ('snr', 'mean'):
            raise ValueError("rank must be 'snr' or 'mean'")
        if self.kurtosis not in (None, 'track', 'mask'):
            raise ValueError("kurtosis must be 'track', 'mask' or None")
        if self.step <= 0 or self.max_accel < 0 or self.n_boxcar < 1:
            raise ValueError("step must be positive, max_accel non-negative and n_boxcar at least 1")
        if self.threshold is not None and self.smearing is not True:
            raise ValueError("threshold needs smearing=True: S/N recovery is computed for swept tones")
        if self.pulse_period is not None:
            if self.pulse_period <= 0 or not np.isfinite(self.pulse_period):
                raise ValueError("pulse_period must be positive")
            if not 0 < self.pulse_duty <= 1:
                raise ValueError("pulse_duty must be in (0, 1]")
        if self.pulse_phases is not None and self.pulse_phases < 1:
            raise ValueError("pulse_phases must be at least 1")

    @property
    def shares_tracks(self) -> bool:
        """Whether fast tracks are built from shared pieces (see ``tracks``)."""
        return self.tracks == 'shared' or (self.tracks is None and self.plan == 'hybrid' and self.smearing is True)

    @property
    def span(self) -> float:
        """Time between the centres of the first and last integrations, s."""
        return (self.n_time - 1) * self.tsamp

    @property
    def drift_step(self) -> float:
        """Drift rate that moves a tone by one channel over ``span``, Hz/s (positive)."""
        return abs(self.foff) / self.span

    @property
    def accel_step(self) -> float:
        """Drift acceleration that bends a track by one channel, Hz/s^2 (positive)."""
        return 8 * abs(self.foff) / self.span**2


#: Starting points for common searches; pass any other setting as a keyword.
NARROWBAND_PRESETS: dict[str, dict] = {
    # One channel per integration for every whole-channel shift: a plain sum along each track
    'unsmeared': dict(smearing=False),
    # Matched filter: smearing correction and boxcars of up to 32 channels combined
    'matched': dict(smearing='boxcar', n_boxcar=6, rank='mean', kurtosis='track'),
    # Straight tracks with drift smearing matched in every integration, thinned to 95 % of the S/N
    'smeared': dict(smearing=True, step=0.5, threshold=0.95),
    # Curved tracks: transmitters on close-in planets, satellites, long observations
    'accelerated': dict(smearing=True, step=0.5, threshold=0.9, max_accel=1e-3),
    # Continuous-wave beacon that is on for a quarter of the time
    'pulsed': dict(smearing=True, threshold=0.9, pulse_duty=0.25),
}


def narrowband_preset(name: str, **settings) -> NarrowbandConfig:
    """Configuration from ``NARROWBAND_PRESETS``, with any setting overridden by keyword.

    Args:
        name (str): 'unsmeared', 'matched', 'smeared', 'accelerated' or 'pulsed'.
        **settings: Any ``NarrowbandConfig`` setting. ``n_time``, ``tsamp`` and ``foff`` are
            required.
    """
    if name not in NARROWBAND_PRESETS:
        raise ValueError(f"unknown preset '{name}': expected one of {tuple(NARROWBAND_PRESETS)}")
    return NarrowbandConfig(**{**NARROWBAND_PRESETS[name], **settings})


def _shift_grid(cfg: NarrowbandConfig) -> np.ndarray:
    """Total shifts of the drift trials, in channels: those given, or a grid in order of increasing drift rate."""
    if cfg.shifts is not None:
        return np.array(cfg.shifts)
    hi = cfg.max_drift / cfg.drift_step
    lo = -hi if cfg.min_drift is None else cfg.min_drift / cfg.drift_step
    if cfg.plan == 'stepped':
        first, last = int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9))
        n_max, pos, at, step = max(abs(first), abs(last)), [], 0, 1
        while at <= n_max:                      # n_time trials at each step size, then double it
            pos.append(at + step * np.arange(cfg.n_time))
            at += step * cfg.n_time
            step *= 2
        grid = np.concatenate([-np.concatenate(pos), *pos, [first, last]])
        grid = np.unique(grid[(grid >= first) & (grid <= last)]).astype(float)
    elif cfg.plan == 'hybrid':
        first, last = int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9))
        k = np.arange(first, last + 1)
        # Whole multiples of the spacing at each shift, and the end points
        spacing = _piece_step(np.abs(k) / (cfg.n_time - 1)).astype(int)
        grid = k[(k % spacing == 0) | (k == first) | (k == last)].astype(float)
    else:
        k = np.arange(np.ceil(lo / cfg.step - 1e-9), np.floor(hi / cfg.step + 1e-9) + 1)
        grid = k * cfg.step
    if grid.size == 0:
        raise ValueError("no drift trials lie in the requested range")
    # Positive drift moves to lower channels when foff is negative
    return grid if cfg.foff > 0 else -grid


def _track(cfg: NarrowbandConfig, shift: np.ndarray, sag: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Channel offset from the start frequency at time ``t`` (in integrations), shape (n_trial, len(t))."""
    n = cfg.n_time - 1
    curve = np.where(sag == 0, 0, 1)[:, None] * 4 * sag[:, None] * (t / n) * (1 - t / n)
    return shift[:, None] * t / n - curve


def tone_sweeps(cfg: NarrowbandConfig, shift: np.ndarray, sag: np.ndarray | float = 0.0,
                active: np.ndarray | None = None) -> Sweeps:
    """Channels swept in each integration by tones that start at the centre of a channel.

    Args:
        cfg (NarrowbandConfig): Observation parameters.
        shift (array): Total shift of each tone over the observation, in channels.
        sag (array): Sag of each track, in channels.
        active (array): Integrations in which each tone is on.
    """
    shift = np.atleast_1d(np.asarray(shift, float))
    sag = np.broadcast_to(np.asarray(sag, float), shift.shape)
    i = np.arange(cfg.n_time)
    a, b = _track(cfg, shift, sag, i - 0.5) + 0.5, _track(cfg, shift, sag, i + 0.5) + 0.5
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    # A curved track may turn around within an integration: include its extreme point
    with np.errstate(divide='ignore', invalid='ignore'):
        turn = np.where(sag != 0, (cfg.n_time - 1) * (0.5 - shift / (8 * sag)), np.nan)
    inside = np.abs(i - turn[:, None]) < 0.5
    if inside.any():
        tt = np.where(np.isfinite(turn), turn, 0)
        n = cfg.n_time - 1
        ext = (shift * tt / n - 4 * sag * (tt / n) * (1 - tt / n))[:, None] + 0.5
        lo, hi = np.where(inside, np.minimum(lo, ext), lo), np.where(inside, np.maximum(hi, ext), hi)
    return Sweeps(lo, hi, active)


def exact_masks(sweeps: Sweeps) -> MaskBank:
    """Masks of the 'exact' smearing correction, for tones that may start anywhere in a channel.

    A tone that crosses at least one channel per integration gets the mask with the highest S/N
    averaged over starting positions. Slower tones get the best mask for a start at the centre of
    a channel. It covers fewer channels, and the trials at neighbouring drift rates, whose tracks
    step at other times, already make up for the starting position.
    """
    n_on = np.maximum(sweeps.active.sum(axis=1), 1)
    crossed = ((sweeps.hi - sweeps.lo) * sweeps.active).sum(axis=1) / n_on
    fast = crossed[:, None] >= 1 - 1e-9
    first, last = (np.where(fast, mean, centred) for mean, centred in zip(sweeps.edges('mean'), sweeps.edges('snr')))
    return MaskBank.from_tracks(first, np.where(sweeps.active, last - first + 1, 0))


#: Integrations in a piece of a shared track (four rows are summed by two levels of the ESAM tree)
PIECE_ROWS = 4


def _piece_step(rate: np.ndarray) -> np.ndarray:
    """Range of drift rates that share pieces at each drift rate, both in channels per integration.

    It is a power of two, at least 1, and between a quarter and a half of the drift rate above 2.
    It is also the spacing of the 'hybrid' trials, in channels of total shift.
    """
    return 2.0 ** np.maximum(np.floor(np.log2(np.maximum(rate, 1.0))) - 1, 0)


def shared_masks(n_time: int, shift: np.ndarray) -> MaskBank:
    """Masks of straight, smeared tracks, built from pieces that neighbouring drift rates share.

    ESAM adds up each partial sum once, however many masks use it. Masks fitted one by one round to
    channels at different times, and so have few partial sums in common. Here a track is a chain of
    pieces of ``PIECE_ROWS`` integrations. The drift rates are divided into blocks, and all
    pieces of a block have one of four slopes, spread evenly over the block. A trial takes the nearest
    slope, and shifts each piece by whole channels to follow its own track. A block of ``n_time - 1``
    'hybrid' trials then needs only four different sums for each group of ``PIECE_ROWS`` integrations.

    The slope of a piece differs from that of the track by up to a sixth of the width of a block, so the
    piece departs from the track by up to a quarter of that width. This is small beside the smearing at
    high drift rates, but not below about 2 channels per integration, where ``exact_masks`` is better.

    Args:
        n_time (int): Integrations in a track.
        shift (array): Total shift of each track, in channels. Opposite shifts give mirrored masks.

    Returns:
        MaskBank: One mask per shift, for tones that start at the centre of a channel on average.
    """
    shift = np.atleast_1d(np.asarray(shift, float))
    rate = np.abs(shift) / (n_time - 1)
    step = _piece_step(rate)
    first = np.floor(rate / step) * step                                    # lowest drift rate of the block
    slope = first + step * np.floor(3 * (rate - first) / step + 0.5) / 3    # nearest of its four slopes
    width = np.maximum(np.floor(slope + 0.5), 1).astype(np.int64)           # channels crossed per integration
    t = np.arange(n_time)
    piece = np.floor(slope[:, None] * (t % PIECE_ROWS) + 0.5)
    # Whole channels between the track and each piece, averaged over the integrations of the piece
    edges = np.arange(0, n_time, PIECE_ROWS)
    rows = np.diff(np.append(edges, n_time))
    offset = np.floor(np.add.reduceat(rate[:, None] * t - piece, edges, axis=1) / rows + 0.5)
    starts = (piece + np.repeat(offset, rows, axis=1)).astype(np.int64) - (width[:, None] - 1) // 2
    starts = np.where(shift[:, None] < 0, -(starts + width[:, None] - 1), starts)
    return MaskBank.from_tracks(starts, np.broadcast_to(width[:, None], starts.shape))


class NarrowbandSearch:
    """Trials and mask bank of a narrowband search.

    Args:
        config (NarrowbandConfig): Settings of the search.

    Attributes:
        trials (dict of arrays): One entry per mask, in the order of the masks: ``drift_rate`` (mean drift, Hz/s),
            ``drift_start`` (drift at the first integration, Hz/s), ``accel`` (Hz/s^2),
            ``shift`` and ``sag`` (channels), and ``pulse_phase`` (fraction of a period).
        bank (MaskBank): Masks; the summation axis is time and the shift axis is frequency.
        track_bank (MaskBank): Track of one channel per integration for each trial. Its output at
            channel c follows the tone that starts at c, whatever the smearing.
        n_candidate (int): Number of trials before thinning.
    """

    def __init__(self, config: NarrowbandConfig):
        self.config = cfg = config
        n_sag = int(np.floor(cfg.max_accel / cfg.accel_step / cfg.step + 1e-9))
        sags = np.arange(-n_sag, n_sag + 1) * cfg.step
        phases = self._phases()
        shift, sag, phase = (a.ravel() for a in np.meshgrid(_shift_grid(cfg), sags, phases, indexing='ij'))
        active = None
        if cfg.pulse_period is not None:
            t = np.arange(cfg.n_time) * cfg.tsamp / cfg.pulse_period
            # Round before the comparison, so that an edge on a sample is not decided by rounding error
            active = np.round((t[None, :] - phase[:, None]) % 1.0, 9) % 1.0 < cfg.pulse_duty
            some = active.any(axis=1)
            shift, sag, phase, active = shift[some], sag[some], phase[some], active[some]
        self.n_candidate = len(shift)

        if cfg.smearing is True:
            sweeps = tone_sweeps(cfg, shift, sag, active)
            bank = exact_masks(sweeps)
            if cfg.shares_tracks:
                # Pieces are too coarse for slow or curved tracks, which keep their own masks
                fast = (sag == 0) & (np.abs(shift) > 2 * (cfg.n_time - 1))
                (first, width), (shared_first, shared_width) = bank.to_tracks(), shared_masks(cfg.n_time, shift).to_tracks()
                bank = MaskBank.from_tracks(np.where(fast[:, None], shared_first, first),
                                            np.where(fast[:, None] & sweeps.active, shared_width, width))
            if cfg.threshold is not None:
                # Phases differ by large shifts in S/N: keep them apart in the neighbour search
                keep = greedy_prune(sweeps, bank, np.stack([shift, sag, phase * 1e6], axis=1), cfg.threshold)
                shift, sag, phase, bank = shift[keep], sag[keep], phase[keep], bank.subset(keep)
                active = None if active is None else active[keep]
        i = np.arange(cfg.n_time)
        offset = _track(cfg, shift, sag, i)
        # Round half away from zero, so that the tracks of opposite drift rates mirror each other
        starts = (np.sign(offset) * np.floor(np.abs(offset) + 0.5)).astype(np.int64)
        on = np.ones(starts.shape, int) if active is None else active.astype(int)
        track = MaskBank.from_tracks(starts, on)
        if cfg.smearing == 'boxcar':
            # Channels drifted in one integration, rounded down but at least 1. The small number
            # keeps rounding error from turning an exact 3 into 2.
            rate = np.abs(_track(cfg, shift, sag, i + 0.5) - _track(cfg, shift, sag, i - 0.5))
            width = np.maximum(np.floor(rate + 1e-9).astype(int), 1)
            bank = MaskBank.from_tracks(starts - width // 2, width * on)
        elif not cfg.smearing:
            bank = track

        lines = np.round(np.asarray(cfg.lines, float) / cfg.foff).astype(int)
        if lines.size != 1 or lines[0] != 0:
            bank, track = MaskBank.stack(bank, lines), MaskBank.stack(track, lines)
        self.bank, self.track_bank = bank, track
        to_drift, to_accel = cfg.foff / cfg.span, 8 * cfg.foff / cfg.span**2
        # Adding 0.0 turns -0.0 into 0.0
        self.trials = {'drift_rate': shift * to_drift + 0.0, 'drift_start': (shift - 4 * sag) * to_drift + 0.0,
                       'accel': sag * to_accel + 0.0, 'shift': shift + 0.0, 'sag': sag + 0.0, 'pulse_phase': phase}

    def _phases(self) -> np.ndarray:
        cfg = self.config
        if cfg.pulse_period is None:
            return np.zeros(1)
        n = cfg.pulse_phases or int(np.ceil(2 / cfg.pulse_duty))
        return np.arange(n) / n

    @property
    def widths(self) -> tuple[int, ...]:
        """Boxcar widths searched, in channels."""
        return tuple(2**i for i in range(self.config.n_boxcar))

    @property
    def rank_weights(self) -> np.ndarray | None:
        """Weight of each trial when the best one is chosen: 1 / sqrt(mean smearing width), or None for 'snr'."""
        if self.config.rank == 'snr':
            return None
        used = (self.bank.kernel_id != EMPTY).sum(axis=1)
        return 1 / np.sqrt(self.bank.n_cells / used)

    def plan(self, n_chan: int, n_beam: int | None = 1, output: str = 'max', **kwargs) -> EsamPlan:
        """Plan the search for data of shape (n_time, n_beam, n_chan).

        Args:
            n_chan (int): Channels per gulp.
            n_beam (int): Beams, or None for data of shape (n_time, n_chan).
            output (str): 'max' for the best trial in each channel, 'plane' for all trials. 'both'
                gives two results from one pass, for about the cost of 'max': ``narrow``, the best
                trial one channel wide, chosen by ``config.rank``, and ``wide``, the trial and
                boxcar width with the highest S/N.
            **kwargs: Passed to ``plan_masks``. The output is normalized to S/N by default. With
                ``rank='mean'``, set ``rank_threshold`` to the detection threshold (default 10).
        """
        kwargs.setdefault('normalize', True)
        if output != 'plane':
            kwargs.setdefault('widths', self.widths)
            kwargs.setdefault('rank', self.rank_weights)
        return plan_masks(self.bank, n_chan, n_beam, output=output, **kwargs)

    def lorentzian_plan(self, n_chan: int, n_beam: int | None = 1, *,
                        widths=DEFAULT_LORENTZIAN_WIDTHS, output: str = 'both',
                        **kwargs) -> LorentzianPlan:
        """Plan a Lorentzian matched-filter bank search for data of shape ``(n_time, n_beam, n_chan)``.

        Args:
            n_chan (int): Channels per gulp.
            n_beam (int): Beams, or None for data of shape ``(n_time, n_chan)``.
            widths (sequence of int or float): Lorentzian FWHM widths in channels
                (default: ``(1, 3, 8, 20, 50, 120)``).
            output (str): ``'both'`` (default: single-channel ``narrow`` + Lorentzian ``wide``)
                or ``'max'`` (Lorentzian bank only).
            **kwargs: Passed to ``plan_lorentzian`` (e.g. ``width_tol``, ``flags``, ``chunk``).

        Returns:
            LorentzianPlan: Reusable GPU plan for the Lorentzian filter bank.
        """
        kwargs.setdefault('normalize', True)
        if output == 'both':
            kwargs.setdefault('rank', self.rank_weights)
        return plan_lorentzian(self.bank, n_chan, n_beam, widths=widths, output=output, **kwargs)

    def kurtosis(self, x: cp.ndarray, hits: dict[str, np.ndarray], n_acc: float = 1.0, shift_offset=None,
                 row_offset=None) -> np.ndarray:
        """Spectral kurtosis of each hit, along the tracks chosen by ``config.kurtosis``.

        Args:
            x (cp.ndarray): The data that were searched.
            hits (dict): Output of ``jetsum.find_hits``.
            n_acc (float): Spectra accumulated in one sample of the data.
            shift_offset (array): Background of each channel in units of the noise, shape
                (n_chan,) or (n_beam, n_chan): ``level / scale`` of the normalization.
            row_offset (array): Background to add to each integration, shape (n_time,) or
                (n_beam, n_time).
        """
        kwargs = dict(n_acc=n_acc, shift_offset=shift_offset, row_offset=row_offset)
        # Lorentzian widths may be fractions, and their templates are centred on the hit's channel
        width = np.maximum(np.rint(hits['width']).astype(int), 1)
        centred = np.asarray(hits.get('centred', False))
        if self.config.kurtosis == 'mask':
            start = hits['channel'] - np.where(centred, (width - 1) // 2, 0)
            return kurtosis_at(self.bank, x, hits['mask'], start, hits['beam'], width, **kwargs).get()
        # A boxcar starts at the hit's channel; the track runs through its middle
        middle = hits['channel'] + np.where(centred, 0, width // 2)
        return kurtosis_at(self.track_bank, x, hits['mask'], middle, hits['beam'], **kwargs).get()

    def summary(self) -> str:
        """Description of the trials."""
        cfg, t = self.config, self.trials
        lines = [f"Narrowband search: {self.bank.n_mask} trials"
                 + (f" ({self.n_candidate} before thinning to {cfg.threshold:.0%} S/N)" if cfg.threshold else ''),
                 f"  data          {cfg.n_time} x {cfg.tsamp:g} s, channels of {cfg.foff:g} Hz",
                 f"  drift rate    {t['drift_rate'].min():g} to {t['drift_rate'].max():g} Hz/s "
                 f"(one channel: {cfg.drift_step:.3g} Hz/s)"]
        if cfg.max_accel:
            lines.append(f"  acceleration  {t['accel'].min():.3g} to {t['accel'].max():.3g} Hz/s^2 "
                         f"(one channel: {cfg.accel_step:.3g} Hz/s^2)")
        if cfg.pulse_period is not None:
            lines.append(f"  pulses        period {cfg.pulse_period:g} s, duty cycle {cfg.pulse_duty:g}, "
                         f"{len(self._phases())} phases")
        if len(cfg.lines) > 1:
            lines.append(f"  lines         {len(cfg.lines)} at {', '.join(f'{x:g}' for x in cfg.lines)} Hz")
        how = {True: 'exact, in every integration', False: 'not corrected', 'boxcar': 'boxcar of the mean drift'}
        if cfg.shares_tracks:
            lines.append("  tracks        built from shared pieces above 2 channels per integration")
        lines.append(f"  smearing      {how[cfg.smearing]}; best trial by "
                     f"{'S/N' if cfg.rank == 'snr' else 'S/N per root smearing channel'}")
        lines.append(f"  boxcar widths {self.widths} channels; masks span {self.bank.extent} channels")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<NarrowbandSearch: {self.bank.n_mask} trials, {self.config.n_time} integrations>"


def with_settings(config: NarrowbandConfig, **changes) -> NarrowbandConfig:
    """Copy of a configuration with some settings changed."""
    return replace(config, **changes)
