"""Narrowband and FRB planners, and end-to-end recovery of injected signals."""
from dataclasses import replace

import numpy as np
import pytest

from jetsum import (DMPlan, EsamTree, FRBConfig, NarrowbandConfig, NarrowbandSearch, Sweeps, dispersion_delay,
                    find_hits, frb_preset, greedy_prune, narrowband_preset, plan_masks, snr_recovery)
from jetsum.frb import K_DM, normalize_channels, pulse_sweeps
from jetsum.gpu import cp
from jetsum.narrowband import tone_sweeps, with_settings
from jetsum.testvectors import frb_vector, narrowband_vector

VOYAGER = dict(n_time=16, tsamp=18.253611, foff=-2.7939677)


# ---------------------------------------------------------------- signal model
def test_sweeps_conserve_power(rng):
    lo = rng.uniform(5, 20, (10, 6))
    s = Sweeps(lo, lo + rng.exponential(2, lo.shape) * (rng.random(lo.shape) > 0.3))
    for i in range(10):
        np.testing.assert_allclose(s.render(i, 80).sum(axis=1), 1, rtol=1e-6)
        np.testing.assert_allclose(s.ideal_snr[i], np.sqrt(np.sum(s.render(i, 80)**2)), rtol=1e-6)


def test_snr_matches_rendered_masks(rng):
    lo = rng.uniform(5, 20, (6, 8))
    s = Sweeps(lo, lo + rng.exponential(2, lo.shape), rng.random(lo.shape) > 0.2)
    for quantise in ('all', 'snr'):
        bank = s.masks(quantise)
        for i in range(6):
            mask = np.pad(bank.to_dense(i), ((0, 0), (bank.extent[0], 0)))
            signal = s.render(i, mask.shape[1])
            expected = np.sum(mask * signal) / np.sqrt(np.sum(mask**2))
            np.testing.assert_allclose(s.snr(i, bank, np.array([i]))[0, 0], expected, rtol=1e-5)


def test_snr_quantisation_is_optimal(rng):
    """No other choice of edge samples, tried exhaustively, gives a better binary mask."""
    from itertools import product
    lo = rng.uniform(5, 10, (30, 4))
    s = Sweeps(lo, lo + rng.uniform(0, 4, lo.shape))
    best = s.masks('snr')
    for i in range(30):
        cells = s.render(i, 20)
        options = [[row[a:b] for a in range(20) for b in range(a + 1, 21) if (row[a:b] > 0).all()
                    and (row > 0).sum() - (b - a) <= 2] for row in cells]
        top = max(sum(p.sum() for p in pick) / np.sqrt(sum(len(p) for p in pick)) for pick in product(*options))
        assert s.snr(i, best, np.array([i]))[0, 0] >= top - 1e-6


def mean_snr(s, first, width, n_start=16):
    """S/N of each signal averaged over starting positions within a sample, at the best shift for each."""
    out = 0
    for p in (np.arange(n_start) + 0.5) / n_start - 0.5:
        moved = Sweeps(s.lo + p, s.hi + p, s.active)
        power = [moved.power_before(slice(None), first + d + width) - moved.power_before(slice(None), first + d)
                 for d in range(-2, 3)]
        out = out + np.max(np.sum(power, axis=2), axis=0) / n_start
    return out / np.sqrt(np.sum(width * s.active, axis=1))


def test_mean_masks_are_optimal(rng):
    """No other mask, tried exhaustively, has a higher S/N averaged over starting positions."""
    from itertools import product
    lo = rng.uniform(5, 6, (12, 3))
    s = Sweeps(lo, lo + rng.uniform(0, 3.5, lo.shape))
    first, last = s.edges('mean')
    runs = [(a, w) for a in range(3, 8) for w in range(1, 6)]
    every = np.array(list(product(runs, repeat=3)))                     # (mask, slice, start and width)
    for i in range(len(lo)):
        many = Sweeps(np.repeat(s.lo[i:i + 1], len(every), axis=0), np.repeat(s.hi[i:i + 1], len(every), axis=0))
        top = mean_snr(many, every[..., 0], every[..., 1]).max()
        one = Sweeps(s.lo[i:i + 1], s.hi[i:i + 1])
        # The range of starting positions is tried in steps of 1/8 sample, so allow a small loss
        assert mean_snr(one, first[i:i + 1], (last - first + 1)[i:i + 1])[0] >= 0.995 * top


def test_mean_masks_of_long_sweeps(rng):
    """The samples in the middle of long sweeps are kept, and slices that are off stay empty."""
    lo = rng.uniform(-50, 50, (20, 8))
    s = Sweeps(lo, lo + rng.uniform(5, 40, lo.shape), rng.random(lo.shape) > 0.3)
    first, last = s.edges('mean')
    on = s.active
    assert np.all(np.abs(first - s.lo)[on] < 2.5) and np.all(np.abs(last + 1 - s.hi)[on] < 2.5)
    assert np.array_equal(s.masks('mean').kernel_id >= 0, on)
    with pytest.raises(ValueError, match='quantise'):
        s.masks('median')


# ---------------------------------------------------------------- narrowband
def test_exact_masks_suit_all_starting_positions():
    """Whole numbers of channels per integration need no extra channel, and slower drifts keep their gain."""
    kw = dict(n_time=16, tsamp=1.0, foff=1.0, max_drift=9.0)
    exact, boxcar = (NarrowbandSearch(NarrowbandConfig(smearing=v, **kw)) for v in ('exact', 'boxcar'))
    s = tone_sweeps(exact.config, exact.trials['shift'])
    snr, ref = (mean_snr(s, b.starts, b.kernel_len[b.kernel_id]) for b in (exact.bank, boxcar.bank))
    ratio, crossed = snr / ref, np.abs(exact.trials['shift']) / 15
    assert ratio.min() > 0.999
    for n in (2, 4, 8):
        width = exact.bank.kernel_len[exact.bank.kernel_id[np.isclose(crossed, n)]]
        assert width.shape == (2, 16) and np.all(width == n)
    assert ratio[np.isclose(crossed, 28 / 15)] == pytest.approx(1.2, abs=0.02)
    # Opposite drifts have mirrored masks
    ends = exact.bank.starts + exact.bank.kernel_len[exact.bank.kernel_id] - 1
    fast = crossed >= 1
    np.testing.assert_array_equal(exact.bank.starts[fast], -ends[::-1][fast])


@pytest.mark.gpu
@pytest.mark.parametrize('n_boxcar, floor, mean', [(1, 0.96, 1.008), (4, 0.97, 1.003)])
def test_exact_smearing_against_boxcar(n_boxcar, floor, mean):
    """S/N without noise of tones at 8 starting positions, with trials ranked by S/N per smearing channel."""
    kw = dict(max_drift=4.5, plan='stepped', rank='mean', n_boxcar=n_boxcar, **VOYAGER)
    rates, start = np.arange(0.05, 4.0, 0.05), (np.arange(8) + 0.5) / 8 - 0.5
    snr = {}
    for smearing in ('exact', 'boxcar'):
        search = NarrowbandSearch(NarrowbandConfig(smearing=smearing, **kw))
        s = tone_sweeps(search.config, np.repeat(rates * search.config.span / VOYAGER['foff'], 8))
        offset = np.tile(start, len(rates))[:, None]
        s = Sweeps(s.lo + offset, s.hi + offset)
        x = 25 * np.stack([s.render(i, 1024, 512) for i in range(len(s))], axis=1)       # S/N 100 before smearing
        found = search.plan(1024, len(s), output='both', flags='estimate', rank_threshold=8.0)(cp.asarray(x))
        score = cp.where(found.narrow.snr > 8, found.narrow.snr * cp.asarray(search.rank_weights)[found.narrow.mask], 0)
        peak = cp.take_along_axis(found.narrow.snr, score.argmax(axis=1)[:, None], axis=1)[:, 0]
        if n_boxcar > 1:
            peak = cp.maximum(peak, found.wide.snr.max(axis=1))
        snr[smearing] = peak.get().reshape(-1, 8).mean(axis=1)
    ratio = snr['exact'] / snr['boxcar']
    assert ratio.min() > floor and ratio.mean() > mean and ratio.max() > 1.04, (ratio.min(), ratio.mean(), ratio.max())


@pytest.mark.gpu
def test_joint_plan_equals_two_plans():
    """One pass gives the results of two plans: one channel wide with a rank, and all widths by S/N."""
    s = NarrowbandSearch(narrowband_preset('matched', max_drift=4.0, plan='stepped', smearing='exact', **VOYAGER))
    x = np.random.default_rng(6).normal(size=(16, 2, 20_000)).astype('f4')
    x[:, 0, 5000:5040] += 3
    x[:, 1, 9000] += 9
    x = cp.asarray(x)
    kw = dict(flags='estimate', rank_threshold=8.0)
    joint = s.plan(20_000, 2, output='both', **kw)(x)
    for got, plan in ((joint.narrow, s.plan(20_000, 2, widths=(1,), **kw)), (joint.wide, s.plan(20_000, 2, rank=None, **kw))):
        for a, b in zip(got, plan(x)):
            cp.testing.assert_array_equal(a, b)


def test_whole_channel_grid():
    s = NarrowbandSearch(narrowband_preset('unsmeared', max_drift=0.5, **VOYAGER))
    step = 2.7939677 / (15 * 18.253611)
    np.testing.assert_allclose(np.diff(s.trials['drift_rate']), step)
    m = np.argmin(np.abs(s.trials['drift_rate'] + 7 * step))         # negative drift, negative foff: to higher channels
    assert s.bank.starts[m].tolist() == [int(np.floor(7 * i / 15 + 0.5)) for i in range(16)]
    np.testing.assert_array_equal(s.bank.starts, -s.bank.starts[::-1])


# Total shifts in no particular order, some of them not whole
SHIFTS = np.array([3.0, -40.0, 0.0, 17.5, -2.25, 66.0])


@pytest.mark.parametrize('foff', [2.7939677, -2.7939677])
def test_explicit_trials(foff):
    """Given shifts replace the grid, keep their order, and lead to the same masks as a grid does."""
    kw = dict(n_time=16, tsamp=18.253611, foff=foff, smearing='boxcar')
    s = NarrowbandSearch(NarrowbandConfig(shifts=SHIFTS, **kw))
    np.testing.assert_array_equal(s.trials['shift'], SHIFTS)
    np.testing.assert_allclose(s.trials['drift_rate'], SHIFTS * foff / (15 * 18.253611))
    assert np.array_equal(np.sign(s.track_bank.to_tracks()[0][:, -1]), np.sign(SHIFTS))    # positive: to higher channels
    grid = NarrowbandSearch(NarrowbandConfig(max_drift=1.0, plan='stepped', **kw))
    again = NarrowbandSearch(NarrowbandConfig(shifts=grid.trials['shift'], **kw))
    assert again.bank.digest() == grid.bank.digest()
    for name, values in grid.trials.items():
        np.testing.assert_array_equal(again.trials[name], values)


def test_explicit_trials_with_other_settings():
    """The order is kept through thinning, and every shift gets all sags and pulse phases."""
    shifts = np.random.default_rng(3).permutation(np.arange(-60, 61) / 2)
    kw = dict(shifts=shifts, **VOYAGER)
    kept = NarrowbandSearch(NarrowbandConfig(threshold=0.9, **kw)).trials['shift']
    index = [int(np.flatnonzero(shifts == k)[0]) for k in kept]
    assert 10 < len(kept) < len(shifts) and index == sorted(index)
    cfg = NarrowbandConfig(shifts=SHIFTS, max_accel=1e-3, step=2.0, pulse_period=73.0, **VOYAGER)
    trials = NarrowbandSearch(cfg).trials
    np.testing.assert_array_equal(trials['shift'], np.repeat(SHIFTS, len(trials['shift']) // len(SHIFTS)))
    assert set(np.diff(np.unique(trials['sag']))) == {2.0}


def test_config_as_key(tmp_path):
    """Equal settings are equal and have equal hashes, whichever sequences were given."""
    a = NarrowbandConfig(shifts=SHIFTS, lines=[0, 100], **VOYAGER)
    b = NarrowbandConfig(shifts=SHIFTS.tolist(), lines=(0.0, 100.0), **VOYAGER)
    assert a == b and hash(a) == hash(b) and {a: 1}[b] == 1
    assert a != with_settings(a, shifts=SHIFTS[::-1]) and a != with_settings(a, shifts=None)
    a.to_yaml(tmp_path / 'search.yaml')
    assert NarrowbandConfig.from_yaml(tmp_path / 'search.yaml') == a
    assert hash(NarrowbandConfig(**VOYAGER)) == hash(NarrowbandConfig(smearing='exact', **VOYAGER))


@pytest.mark.parametrize('bad, message', [
    (dict(shifts=[]), '1-D'), (dict(shifts=[[1.0, 2.0]]), '1-D'), (dict(shifts=[1.0, np.nan]), 'finite'), (dict(shifts=3.0), '1-D'),
    (dict(shifts=SHIFTS, max_drift=1.0), 'replaces max_drift'), (dict(shifts=SHIFTS, min_drift=0.0), 'replaces min_drift'),
    (dict(shifts=SHIFTS, plan='stepped'), 'replaces plan')])
def test_explicit_trial_errors(bad, message):
    with pytest.raises(ValueError, match=message):
        NarrowbandConfig(**VOYAGER, **bad)


def track_sums(x, shifts, smear=False, boxcar=1):
    """S/N of drifting tones by definition: rounded tracks, widened by the drift per integration, then by a boxcar.

    Args:
        x (array): Data, shape (n_time, n_chan).
        shifts (array): Total shift of each track, in channels.
        smear (bool): Widen each track to the whole channels drifted in one integration.
        boxcar (int): Width of the running sum applied afterwards.
    """
    n_time, n_chan = x.shape
    out = np.empty((len(shifts), n_chan))
    for i, shift in enumerate(shifts):
        rate = shift / (n_time - 1)
        width = max(int(abs(rate) + 1e-9), 1) if smear else 1
        weights = np.convolve(np.ones(width), np.ones(boxcar))
        total = np.zeros(n_chan)
        for t in range(n_time):
            at = int(np.sign(rate) * np.floor(abs(rate) * t + 0.5)) - width // 2 - boxcar // 2
            for k, w in enumerate(weights):
                c = np.arange(n_chan) + at + k
                inside = (c >= 0) & (c < n_chan)
                total[inside] += w * x[t, c[inside]]
        out[i] = total / np.sqrt(n_time * np.sum(weights**2))
    return out


@pytest.mark.gpu
@pytest.mark.parametrize('foff', [2.7939677, -2.7939677])
@pytest.mark.parametrize('trials', [dict(max_drift=1.0), dict(max_drift=1.0, min_drift=-0.3, plan='stepped'), dict(shifts=SHIFTS)])
def test_plane_against_direct_sums(rng, trials, foff):
    """Trials and S/N of the drift-frequency plane, for each way to lay out the trials and two beams."""
    s = NarrowbandSearch(narrowband_preset('unsmeared', n_time=16, tsamp=18.253611, foff=foff, **trials))
    whole = 97                                                    # 1 Hz/s moves a tone by 97.998 channels
    if 'shifts' not in trials:
        expected = np.arange(-whole, whole + 1)
        if 'plan' in trials:                                      # 16 trials spaced by 1, then by 2, 4, ... and both ends
            half = np.concatenate([np.arange(16), 16 + 2 * np.arange(16), 48 + 4 * np.arange(13)])
            expected = np.unique(np.concatenate([-half[half <= 29], half, [-29, whole]]))
        np.testing.assert_array_equal(s.trials['shift'], expected * np.sign(foff))
    x = rng.normal(size=(16, 2, 600)).astype('f4')
    plane = s.plan(600, 2, output='plane', flags='estimate')(cp.asarray(x)).get()
    for beam in range(2):
        np.testing.assert_allclose(plane[:, beam], track_sums(x[:, beam], s.trials['shift']), atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize('boxcar', [1, 2, 5, 16])
def test_plane_of_matched_filter(rng, boxcar):
    """Every trial of a boxcar combined with the smearing correction, for even and odd widths."""
    s = NarrowbandSearch(NarrowbandConfig(max_drift=2.0, plan='stepped', smearing='boxcar', **VOYAGER))
    x = rng.normal(size=(16, 600)).astype('f4')
    plane = plan_masks(s.bank.widened(boxcar), 600, normalize=True, flags='estimate')(cp.asarray(x)).get()
    assert s.bank.kernel_len.max() > 5
    np.testing.assert_allclose(plane, track_sums(x, s.trials['shift'], smear=True, boxcar=boxcar), atol=2e-5)


@pytest.fixture(scope='module')
def observation():
    """Power in two beams with a bandpass slope and a gain drift: raw, and normalized with the offsets that the SK needs."""
    rng, n_acc, n_chan = np.random.default_rng(4), 102, 2**15
    cfg = NarrowbandConfig(**VOYAGER)
    # Channel, drift rate (Hz/s), S/N and width of each tone. All are steady, and only in the first beam
    tones = [(5000, 0.0, 80.0, 1), (14000, 1.5, 80.0, 1), (25000, -3.0, 120.0, 12)]
    power = rng.gamma(n_acc, size=(16, 2, n_chan)) / np.sqrt(n_acc)                  # noise of 1 about a level of 10.1
    for channel, drift, snr, width in tones:
        copies = [dict(channel=channel - width // 2 + k, drift=drift, snr=snr / np.sqrt(width)) for k in range(width)]
        power[:, 0] += narrowband_vector(cfg, n_chan, copies, noise=0.0)[:, 0]
    level = np.sqrt(n_acc) * np.linspace(1.0, 1.05, 16)[:, None]                     # the gain drifts by 5 %
    row = np.broadcast_to(level - level.mean(), (16, 2))
    power += row[:, :, None]
    bandpass = np.linspace(1, 2, n_chan)
    x = power - level.mean() - row[:, :, None]
    # What a pipeline keeps from its normalization: level / scale of each channel, and the level of each integration
    offsets = dict(n_acc=n_acc, shift_offset=np.full((2, n_chan), level.mean(), 'f4'), row_offset=row.T.astype('f4'))
    return cfg, tones, power * bandpass, bandpass, x.astype('f4'), offsets


@pytest.mark.gpu
def test_kurtosis_plane_of_normalized_data(observation):
    """The offsets restore the power, and the SK follows the one-channel track whatever the smearing."""
    cfg, _, power, bandpass, x, offsets = observation
    part = slice(4000, 6000)
    cut = {**offsets, 'shift_offset': offsets['shift_offset'][:, part]}
    planes = []
    for smearing in (False, 'boxcar', True):
        s = NarrowbandSearch(with_settings(cfg, max_drift=1.0, smearing=smearing))
        with plan_masks(s.track_bank, 2000, 2, output='plane', flags='estimate') as plan:
            planes.append(plan.kurtosis(cp.asarray(x[:, :, part]), **cut).get())
    np.testing.assert_array_equal(planes[0], planes[1])
    np.testing.assert_array_equal(planes[0], planes[2])
    shifts = s.trials['shift']
    # From the power itself, along tracks that stay inside the band
    y = (power / bandpass)[:, :, part]
    c = np.arange(200, 1800)
    for i in range(0, len(shifts), 13):
        offset = np.sign(shifts[i]) * np.floor(np.abs(shifts[i]) * np.arange(16) / 15 + 0.5)
        track = np.stack([y[t][:, c + int(offset[t])] for t in range(16)])
        sk = (102 * 16 + 1) / 15 * (16 * np.sum(track**2, axis=0) / np.sum(track, axis=0)**2 - 1)
        np.testing.assert_allclose(planes[0][i][:, c], sk, atol=3e-3, rtol=3e-3)


@pytest.mark.gpu
@pytest.mark.parametrize('smearing', [True, 'boxcar'])
def test_hits_of_several_widths(observation, smearing):
    """Channel, drift rate, width and SK of the hits of a matched filter, from arrays alone."""
    cfg, tones, _, _, x, offsets = observation
    s = NarrowbandSearch(narrowband_preset('matched', smearing=smearing, **VOYAGER))
    x = cp.asarray(x)
    with s.plan(x.shape[2], 2, flags='estimate', rank_threshold=12.0) as plan:
        hits = find_hits(plan(x), 12.0, int(np.diff(s.bank.extent)[0]), plan.widths)
    sk = s.kurtosis(x, hits, **offsets)
    order = np.argsort(hits['channel'])
    assert len(order) == 3 and np.all(hits['beam'] == 0)
    # A boxcar covers `width` channels from the channel of the hit: report the middle one
    centre = (hits['channel'] + hits['width'] // 2)[order]
    np.testing.assert_allclose(centre, [t[0] for t in tones], atol=8)
    np.testing.assert_allclose(s.trials['drift_rate'][hits['mask'][order]], [t[1] for t in tones], atol=0.07)
    assert hits['width'][order[0]] == 1 and hits['width'][order[2]] in (8, 16)
    assert np.all(hits['snr'][order] > 0.7 * np.array([t[2] for t in tones]))
    # The same numbers as in the plane of all trials
    with plan_masks(s.track_bank, x.shape[2], 2, output='plane', flags='estimate') as plan:
        plane = plan.kurtosis(x, **offsets)
        np.testing.assert_allclose(sk[order], plane[hits['mask'][order], 0, centre].get(), rtol=5e-3, atol=2e-3)
    assert sk[order[0]] < 0.5                                     # steady, although the gain drifts


def test_stepped_plan():
    s = NarrowbandSearch(NarrowbandConfig(max_drift=1.0, plan='stepped', **VOYAGER))
    shift = np.sort(s.trials['shift'])
    assert set(np.diff(shift[shift >= 0])[:15]) == {1} and set(np.diff(shift[(shift >= 16) & (shift <= 46)])) == {2}


def test_hybrid_plan():
    """Whole-channel trials up to 4 channels per integration, then a spacing that doubles with the drift rate."""
    kw = dict(plan='hybrid', **VOYAGER)
    step = 2.7939677 / (15 * 18.253611)
    shift = np.sort(NarrowbandSearch(NarrowbandConfig(max_drift=391.5 * step, **kw)).trials['shift'])
    np.testing.assert_array_equal(shift, -shift[::-1])
    for lo, hi, spacing in ((0, 60, 1), (60, 120, 2), (120, 240, 4), (240, 384, 8), (384, 391, 7)):       # 391: the end point
        assert set(np.diff(shift[(shift >= lo) & (shift <= hi)])) == {spacing}
    assert shift[-1] == 391
    some = NarrowbandSearch(NarrowbandConfig(min_drift=99.5 * step, max_drift=130.5 * step, **kw)).trials
    np.testing.assert_array_equal(np.sort(np.abs(some['shift'])), [*range(100, 121, 2), 124, 128, 130])
    assert np.all(np.diff(some['drift_rate']) > 0)


@pytest.mark.parametrize('n_time', [2, 5, 13, 16, 60])
def test_shared_tracks(n_time):
    """Shared masks follow the tone, mirror each other, and leave slow tracks to the exact masks."""
    cfg = NarrowbandConfig(n_time=n_time, tsamp=1.0, foff=1.0, max_drift=25.0, plan='hybrid')
    s, separate = NarrowbandSearch(cfg), NarrowbandSearch(replace(cfg, tracks='separate'))
    shift = s.trials['shift']
    np.testing.assert_array_equal(shift, separate.trials['shift'])
    (start, width), (start_sep, width_sep) = s.bank.to_tracks(), separate.bank.to_tracks()
    slow = np.abs(shift) <= 2 * (n_time - 1)
    np.testing.assert_array_equal(start[slow], start_sep[slow])
    np.testing.assert_array_equal(width[slow], width_sep[slow])
    np.testing.assert_array_equal(start[::-1], -(start + width - 1))
    rate = np.abs(shift) / (n_time - 1)
    # Off by a quarter of the block, half a channel for each of three roundings, and half for an even width
    error = np.abs(start + (width - 1) / 2 - shift[:, None] * np.arange(n_time) / (n_time - 1)).max(axis=1)
    assert np.all(error[~slow] <= rate[~slow] / 8 + 1.5)
    assert np.all(np.abs(width - rate[:, None])[~slow] <= rate[~slow, None] / 12 + 0.5 + 1e-9)
    np.testing.assert_array_equal(s.track_bank.starts, separate.track_bank.starts)


def test_shared_tracks_need_fewer_sums():
    kw = dict(max_drift=4.0, plan='hybrid', **VOYAGER)
    shared, separate = (EsamTree(NarrowbandSearch(NarrowbandConfig(tracks=t, **kw)).bank) for t in ('shared', 'separate'))
    assert shared.n_rows(2) < 0.4 * separate.n_rows(2)              # sums of four integrations


def _best_recovery(tones, search):
    """Highest S/N over all trials and output channels of each tone, without noise."""
    start, width = search.bank.to_tracks()
    norm, best = np.sqrt(width.sum(axis=1)), np.zeros(len(tones))
    for i, (lo, hi) in enumerate(zip(tones.lo, tones.hi)):
        for c in range(-6, 7):
            inside = np.clip(np.minimum(hi, start + c + width) - np.maximum(lo, start + c), 0, None)
            best[i] = max(best[i], ((inside / (hi - lo)).sum(axis=1) / norm).max())
    return best


def test_shared_tracks_recovery():
    """Hybrid trials keep more of the S/N than stepped ones, for tones at any drift rate and starting position."""
    rng = np.random.default_rng(8)
    cfg = NarrowbandConfig(max_drift=4.0, plan='hybrid', **VOYAGER)
    s = tone_sweeps(cfg, rng.uniform(-390, 390, 400))
    offset = rng.uniform(-0.5, 0.5, 400)[:, None]
    tones = Sweeps(s.lo + offset, s.hi + offset)
    best = {}
    for plan in ('optimal', 'stepped', 'hybrid'):
        search = NarrowbandSearch(replace(cfg, plan=plan))
        best[plan] = _best_recovery(tones, search)
    stepped, hybrid = best['stepped'] / best['optimal'], best['hybrid'] / best['optimal']
    assert hybrid.min() > 0.88 and hybrid.mean() > 0.97, (hybrid.min(), hybrid.mean())
    assert hybrid.min() > stepped.min() and hybrid.mean() > stepped.mean()


def test_shared_tracks_with_other_settings():
    """Explicit trials keep their order. Curved tracks keep their own masks, and pulses their gaps."""
    shifts = np.array([200.0, -3.0, -200.0, 77.5])
    s = NarrowbandSearch(NarrowbandConfig(shifts=shifts, tracks='shared', **VOYAGER))
    np.testing.assert_array_equal(s.trials['shift'], shifts)
    np.testing.assert_array_equal(s.bank.to_tracks()[0], np.concatenate(
        [NarrowbandSearch(NarrowbandConfig(shifts=[k], tracks='shared', **VOYAGER)).bank.to_tracks()[0] for k in shifts]))
    kw = dict(shifts=shifts, max_accel=1e-3, step=2.0, pulse_period=73.0, **VOYAGER)
    shared, separate = (NarrowbandSearch(NarrowbandConfig(tracks=t, **kw)) for t in ('shared', 'separate'))
    (start, width), (start_sep, width_sep) = shared.bank.to_tracks(), separate.bank.to_tracks()
    curved = shared.trials['sag'] != 0
    np.testing.assert_array_equal(start[curved], start_sep[curved])
    np.testing.assert_array_equal(width == 0, width_sep == 0)
    assert (start[~curved] != start_sep[~curved]).any() and (width == 0).any()


def test_tracks_setting():
    hybrid = NarrowbandConfig(plan='hybrid', **VOYAGER)
    assert hybrid.shares_tracks and 'shared pieces' in NarrowbandSearch(hybrid).summary()
    # The default follows the other settings, also in a changed copy
    for changes in (dict(plan='optimal'), dict(smearing='boxcar'), dict(smearing=False), dict(tracks='separate')):
        assert not replace(hybrid, **changes).shares_tracks
    with pytest.raises(ValueError, match='smearing=True'):
        NarrowbandConfig(tracks='shared', smearing=False, **VOYAGER)
    with pytest.raises(ValueError, match="'separate', 'shared' or None"):
        NarrowbandConfig(tracks='exact', **VOYAGER)


@pytest.mark.parametrize('kwargs, floor', [
    (dict(threshold=0.95, step=0.5, max_drift=4.0, **VOYAGER), 0.95),
    (dict(threshold=0.8, step=0.5, max_drift=0.3, max_accel=3e-3, n_time=64, tsamp=2.0, foff=1.0), 0.8),
])
def test_pruning_guarantee(kwargs, floor):
    """Every candidate, kept or not, is recovered at the threshold by the masks that were kept."""
    cfg = NarrowbandConfig(**kwargs)
    s = NarrowbandSearch(cfg)
    everything = NarrowbandSearch(NarrowbandConfig(**{**kwargs, 'threshold': None}))
    assert len(s.bank) < s.n_candidate == len(everything.bank)
    pick = np.arange(0, s.n_candidate, 7)
    p = np.stack([everything.trials['shift'], everything.trials['sag']], axis=1)[pick]
    sweeps = tone_sweeps(cfg, p[:, 0], p[:, 1])
    own = np.array([sweeps.snr(i, everything.bank, np.array([m]))[0, 0] for i, m in enumerate(pick)]) / sweeps.ideal_snr
    got = snr_recovery(sweeps, s.bank, np.stack([s.trials['shift'], s.trials['sag']], axis=1), p, n_neighbour=64)
    assert np.all(got >= floor * own - 1e-9)


def test_curved_track_turnover():
    """A track that turns around inside an integration covers its extreme point."""
    cfg = NarrowbandConfig(n_time=9, tsamp=1.0, foff=1.0)
    s = tone_sweeps(cfg, np.array([0.0]), 10.0)                       # turns at the central integration
    assert s.lo[0, 4] == pytest.approx(0.5 - 10.0)


def test_pulse_trials_cover_all_phases():
    s = NarrowbandSearch(NarrowbandConfig(n_time=32, tsamp=1.0, foff=1.0, max_drift=0.5, pulse_period=8.0, pulse_duty=0.25))
    on = (s.bank.kernel_id >= 0).sum(axis=1)
    assert set(on) == {8} and len(np.unique(s.trials['pulse_phase'])) == 8


@pytest.mark.parametrize('bad', [dict(max_drift=-1.0), dict(plan='greedy'), dict(threshold=0.9, smearing=False),
                                 dict(threshold=0.9, smearing='boxcar'), dict(smearing='wide'), dict(rank='best'),
                                 dict(kurtosis='hit'),
                                 dict(min_drift=5.0), dict(pulse_period=1.0, pulse_duty=0.0)])
def test_narrowband_config_errors(bad):
    with pytest.raises(ValueError):
        NarrowbandConfig(**{**VOYAGER, **bad})


@pytest.mark.gpu
@pytest.mark.parametrize('signal, extra', [
    (dict(drift=0.0), {}), (dict(drift=1.234), {}), (dict(drift=-1.9), {}),
    (dict(drift=0.5, accel=1.5e-3), dict(max_accel=2e-3)),
])
def test_tone_recovery(signal, extra):
    cfg = narrowband_preset('smeared', n_time=64, tsamp=4.0, foff=2.7939677, max_drift=2.0, threshold=0.9, step=1.0,
                            **extra)
    s = NarrowbandSearch(cfg)
    x = narrowband_vector(cfg, 4096, [dict(channel=1500, snr=60.0, **signal)], seed=5)
    hits = find_hits(s.plan(4096)(cp.asarray(x)), 20.0, 300)
    assert len(hits['snr']) == 1 and abs(hits['channel'][0] - 1500) <= 2
    m = hits['mask'][0]
    assert abs(s.trials['drift_rate'][m] - signal['drift']) < 6 * cfg.drift_step
    assert abs(s.trials['accel'][m] - signal.get('accel', 0)) < 4 * cfg.accel_step
    assert hits['snr'][0] > 0.8 * 60 - 4


def test_boxcar_smearing_masks():
    """The one-channel track widened to the whole channels drifted per integration."""
    s = NarrowbandSearch(NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=5.0, smearing='boxcar'))
    width = s.bank.kernel_len[s.bank.kernel_id]
    expected = np.maximum(np.abs(s.trials['shift']).astype(int) // 15, 1)
    assert np.array_equal(width, np.broadcast_to(expected[:, None], width.shape)) and expected.max() == 5
    assert np.array_equal(s.bank.starts, s.track_bank.starts - expected[:, None] // 2)
    s = NarrowbandSearch(narrowband_preset('matched', n_time=16, tsamp=1.0, foff=1.0, max_drift=5.0))
    np.testing.assert_allclose(s.rank_weights, 1 / np.sqrt(expected))
    assert NarrowbandConfig.from_dict(s.config.to_dict()) == s.config


def test_curved_tracks_have_boxcars_of_the_local_drift():
    s = NarrowbandSearch(NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=2.0, max_accel=0.3, smearing='boxcar'))
    m = np.flatnonzero((s.trials['shift'] == 0) & (s.trials['sag'] == s.trials['sag'].max()))[0]
    width = s.bank.kernel_len[s.bank.kernel_id[m]]
    assert width[0] == width[-1] > 1 and width[7] == width[8] == 1       # slowest at the turning point


@pytest.mark.gpu
@pytest.mark.parametrize('drift, width', [(0.0, 1), (0.3, 6), (2.5, 1), (2.5, 10), (-3.0, 20)])
def test_matched_filter_beats_its_parts(drift, width):
    """Boxcars and smearing correction together recover at least as much S/N as either alone."""
    cfg = narrowband_preset('matched', n_time=16, tsamp=18.253611, foff=2.7939677, max_drift=4.0)
    # Spread the tone over `width` channels by adding copies of it; no noise, so S/N is exact
    x = narrowband_vector(cfg, 4096, [dict(channel=2000 + k, drift=drift, snr=100.0) for k in range(width)], noise=0.0)
    best = {}
    for name, change in dict(both={}, boxcar=dict(smearing=False), smearing=dict(n_boxcar=1)).items():
        s = NarrowbandSearch(with_settings(cfg, **change, rank='snr'))
        best[name] = float(s.plan(4096, flags='estimate')(cp.asarray(x)).snr.max())
    ideal = np.sqrt(np.sum(x.astype(float)**2))
    assert best['both'] >= max(best['boxcar'], best['smearing']) - 1e-3
    assert best['both'] > 0.85 * ideal


@pytest.mark.gpu
def test_mean_rank_keeps_wide_signals_at_low_drift():
    """A stationary signal wider than every boxcar is not reported at the steepest drift rate."""
    cfg = narrowband_preset('matched', n_time=16, tsamp=18.253611, foff=2.7939677, max_drift=4.0)
    x = np.random.default_rng(8).normal(size=(16, 1, 4096)).astype('f4')
    x[:, :, 1900:2100] += 3.0
    drift = {}
    for rank in ('snr', 'mean'):
        s = NarrowbandSearch(with_settings(cfg, rank=rank))
        hit = find_hits(s.plan(4096, flags='estimate')(cp.asarray(x)), 10.0, 5000, s.widths)
        drift[rank] = abs(s.trials['drift_rate'][hit['mask'][0]])
    assert drift['mean'] < 0.5 < 1.0 < drift['snr']


@pytest.mark.gpu
def test_kurtosis_of_hits():
    """A steady tone that drifts 1.3 channels per integration looks modulated on a track of one channel."""
    cfg = narrowband_preset('matched', n_time=32, tsamp=18.253611, foff=2.7939677, max_drift=2.0)
    rng = np.random.default_rng(3)
    n_acc = 102
    noise = ((rng.gamma(n_acc, size=(32, 4096)) - n_acc) / np.sqrt(n_acc)).astype('f4')
    steady = narrowband_vector(cfg, 4096, [dict(channel=2000, drift=0.2, snr=400.0)], noise=0.0).reshape(32, 4096)
    pulsed = steady.copy()
    pulsed[::2] = 0
    value = {}
    for name, tone in dict(steady=steady, pulsed=pulsed).items():
        for which in ('track', 'mask'):
            s = NarrowbandSearch(with_settings(cfg, kurtosis=which))
            x = cp.asarray(noise + tone)[:, None]
            hits = find_hits(s.plan(4096, flags='estimate')(x), 50.0, 5000, s.widths)
            value[name, which] = s.kurtosis(x, hits, n_acc, np.full(4096, np.sqrt(n_acc)))[0]
    assert value['steady', 'mask'] < 3 < value['steady', 'track']
    assert value['pulsed', 'mask'] > value['pulsed', 'track'] > 2 * value['steady', 'track']


@pytest.mark.gpu
def test_kurtosis_of_lorentzian_hits():
    """Lorentzian templates are centred on their channel, unlike boxcars, and so is the SK of their hits."""
    cfg = narrowband_preset('matched', n_time=32, tsamp=18.253611, foff=2.7939677, max_drift=1.0)
    n_acc = 102
    noise = ((np.random.default_rng(3).gamma(n_acc, size=(32, 4096)) - n_acc) / np.sqrt(n_acc)).astype('f4')
    tone = np.zeros_like(noise)
    tone[::2, 1997:2004] = 40.0                     # broad, and on only half of the time
    x = cp.asarray(noise + tone)[:, None]
    for which in ('track', 'mask'):
        s = NarrowbandSearch(with_settings(cfg, kurtosis=which))
        plan = s.lorentzian_plan(4096, widths=(20,))
        result = plan(x)
        hits = find_hits(result.wide, 50.0, 5000, plan.widths)
        assert hits['centred'].all() and abs(hits['channel'][0] - 2000) <= 2
        assert 'centred' not in find_hits(result.narrow, 50.0, 5000)
        assert s.kurtosis(x, hits, n_acc, np.full(4096, np.sqrt(n_acc)))[0] > 0.3
    with pytest.raises(ValueError, match='Lorentzian'):
        s.plan(4096, flags='estimate').kurtosis(x, result.wide)


@pytest.mark.gpu
def test_comb_stacking_gain():
    """Three equal lines give sqrt(3) more S/N in a comb search than one line does."""
    lines = (0.0, 500.0, -800.0)
    cfg = NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=2.0, lines=lines)
    tones = [dict(channel=3000 + int(o), drift=1.0, snr=12.0) for o in lines]
    x = cp.asarray(narrowband_vector(cfg, 8192, tones, noise=1.0, seed=2))
    hit = find_hits(NarrowbandSearch(cfg).plan(8192)(x), 10.0, 100)
    assert hit['channel'][0] == pytest.approx(3000, abs=2) and hit['snr'][0] == pytest.approx(12 * 3**0.5, abs=4)


# ---------------------------------------------------------------- FRB
def test_dispersion_constant():
    e, eps0, me, c, pc = 1.602176634e-19, 8.8541878188e-12, 9.1093837139e-31, 299792458.0, 3.0856775814913673e16
    assert e**2 / (8 * np.pi**2 * eps0 * me * c) * pc * 1e6 / 1e12 == pytest.approx(K_DM, rel=1e-8)
    assert dispersion_delay(100.0, 1000.0) == pytest.approx(0.41488064)


def test_band_edges_do_not_depend_on_channel_order():
    down = FRBConfig(n_chan=4, fch1=1003.0, foff=-1.0, tsamp=1e-3, dm_max=10)
    up = FRBConfig(n_chan=4, fch1=1000.0, foff=1.0, tsamp=1e-3, dm_max=10)
    assert (down.f_low, down.f_high) == (up.f_low, up.f_high) == (999.5, 1003.5)
    np.testing.assert_array_equal(DMPlan(down).stages[0].bank.starts, DMPlan(up).stages[0].bank.starts[:, ::-1])


def test_dm_limit_from_delay():
    cfg = frb_preset('askap_low', max_delay=1.0)
    assert cfg.dm_max * cfg.delay_per_dm == pytest.approx(1.0)
    assert frb_preset('askap_low', max_delay=1.0, dm_max=50.0).dm_max == 50.0


@pytest.mark.parametrize('method', ['esam', 'tolerance', 'delay'])
def test_dm_plans_cover_the_range(method):
    plan = DMPlan(frb_preset('askap_low', dm_min=20.0, dm_max=600.0, method=method, delay_step=0.5))
    assert plan.dms[0] == 20.0 and plan.dms[-1] <= 600.0 and np.all(np.diff(plan.dms) > 0)
    assert 600.0 - plan.dms[-1] < 10
    assert [s.factor for s in plan.stages] == [2**i for i in range(len(plan.stages))]
    assert str(plan.n_trial) in plan.summary()


@pytest.mark.parametrize('threshold', [0.8, 0.95])
def test_dm_recovery(rng, threshold):
    """Pulses at any DM reach the planned S/N when they arrive in the middle of a sample."""
    cfg = frb_preset('askap_low', dm_max=150.0, threshold=threshold, delay_step=0.1, downsample=False)
    stage = DMPlan(cfg).stages[0]
    dms = rng.uniform(0, 150, 300)
    pulses = pulse_sweeps(cfg, dms)
    own = np.array([pulses.snr(i, pulses.masks('snr'), np.array([i]))[0, 0] for i in range(300)]) / pulses.ideal_snr
    got = snr_recovery(pulses, stage.bank, stage.dms, dms, n_neighbour=8)
    assert np.all(got >= (threshold - 0.02) * own)


def test_prune_ordered_agrees_with_general(rng):
    from jetsum import greedy_prune_ordered
    cfg = frb_preset('askap_low', dm_max=60.0)
    dms = np.arange(0, 60, 0.1)
    s = pulse_sweeps(cfg, dms)
    bank = s.masks('snr')
    np.testing.assert_array_equal(greedy_prune_ordered(s, bank, 0.9, max_shift=1),
                                  greedy_prune(s, bank, dms, 0.9, n_neighbour=1, max_shift=1))


@pytest.mark.parametrize('bad', [dict(), dict(dm_max=10, method='x'), dict(dm_max=1, dm_min=5), dict(dm_max=1, tolerance=1.0),
                                 dict(dm_max=1, foff=-10.0), dict(dm_max=1, threshold=0)])
def test_frb_config_errors(bad):
    with pytest.raises(ValueError):
        frb_preset('askap_low', **bad)


def test_config_yaml_round_trip(tmp_path):
    cfg = frb_preset('parkes_l', dm_max=500.0, threshold=0.8)
    cfg.to_yaml(tmp_path / 'frb.yaml')
    assert FRBConfig.from_yaml(tmp_path / 'frb.yaml') == cfg
    nb = NarrowbandConfig(lines=(0.0, 100.0), **VOYAGER)
    nb.to_yaml(tmp_path / 'nb.yaml')
    assert NarrowbandConfig.from_yaml(tmp_path / 'nb.yaml') == nb
    with pytest.raises(ValueError, match='unknown setting'):
        FRBConfig.from_dict({'dm_maximum': 3})


def test_dmplan_command(capsys, tmp_path):
    from jetsum.cli import dmplan
    path = tmp_path / 'plan.yaml'
    assert dmplan(['--band', 'askap_low', '--dm-max', '100', '--save', str(path)]) == 0
    assert dmplan(['--config', str(path), '--dm-max', '50']) == 0
    assert '0 to 50 pc' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        dmplan(['--band', 'askap_low'])


def test_normalize_channels(rng):
    x = rng.normal(5, 3, (8, 4000))
    x[2] = 7
    x[3, 100:110] += 500
    y = normalize_channels(x)
    assert np.all(y[2] == 0)
    np.testing.assert_allclose(y[[0, 1, 4, 5, 6, 7]].std(axis=1), 1, atol=0.06)
    assert np.percentile(np.abs(y[3]), 68) == pytest.approx(1, abs=0.1)


@pytest.mark.gpu
def test_frb_search_end_to_end():
    cfg = frb_preset('askap_low', dm_max=500.0, n_boxcar=5)
    plan = DMPlan(cfg)
    pulses = [dict(dm=30.0, time=0.5, snr=20.0), dict(dm=230.0, time=2.0, snr=25.0, width=4),
              dict(dm=480.0, time=4.0, snr=30.0, width=16)]
    raw = frb_vector(cfg, 8192, pulses, seed=11, dtype='uint8')
    with plan.plan(8192) as search:
        cands = search.candidates(search(normalize_channels(cp.asarray(raw))), 10.0)
    assert len(cands) == 3
    for p in pulses:
        c = cands[np.argmin(np.abs(cands['time'] - p['time']))]
        assert abs(c['time'] - p['time']) < 0.02 and abs(c['dm'] - p['dm']) < max(3, 0.03 * p['dm'])
        assert c['snr'] > 0.7 * p['snr']


@pytest.mark.gpu
def test_vector_suite(tmp_path):
    from jetsum.cli import testvectors
    assert testvectors(['write', str(tmp_path)]) == 0
    assert testvectors(['verify', str(tmp_path)]) == 0
    assert testvectors(['verify', str(tmp_path / 'nothing')]) == 2


@pytest.mark.parametrize('channel', [500, 500.3, 499.5])
@pytest.mark.parametrize('drift', [0.0, 0.05, 1.3])
def test_injected_tone_has_the_stated_snr(channel, drift):
    """A perfect matched filter recovers the injected S/N at any position within a channel."""
    cfg = NarrowbandConfig(n_time=16, tsamp=18.0, foff=2.8, max_drift=2.0)
    x = narrowband_vector(cfg, 1000, [dict(channel=channel, drift=drift, snr=7.0)], noise=0)
    np.testing.assert_allclose(np.sqrt(np.sum(x**2)), 7.0, rtol=1e-5)
