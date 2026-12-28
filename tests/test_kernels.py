"""GPU kernels against exact float64 references."""
import numpy as np
import pytest

from jetsum import MaskBank, plan_masks
from jetsum.gpu import cp
from jetsum.plan import DTYPES, boxcar_norms
from jetsum.reference import brute_force
from jetsum.testvectors import kernel_vectors, random_bank

pytestmark = pytest.mark.gpu
VECTORS = kernel_vectors(seed=3)


def assert_close(got, expected, rtol=2e-6):
    got = got.get()
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() <= rtol * max(np.abs(expected).max(), 1)


@pytest.mark.parametrize('variant', ['direct', 'shared'])
@pytest.mark.parametrize('chain', ['brute', 'textbook', 'skip'])
@pytest.mark.parametrize('name', VECTORS)
def test_every_chain_and_variant(name, chain, variant):
    bank, x, expected = VECTORS[name]
    out = plan_masks(bank, x.shape[1], steps=[-1, _out(bank)]).tree.out_level
    steps = {'brute': [-1, out], 'textbook': [-1, *range(max(out - 1, 1)), out],
             'skip': [-1, *range(0, max(out - 1, 1), 2), out]}[chain]
    plan = plan_masks(bank, x.shape[1], dtype=x.dtype.name, steps=steps, tuning={'variant': variant, 'block': 128})
    if variant == 'shared':
        assert 'shared' in {t.variant for t in plan.tunings.values()}
    assert_close(plan(cp.asarray(x)), expected)


def _out(bank):
    return int(np.ceil(np.log2(bank.n_slice))) + 1


@pytest.mark.parametrize('dtype', DTYPES)
def test_input_types(rng, dtype):
    bank = random_bank(rng)
    x = rng.integers(-100 if dtype[0] != 'u' else 0, 100, (bank.n_row, 400)).astype(dtype)
    got = plan_masks(bank, 400, dtype=dtype, flags='estimate')(cp.asarray(x))
    np.testing.assert_array_equal(got.get(), brute_force(bank, x))        # small integers are exact in float32


@pytest.mark.parametrize('block, unroll', [(64, 1), (128, 4), (512, 2), (1024, 8)])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
def test_launch_geometries(block, unroll, variant):
    bank, x, expected = VECTORS['binary']
    plan = plan_masks(bank, x.shape[1], steps=[-1, 1, 3, _out(bank)],
                      tuning={'variant': variant, 'block': block, 'unroll': unroll, 'p_tile': 3, 'smem': 11000})
    assert_close(plan(cp.asarray(x)), expected)


@pytest.mark.parametrize('n_shift', [1, 5, 31, 256, 257])
def test_short_data(rng, n_shift):
    """Masks may be longer than the data."""
    bank = random_bank(rng)
    x = rng.normal(size=(bank.n_row, n_shift)).astype('f4')
    assert_close(plan_masks(bank, n_shift)(cp.asarray(x)), brute_force(bank, x))


@pytest.mark.parametrize('tile', [64, 300, 699])
def test_tiling_changes_nothing(tile):
    bank, x, expected = VECTORS['binary']
    plan = plan_masks(bank, x.shape[1], steps=[-1, 2, _out(bank)], tile=tile)
    assert plan.tile == tile
    assert_close(plan(cp.asarray(x)), expected)


def test_batch_and_strided_input(rng):
    bank = random_bank(rng)
    x = rng.normal(size=(5, bank.n_row, 300)).astype('f4')               # beam first
    expected = np.stack([brute_force(bank, b) for b in x], axis=1)
    steps = [-1, 2, _out(bank)]                 # needs workspace, which brute force does not
    plan = plan_masks(bank, 300, 5, steps=steps)
    assert_close(plan(cp.asarray(x).transpose(1, 0, 2)), expected)
    small = plan_masks(bank, 300, 5, steps=steps, max_workspace=2 * plan._tile_bytes(300))
    assert small.batch_chunk < 5
    assert_close(small(cp.asarray(x).transpose(1, 0, 2)), expected)


@pytest.mark.parametrize('n_width', [1, 2, 5, 8])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
def test_search_output(rng, n_width, variant):
    """The fused maximum equals the maximum over explicitly computed, boxcar-filtered planes."""
    bank = random_bank(rng)
    n, widths = 600, tuple(2**i for i in range(n_width))
    x = rng.normal(size=(bank.n_row, 2, n)).astype('f4')
    plan = plan_masks(bank, n, 2, output='max', widths=widths, tile=250, tuning={'variant': variant})
    got = plan(cp.asarray(x))
    norm = boxcar_norms(bank, widths)
    padded = np.pad(x, ((0, 0), (0, 0), (0, widths[-1])))
    for beam in range(2):
        plane = brute_force(bank, padded[:, beam])
        total = np.pad(np.cumsum(plane, axis=1), ((0, 0), (1, 0)))
        cube = np.stack([(total[:, w:w + n] - total[:, :n]) / norm[:, i:i + 1] for i, w in enumerate(widths)], axis=1)
        np.testing.assert_allclose(got.snr[beam].get(), cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)
        picked = cube[got.mask[beam].get(), got.width[beam].get(), np.arange(n)]
        np.testing.assert_allclose(picked, cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('n_width', [1, 2, 6, 11])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
@pytest.mark.parametrize('ranked', [True, False])
def test_joint_output(rng, n_width, variant, ranked):
    """One pass gives exactly the results of a ranked search one sample wide and a search of all widths."""
    bank, n, widths = random_bank(rng), 700, tuple(2**i for i in range(n_width))
    x = rng.normal(size=(bank.n_row, 3, n)).astype('f4')
    x[:, :, 200:260] += 1
    x = cp.asarray(x)
    out = plan_masks(bank, n, steps=[-1, _out(bank)]).tree.out_level
    kw = dict(steps=[-1, 1, out], tuning={'variant': variant, 'block': 128}, tile=300)
    rank = dict(rank=rng.uniform(0.2, 1, bank.n_mask), rank_threshold=2.0) if ranked else {}
    plan = plan_masks(bank, n, 3, output='both', widths=widths, **rank, **kw)
    got = plan(x)
    expected = {'narrow': plan_masks(bank, n, 3, output='max', **rank, **kw)(x),
                'wide': plan_masks(bank, n, 3, output='max', widths=widths, **kw)(x)}
    for name, result in expected.items():
        for a, b in zip(getattr(got, name), result):
            assert a.shape == (3, n)
            # The groups of the shared variant depend on the widths, and with them the rounding
            cp.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5 if a.dtype == np.float32 else 0)
    if ranked:
        plan.rank_threshold = 50.0                           # nothing is above it: S/N alone decides
        by_value = plan_masks(bank, n, 3, output='max', **kw)(x)
        cp.testing.assert_array_equal(plan(x).narrow.mask, by_value.mask)


@pytest.mark.parametrize('n_width', [1, 4, 10])
@pytest.mark.parametrize('kwargs', [dict(tuning={'variant': 'direct'}), dict(tuning={'variant': 'shared'}, tile=400),
                                    dict(steps='brute'), dict(mode='valid')])
def test_valid_samples(rng, n_width, kwargs):
    """The S/N refers to the noise of the valid samples, and decides which mask is best."""
    bank = random_bank(rng, binary=True)
    n, widths = 1300, tuple(2**i for i in range(n_width))
    valid = np.ones((bank.n_row, 2, n), bool)
    for b in range(2):                                        # the end of the second beam is complete
        for t, i in zip(rng.integers(0, bank.n_row, 12), rng.integers(0, 600, 12)):
            valid[t:t + 6, b, i:i + 40] = False
    x = rng.normal(size=valid.shape).astype('f4') * valid
    if kwargs.get('steps') == 'brute':
        kwargs = dict(steps=[-1, plan_masks(bank, n, steps=[-1, _out(bank)]).tree.out_level])
    plan = plan_masks(bank, n, 2, output='both', widths=widths, **kwargs)
    result = plan(cp.asarray(x), valid=cp.asarray(valid))
    where = slice(plan.out_start, plan.out_start + plan.n_out)
    pad = lambda a: np.pad(a.astype('f4'), ((0, 0), (0, widths[-1])))   # noqa: E731
    for b in range(2):
        total, count = (np.pad(np.cumsum(brute_force(bank, pad(a[:, b])), axis=1), ((0, 0), (1, 0))) for a in (x, valid))
        cube = []
        for i, w in enumerate(widths):
            snr = (total[:, w:w + n] - total[:, :n]) / boxcar_norms(bank, widths)[:, i:i + 1]
            part = (count[:, w:w + n] - count[:, :n]) / (bank.n_cells * w)[:, None]
            cube.append(np.where(part > 0.5 - 1e-9, snr / np.sqrt(np.maximum(part, 0.5)), 0)[:, where])
        cube = np.stack(cube, axis=1)
        np.testing.assert_allclose(result.wide.snr[b].get(), cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(result.narrow.snr[b].get(), cube[:, 0].max(axis=0), rtol=1e-4, atol=1e-4)
        picked = cube[result.wide.mask[b].get(), result.wide.width[b].get(), np.arange(plan.n_out)]
        np.testing.assert_allclose(picked, cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)


def test_valid_mask_without_gaps_changes_nothing(rng):
    bank = random_bank(rng, binary=True)
    x = cp.asarray(rng.normal(size=(bank.n_row, 900)).astype('f4'))
    plan = plan_masks(bank, 900, output='max', widths=(1, 2, 4), mode='valid')
    before = plan.workspace_bytes
    for a, b in zip(plan(x), plan(x, valid=cp.ones(x.shape, bool))):
        cp.testing.assert_array_equal(a, b)
    assert plan.workspace_bytes == before                     # nothing was missing, so nothing was allocated


def test_valid_arguments(rng):
    bank = random_bank(rng, binary=True)
    x, valid = cp.zeros((bank.n_row, 300), 'f4'), cp.ones((bank.n_row, 300), bool)
    with pytest.raises(ValueError, match='normalized search'):
        plan_masks(bank, 300)(x, valid=valid)
    plan = plan_masks(bank, 300, output='max')
    for bad in (valid[:, :-1], valid.astype('f4'), valid.get()):
        with pytest.raises(ValueError, match='valid must be a boolean'):
            plan(x, valid=bad)
    with pytest.raises(ValueError, match='min_valid'):
        plan(x, valid=valid, min_valid=0)


def test_boxcar_norms_match_noise(rng):
    """S/N of pure noise has unit variance for every width, although kernels overlap."""
    bank = random_bank(rng, n_mask=4)
    x = cp.asarray(rng.normal(size=(bank.n_row, 200_000)).astype('f4'))
    plane = plan_masks(bank, 200_000)(x).get()[:, 100:-100].astype(float)
    for i, w in enumerate((1, 4, 16)):
        norm = boxcar_norms(bank, (1, 4, 16))[:, i]
        total = np.pad(np.cumsum(plane, axis=1), ((0, 0), (1, 0)))
        np.testing.assert_allclose((total[:, w:] - total[:, :-w]).std(axis=1) / norm, 1, atol=0.03)


def test_large_offset_does_not_lose_precision(rng):
    """Raw uint8 data have a large mean; the staged running totals must stay exact."""
    bank = MaskBank.from_tracks(rng.integers(0, 50, (30, 16)), rng.integers(5, 40, (30, 16)))
    x = rng.integers(180, 255, (16, 5000)).astype('u1')
    plan = plan_masks(bank, 5000, dtype='uint8', steps=[-1, 2, 5], tuning={'variant': 'shared'})
    np.testing.assert_array_equal(plan(cp.asarray(x)).get(), brute_force(bank, x))


def test_float32_shared_survives_strong_spike():
    """A strong RFI spike in float32 data must not erase a nearby weak signal in shared mode."""
    bank = MaskBank.from_tracks(np.zeros((4, 16), int), np.array([1, 4, 8, 16])[:, None])
    x = np.zeros((16, 2048), dtype='f4')
    x[:, 600] = 1e8
    x[:, 700] = 3.0
    plan = plan_masks(bank, 2048, steps=[-1, 0, 5], tuning={'variant': 'shared', 'block': 512})
    got = plan(cp.asarray(x)).get()
    expected = brute_force(bank, x)
    np.testing.assert_allclose(got[:, 650:900], expected[:, 650:900], rtol=1e-5, atol=1e-5)


def test_valid_mask_with_strided_input_single_step(rng):
    """Strided inputs (e.g. beam-first transposed views) work with valid masks on single-step plans."""
    bank = random_bank(rng, binary=True)
    n = 600
    x = rng.normal(size=(3, bank.n_row, n)).astype('f4')
    valid = np.ones_like(x, dtype=bool)
    valid[:, 2:5, 100:130] = False
    x *= valid
    steps = [-1, plan_masks(bank, n, steps=[-1, _out(bank)]).tree.out_level]
    plan = plan_masks(bank, n, 3, output='max', widths=(1, 2, 4), steps=steps)
    ref = plan(cp.asarray(np.ascontiguousarray(x.transpose(1, 0, 2))),
               valid=cp.asarray(np.ascontiguousarray(valid.transpose(1, 0, 2))))
    got = plan(cp.asarray(x).transpose(1, 0, 2), valid=cp.asarray(valid).transpose(1, 0, 2))
    for a, b in zip(got, ref):
        cp.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('dtype', ['float32', 'uint16'])
def test_running_totals_next_to_saturated_samples(rng, dtype):
    """Running totals are used for all inputs, and give way to plain sums where strong samples would spoil them."""
    bank = MaskBank.from_tracks(np.zeros((4, 16), int), np.array([1, 4, 8, 16])[:, None])
    x = rng.normal(20, 1, (16, 4096)).round().astype(dtype)
    x[:, 600:1000] = 65535 if dtype == 'uint16' else 1e8
    plan = plan_masks(bank, 4096, dtype=dtype, steps=[-1, 0, 5], tuning={'variant': 'shared', 'block': 512})
    assert plan._prepared[0][2].groups.prefix
    got, expected = plan(cp.asarray(x)).get(), brute_force(bank, x)
    quiet = np.r_[0:580, 1000:4096]
    np.testing.assert_allclose(got[:, quiet], expected[:, quiet], atol=0.01)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_sample_that_is_not_finite_stays_local(rng, bad):
    bank = MaskBank.from_tracks(np.zeros((4, 16), int), np.array([1, 4, 8, 16])[:, None])
    x = rng.normal(size=(16, 2048)).astype('f4')
    expected = brute_force(bank, x)
    x[3, 700] = bad
    got = plan_masks(bank, 2048, steps=[-1, 0, 5], tuning={'variant': 'shared', 'block': 512})(cp.asarray(x)).get()
    clean = np.r_[0:685, 701:2048]
    np.testing.assert_allclose(got[:, clean], expected[:, clean], atol=1e-3)


def test_valid_mask_with_one_strided_beam(rng):
    """A beam axis of length 1 may have any stride."""
    bank = random_bank(rng, binary=True)
    x = rng.normal(size=(1, bank.n_row, 600)).astype('f4')
    valid = np.ones_like(x, dtype=bool)
    valid[:, 2:5, 100:130] = False
    x *= valid
    plan = plan_masks(bank, 600, 1, output='max', steps=[-1, plan_masks(bank, 600, steps=[-1, _out(bank)]).tree.out_level])
    got = plan(cp.asarray(x).transpose(1, 0, 2), valid=cp.asarray(valid).transpose(1, 0, 2))
    ref = plan(cp.asarray(x.transpose(1, 0, 2).copy()), valid=cp.asarray(valid.transpose(1, 0, 2).copy()))
    for a, b in zip(got, ref):
        cp.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('period', [2, 3, 6, 12])
def test_float32_shared_survives_periodic_interference(rng, period):
    """A comb can put a strong sample into every short run, which then no longer measures the noise."""
    starts = np.zeros((4, 16), int) + np.arange(4)[:, None] * np.arange(16)     # drifts of 0 to 3 channels
    bank = MaskBank.from_tracks(starts, np.full((4, 16), 1) + np.arange(4)[:, None])
    x = rng.normal(size=(16, 2048)).astype('f4')
    x[:, ::period] = 1e6
    expected = brute_force(bank, x)
    clean = np.abs(expected) < 100                  # masks and shifts that touch no tooth
    plan = plan_masks(bank, 2048, steps=[-1, 'out'], tuning={'variant': 'shared', 'block': 256})
    assert [t.variant for t in plan.tunings.values()] == ['shared']
    got = plan(cp.asarray(x))
    if period >= 6:
        assert clean.any()
    np.testing.assert_allclose(got.get()[clean], expected[clean], atol=1e-4)


@pytest.mark.parametrize('block', [4, 8, 16])
def test_float32_shared_survives_spike_in_small_blocks(rng, block):
    """Small launch blocks stage windows shorter than the run of samples that measures the noise."""
    bank = MaskBank.from_tracks(np.arange(4)[:, None] * np.arange(4), 3)
    x = rng.normal(size=(4, 4096)).astype('f4')
    x[:, 2000] = 1e7
    expected = brute_force(bank, x)
    clean = np.abs(expected) < 1e4                  # outputs that do not include the spike
    plan = plan_masks(bank, 4096, steps=[-1, 'out'], tuning={'variant': 'shared', 'block': block, 'unroll': 1})
    assert [t.variant for t in plan.tunings.values()] == ['shared']
    np.testing.assert_allclose(plan(cp.asarray(x)).get()[clean], expected[clean], atol=1e-4)


@pytest.mark.parametrize('block, unroll', [(64, 2), (96, 1), (512, 2), (80, 1), (64, 4)])
@pytest.mark.parametrize('spike', [None, 31, 32, 33, 700])
def test_running_totals_across_warps(rng, block, unroll, spike):
    """Totals carry over between runs of 32 samples, for windows of any length. Blocks without whole warps do not use them."""
    starts = np.arange(5)[:, None] * np.arange(8)
    bank = MaskBank.from_tracks(starts, np.array([3, 5, 17, 32, 45])[:, None])
    x = rng.normal(size=(8, 1500)).astype('f4')
    if spike is not None:
        x[:, spike] = 1e7
    expected = brute_force(bank, x)
    plan = plan_masks(bank, 1500, steps=[-1, 'out'], tuning={'variant': 'shared', 'block': block, 'unroll': unroll})
    groups = plan._prepared[0][2].groups
    assert groups is not None and groups.prefix == (block // unroll % 32 == 0)
    clean = np.abs(expected) < 1e4                  # outputs that do not include the spike
    np.testing.assert_allclose(plan(cp.asarray(x)).get()[clean], expected[clean], atol=1e-4)
