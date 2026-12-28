"""Planner behaviour: flags, wisdom, validation and memory."""
import json

import numpy as np
import pytest

import jetsum
from jetsum import MaskBank, plan_masks
from jetsum.gpu import cp
from jetsum.reference import brute_force
from jetsum.testvectors import random_bank

pytestmark = pytest.mark.gpu


@pytest.fixture
def bank(rng):
    return random_bank(rng, n_mask=64, n_slice=32)


def test_flags_agree(rng, bank):
    x = rng.normal(size=(bank.n_row, 2000)).astype('f4')
    expected = brute_force(bank, x)
    for flags in ('estimate', 'measure', 'patient'):
        jetsum.forget_wisdom()
        plan = plan_masks(bank, 2000, flags=flags)
        assert plan.planned_by == flags and plan.steps[0] == -1 and plan.steps[-1] == plan.tree.out_level
        assert np.abs(plan(cp.asarray(x)).get() - expected).max() < 1e-4


def test_wisdom_round_trip(tmp_path, bank):
    first = plan_masks(bank, 2000)
    jetsum.export_wisdom(tmp_path / 'wisdom.json')
    jetsum.forget_wisdom()
    assert jetsum.import_wisdom(tmp_path / 'wisdom.json') == 1
    second = plan_masks(bank, 2000)
    assert second.planned_by == 'wisdom' and second.steps == first.steps
    assert [second.tunings[e] for e in second._pairs()] == [first.tunings[e] for e in first._pairs()]
    assert plan_masks(bank, 1999).planned_by == 'measure'                 # another size is another problem
    assert plan_masks(bank, 2000, flags='patient').planned_by == 'patient'    # better wisdom replaces worse


def test_estimate_leaves_no_wisdom(bank):
    plan_masks(bank, 2000, flags='estimate')
    assert json.loads(jetsum.export_wisdom())['plans'] == {}


def test_bad_wisdom():
    with pytest.raises(ValueError, match='not jetsum wisdom'):
        jetsum.import_wisdom('{"plans": {}}')


def test_valid_mode(rng, bank):
    x = rng.normal(size=(bank.n_row, 500)).astype('f4')
    plan = plan_masks(bank, 500, mode='valid')
    lo, hi = bank.extent
    assert plan.out_start == max(0, -lo) and plan.n_out == 500 - max(0, -lo) - hi + 1
    expected = brute_force(bank, x)[:, plan.out_start:plan.out_start + plan.n_out]
    np.testing.assert_allclose(plan(cp.asarray(x)).get(), expected, atol=1e-4)


def test_blocks_join_up(rng, bank):
    """Overlapping blocks in 'valid' mode give the same samples as one long block."""
    x = rng.normal(size=(bank.n_row, 1500)).astype('f4')
    whole = plan_masks(bank, 1500, mode='valid')(cp.asarray(x)).get()
    plan = plan_masks(bank, 400, mode='valid')
    parts = [plan(cp.asarray(np.ascontiguousarray(x[:, i:i + 400]))).get()
             for i in range(0, 1500 - 400 + 1, plan.n_out)]
    joined = np.concatenate(parts, axis=1)
    np.testing.assert_allclose(joined, whole[:, :joined.shape[1]], atol=1e-4)


def test_normalize(rng, bank):
    x = cp.asarray(rng.normal(size=(bank.n_row, 300)).astype('f4'))
    raw, snr = plan_masks(bank, 300)(x).get(), plan_masks(bank, 300, normalize=True)(x).get()
    np.testing.assert_allclose(snr, raw / bank.norm[:, None], rtol=1e-4, atol=1e-5)


def test_out_argument(rng, bank):
    plan, x = plan_masks(bank, 300), cp.asarray(rng.normal(size=(bank.n_row, 300)).astype('f4'))
    out = cp.empty(plan.output_shape, 'f4')
    assert plan(x, out=out) is out
    cp.testing.assert_array_equal(out, plan(x))
    with pytest.raises(ValueError, match='out must be'):
        plan(x, out=out[:, ::-1])


def test_execute_rejects_wrong_input(bank):
    plan = plan_masks(bank, 300)
    with pytest.raises(TypeError, match='CuPy'):
        plan(np.zeros(plan.input_shape, 'f4'))
    with pytest.raises(ValueError, match='the plan is for'):
        plan(cp.zeros((bank.n_row, 301), 'f4'))
    with pytest.raises(ValueError, match='the plan is for'):
        plan(cp.zeros(plan.input_shape, 'f8'))
    with pytest.raises(ValueError, match='contiguous'):
        plan(cp.zeros((300, bank.n_row), 'f4').T)


@pytest.mark.parametrize('kwargs, message', [
    (dict(flags='exhaustive'), 'planner flag'), (dict(dtype='float64'), 'not supported'),
    (dict(output='sum'), 'output must be'), (dict(widths=(1, 3), output='max'), 'powers of two'),
    (dict(widths=(1, 2)), "output='max'"), (dict(steps=[-1, 2]), 'steps must increase'),
    (dict(mode='full'), 'mode must be'), (dict(tuning={'variant': 'fast'}), 'variant must be'),
])
def test_invalid_arguments(bank, kwargs, message):
    with pytest.raises(ValueError, match=message):
        plan_masks(bank, 300, **kwargs)


def test_workspace_limit(rng, bank):
    x = cp.asarray(rng.normal(size=(bank.n_row, 50_000)).astype('f4'))
    big = plan_masks(bank, 50_000, steps=[-1, 1, 3, 6])
    small = plan_masks(bank, 50_000, steps=[-1, 1, 3, 6], max_workspace=big.workspace_bytes // 5)
    assert small.tile < big.tile and small.workspace_bytes < big.workspace_bytes / 4
    cp.testing.assert_allclose(small(x), big(x), atol=1e-4)
    with pytest.raises(MemoryError, match='workspace'):
        plan_masks(bank, 50_000, steps=[-1, 1, 3, 6], max_workspace=1000)


@pytest.mark.parametrize('n_shift', [2**17 + 384, 2**18 + 384, 3 * 2**16 + 1])
def test_tiles_overlap_little(rng, n_shift):
    """Data slightly longer than a power of two are not searched much more than once."""
    tracks = MaskBank.from_tracks(np.arange(150)[:, None] * np.arange(16) // 2, 3)
    x = cp.asarray(rng.normal(size=(16, n_shift)).astype('f4'))
    whole = plan_masks(tracks, n_shift, output='max', steps=[-1, 2, 5], tile=n_shift)
    plan = plan_masks(tracks, n_shift, output='max', steps=[-1, 2, 5], max_workspace=whole.workspace_bytes // 2)
    n_tile = -(-n_shift // plan.tile)
    assert n_tile > 1 and n_tile * plan.tile - n_shift < 512 * n_tile
    cp.testing.assert_allclose(plan(x).snr, whole(x).snr, atol=1e-4)


def test_destroy(bank):
    with plan_masks(bank, 300) as plan:
        assert plan.workspace_bytes > 0 and 'input' in plan.describe()
    with pytest.raises(RuntimeError, match='destroyed'):
        plan(cp.zeros(plan.input_shape, 'f4'))
