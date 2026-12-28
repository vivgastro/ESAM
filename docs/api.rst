API reference
=============

Mask banks and trees
--------------------

.. autoclass:: jetsum.MaskBank
   :members:

.. autoclass:: jetsum.EsamTree
   :members:

.. automodule:: jetsum.reference
   :members:

Plans
-----

.. autofunction:: jetsum.plan_masks

.. autoclass:: jetsum.EsamPlan
   :members:

.. autofunction:: jetsum.plan_lorentzian

.. autoclass:: jetsum.LorentzianPlan
   :members:

.. autoclass:: jetsum.LorentzianResult

.. autoclass:: jetsum.SearchResult

.. autoclass:: jetsum.JointResult

.. autofunction:: jetsum.plan.boxcar_norms

.. autofunction:: jetsum.filter_norms

.. autofunction:: jetsum.lorentzian_kernel

.. autofunction:: jetsum.lorentzian_bank

.. autofunction:: jetsum.effective_width

.. autofunction:: jetsum.kurtosis_at

.. autofunction:: jetsum.export_wisdom

.. autofunction:: jetsum.import_wisdom

.. autofunction:: jetsum.forget_wisdom

.. autoclass:: jetsum.kernels.gather.Tuning

Narrowband searches
-------------------

.. autoclass:: jetsum.NarrowbandConfig
   :members:
   :inherited-members:
   :exclude-members: n_time, tsamp, foff, max_drift, min_drift, max_accel, smearing, plan, step, threshold, n_boxcar, rank, kurtosis, pulse_period, pulse_duty, pulse_phases, lines, shifts

.. autofunction:: jetsum.narrowband_preset

.. autoclass:: jetsum.NarrowbandSearch
   :members:

.. autofunction:: jetsum.find_hits

Dispersed pulse searches
------------------------

.. autoclass:: jetsum.FRBConfig
   :members:
   :inherited-members:
   :exclude-members: n_chan, fch1, foff, tsamp, dm_min, dm_max, max_delay, method, threshold, delay_step, tolerance, pulse_width, quantise, n_boxcar, downsample, k_dm

.. autofunction:: jetsum.frb_preset

.. autoclass:: jetsum.DMPlan
   :members:

.. autoclass:: jetsum.frb.DMStage

.. autoclass:: jetsum.FRBSearch
   :members:

.. autofunction:: jetsum.frb.merge_candidates

.. autofunction:: jetsum.frb.downsample

.. autofunction:: jetsum.normalize_channels

.. autofunction:: jetsum.dispersion_delay

.. autofunction:: jetsum.frb.pulse_sweeps

.. autofunction:: jetsum.frb.tolerance_dms

Signal model and thinning
-------------------------

.. autoclass:: jetsum.Sweeps
   :members:
   :exclude-members: lo, hi, active

.. autofunction:: jetsum.greedy_prune

.. autofunction:: jetsum.greedy_prune_ordered

.. autofunction:: jetsum.snr_recovery

.. autofunction:: jetsum.narrowband.tone_sweeps

.. autofunction:: jetsum.narrowband.exact_masks

.. autofunction:: jetsum.narrowband.shared_masks

Test vectors and benchmarks
---------------------------

.. automodule:: jetsum.testvectors
   :members:

.. automodule:: jetsum.bench
   :members:
   :exclude-members: Case, title, bank, n_shift, output, widths
