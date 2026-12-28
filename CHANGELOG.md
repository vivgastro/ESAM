# Changelog

Notable changes to `jetsum` are recorded here, newest first. Versions follow [semantic versioning](https://semver.org).

## Unreleased

### Added

- **Lorentzian matched-filter bank (`jetsum.lorentzian`)**: added `LorentzianPlan`, `plan_lorentzian`, and `NarrowbandSearch.lorentzian_plan` to search
  spectrally broadened drifting signals with a bank of unit-L2 Lorentzian templates (`lorentzian_kernel`, `lorentzian_bank`, `effective_width`,
  `DEFAULT_LORENTZIAN_WIDTHS = (1, 3, 8, 20, 50, 120)`). Runs `EsamPlan(output='plane', mode='valid')` in frequency chunks with overlap halos so the
  full plane is never materialized, reuses a single forward `rfft` per chunk across all widths, supports `output='both'` (`JointResult(narrow, wide)`)
  and narrowest-template selection (`width_tol`), and normalizes every `(mask, template)` by `filter_norms(bank, kernels)` to account exactly for the
  channel correlation introduced by drift smearing.
- `LorentzianResult`, the `wide` result of a `LorentzianPlan`. `find_hits` marks its hits as `centred`, because a template is centred on its channel
  while a boxcar starts at it.
- `LorentzianPlan.execute` accepts `valid` and `min_valid`, like `EsamPlan.execute`, so that blanked samples and the edges of the data do not lower the
  S/N. Chunks with missing samples take about twice as long. Samples that are not finite are left out, instead of spreading over a whole chunk.
- `NarrowbandConfig(plan='hybrid')`, drift trials whose spacing doubles whenever the drift rate does, and `NarrowbandConfig(tracks='shared')`, its
  default, which builds fast straight tracks from pieces that neighbouring trials share. Compared with `plan='stepped'`, a search of 2^18 + 384 channels
  over ±4 Hz/s takes 2.5 ms instead of 3.6 ms with one boxcar width and about as long with 6 (NVIDIA RTX A4500), and the lowest S/N of simulated tones
  rises from 0.83 to 0.91 of that of `plan='optimal'`. `tracks='shared'` can also be used with explicit `shifts`.
- GitHub Actions workflow (`publish.yml`) that uploads a version to PyPI when its GitHub release is published.

### Changed

- The repository is now [telegraphic/jetsum](https://github.com/telegraphic/jetsum), and the project links point there.
- The planner now divides the data into tiles of equal width, which overlap little. Tile widths used to be powers of two, so data slightly longer than a
  power of two were partly computed twice; for example, 2^18 + 384 channels took three tiles of 2^17.
- The threads of a block now share the work of computing running totals and checking for strong samples, which one thread per window did before. As a
  result, a search of 149 smeared drift trials over 2^20 channels takes 13.0 ms instead of 16.3 ms (NVIDIA RTX A4500). Over 2^18 + 384 channels, where the
  new tiles help as well, it takes 3.5 ms instead of 6.3 ms. Blocks whose number of threads is not a multiple of 32 do not use running totals, and sum the
  samples one by one.
- The original ESAM code by its authors (`esam/`, `FDMT_tests/` and two files of `tests/`) moved to `archived/`.

### Fixed

- Running totals in the shared kernel variant lost weak signals next to very strong samples, such as RFI: the error in S/N was 0.08 beside samples of
  10^6 times the noise, and 1 at 10^7. Each block now checks its samples, and sums them one by one if the totals would be too coarse. Without such samples,
  searches of float32 data take up to 25 % longer than in version 0.5.0 (2^20 channels, NVIDIA RTX A4500). This also applies to 16-bit data. The check holds
  where periodic interference puts a strong sample into every short run of samples (an error in S/N of 4 for a comb every 12 channels at 10^6 times the
  noise), and in launch blocks of fewer than 32 samples.
- `EsamPlan.kurtosis` ignored the boxcar of a result, and measured the SK along the mask alone.
- `NarrowbandSearch.kurtosis` measured the SK of Lorentzian hits off their centre, by half the template width.
- `LorentzianPlan` spread the rounding error of a very strong sample over its whole chunk: the error in S/N was 0.04 for samples of 10^6 times the noise,
  and 14 at 10^8. Such chunks are now filtered in double precision, which takes longer.
- `lorentzian_convolve_cpu` failed when a template was longer than the data.
- `EsamPlan.execute` with `valid` works on strided data in plans of a single step, also with a single beam.
- Wisdom whose steps no longer fit in shared memory is ignored.

## 0.5.0 (2026-12-24)

This version has breaking changes: `jetsum` no longer contains code for hyperseti. hyperseti can use `jetsum`, not the other way round.

### Removed

- **Breaking: the module `jetsum.hyperseti`** (`config_from_hyperseti`, `power_offsets`, `dedoppler` and `search_hits`), its page in the documentation, and
  its tests. Everything that it did can be done with `NarrowbandConfig`, `NarrowbandSearch` and arrays. The section "From power to a table of hits" of
  the narrowband page shows how, including the offsets for the spectral kurtosis.
- **Breaking: the preset `'hyperseti'`** of `narrowband_preset` is now called `'unsmeared'`. Its settings are the same.
- `benchmarks/compare_hyperseti.py` and its results.

### Added

- **Explicit drift trials**: `NarrowbandConfig(shifts=...)` takes an array of total shifts in channels, in place of `max_drift`, `min_drift` and `plan`. The
  trials keep the order of the array.
- `MaskBank.to_tracks()` returns the start and length of every mask in every slice as two arrays, the inverse of `MaskBank.from_tracks`.
- `NarrowbandConfig` is hashable, so it can be a key of a dictionary. `lines` is now always stored as a tuple of floats.
- **`output='both'`** for `plan_masks` and `NarrowbandSearch.plan` returns a `JointResult` of two `SearchResult` tuples from one pass over the masks:
  `narrow`, the best trial one channel wide, chosen by `rank`, and `wide`, the best trial and boxcar width by S/N. The results are those of two plans with
  `output='max'`. For 2^20 channels, 193 trials and 2 widths this takes 21 ms instead of 41 ms, and 241 MiB instead of 432 MiB (NVIDIA RTX A4500).
- **Blanked samples**: `EsamPlan.execute` accepts `valid`, a boolean array that marks the valid samples, and `min_valid`. The S/N then refers to the
  noise of the valid samples while the best trial is chosen, also at the edges of the band. Only tiles with missing samples are evaluated twice, so a
  search takes up to twice as long. The plan's workspace doubles when it first meets a missing sample.
- `Sweeps.masks('mean')` and `Sweeps.edges`: binary masks with the highest S/N averaged over starting positions within a sample.

### Changed

- **Exact smearing masks (`smearing=True` or `'exact'`) suit tones that start anywhere in a channel**, not only at its centre. This changes the masks of
  trials that drift by at least one channel per integration, and so the S/N of hits. The S/N averaged over starting positions used to fall to 0.88 of
  that of `smearing='boxcar'` at drifts of 2, 4 and 8 channels per integration. It now stays within about 2 % of it in a search with four boxcar widths.
  With one width, it does so except in a few intervals of 0.01 Hz/s or less, where it is up to 5 % lower. The mean gain over `boxcar` rises
  from 0.9 % to 1.1 % for one width and from 0.2 % to 0.4 % for four (16 integrations of 18.25 s, 2.79 Hz channels, 0 to 4 Hz/s).
  - With `threshold`, thinning keeps up to 14 % fewer trials, for the same recovered S/N to within 0.4 %.
  - The masks of version 0.4.0 are still available as `tone_sweeps(...).masks('snr')`. Dispersed pulse searches are not affected.

## 0.4.0 (2026-12-24)

### Changed

- **The package is now called `jetsum`**, because `jetsam` belongs to an unrelated project on PyPI. It was `jetsam` in version 0.3.0 and `cuesam` before
  that, and the entries below use those names. Nothing else changed. To update:
  - replace `import jetsam` with `import jetsum`, and reinstall, since the old package is not removed automatically;
  - the commands are now `jetsum-dmplan`, `jetsum-testvectors` and `jetsum-bench`;
  - make wisdom files again, because those written under the old names are rejected.

## 0.3.0 (2026-12-23)

### Changed

- **The package is now called `jetsam`**; it was `cuesam` up to version 0.2.0, and the entries below use that name. Nothing else changed. To update:
  - replace `import cuesam` with `import jetsam`, and reinstall, since the old package is not removed automatically;
  - the commands are now `jetsam-dmplan`, `jetsam-testvectors` and `jetsam-bench`;
  - make wisdom files again, because those written by `cuesam` are rejected.

## 0.2.0 (2026-12-23)

### Added

- **Spectral kurtosis along tracks**, hyperseti's `ddsk`. `EsamPlan.kurtosis` gives it for every mask or for the best mask at each shift, and
  `cuesam.kurtosis_at` for a list of hits. The values agree with those of hyperseti's kernel, up to the edges of the band.
- **`matched` preset**, a search strategy that combines boxcars for signal width with correction of drift smearing, as in hyperseti's
  matched filter. One pass covers all widths. With `ddsk` it was 4.1 to 6.5 times faster than hyperseti's kernels on an RTX A4500.
- `NarrowbandConfig.smearing='boxcar'`: hyperseti's smearing correction, a boxcar as wide as the drift in one integration.
- `NarrowbandConfig.rank='mean'`: choose the best trial by S/N per root smearing channel, so that signals wider than every boxcar are not reported at
  the highest drift rate. `plan_masks` accepts the weights of any bank as `rank`, with `rank_threshold`.
- `NarrowbandConfig.kurtosis`: report the spectral kurtosis of each hit, along hyperseti's one-channel track (`'track'`) or over the whole mask (`'mask'`).
- `cuesam.hyperseti.dedoppler`: arguments `kernel='ddsk'` and `boxcar_size`. `search_hits` adds a `ddsk` column.
- `MaskBank.widened`: masks convolved with a boxcar.
- `benchmarks/compare_hyperseti.py` also times `ddsk` and the matched filter.
- This changelog.

### Changed

- `cuesam.hyperseti.config_from_hyperseti` reads `dedoppler.kernel`. hyperseti's defaults therefore add a `ddsk` column to hit tables.
- `apply_smearing_corr` still selects exact smearing, and now also `rank='mean'`. Set `smearing: boxcar` in the `esam` section to reproduce hyperseti's S/N,
  or `rank: snr` and `kurtosis: null` for the behaviour of version 0.1.0.

## 0.1.0 (2026-12-23)

First version of the package.

- GPU kernels for Efficient Summation of Arbitrary Masks (ESAM, Gupta et al. 2024), run through CuPy.
- An FFTW-style planner that chooses the tree levels to write to memory, the kernel variant of each step and the tile size, with saved wisdom.
- Narrowband searches (`NarrowbandConfig`) with straight and curved drift, drift smearing, pulsed beacons and several lines, and an adapter for hyperseti.
- Dispersed pulse searches (`FRBConfig`) with a planner for DM trials, time resolution and block overlap, also as the command `cuesam-dmplan`.
- Test vectors, benchmarks, profiling scripts and documentation.
