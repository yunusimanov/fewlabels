# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added

- `ppi_mean`: prediction-powered estimate of a mean with optimal power
  tuning, several AI annotators with correlated errors, cluster-robust
  variances and one-sided intervals.
- `classical_mean` for labelled-only comparison.
- `ipw_ppi_mean`: inverse probability weighted PPI for labels selected with
  known probabilities, with `inclusion_probabilities` and `poisson_sample`
  for stratified and active labelling designs.
- `DesignParameters` from assumed values, from a binary classifier's
  sensitivity and specificity, or from a pilot sample with conservative
  bootstrap bounds.
- `required_labels`, `required_labels_for_power`, `power`, `half_width`,
  `effective_sample_size`, `planning_table` and `design_effect` for label
  budget planning.
- `cost_optimal_allocation` to split a budget between human labels and
  model predictions.
- `selection_sensitivity` and `tipping_point`: sensitivity analysis for
  non-random labelling under a marginal sensitivity model.
- `annotator_report`: bias, error correlation and explained variance of
  several annotators.
- `fewlabels.compat`: the mean estimation interface of ppi_py with
  identical numerics.
- `fewlabels plan` command line interface.
- Synthetic data generators in `fewlabels.datasets`.

[Unreleased]: https://github.com/yunusimanov/fewlabels/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yunusimanov/fewlabels/releases/tag/v0.1.0
