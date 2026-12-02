"""Compression analysis with the repeated-CV combination framework (report Section II.18).

Extends Section II.6 (statistics at c0 / c23 / c40) and Section II.13 (combination within and across levels)
by running the stricter evaluation of `ffpp_dip.combination_cv` (Section II.17: grouped repeated CV over
several seeds, in-fold best single feature, leave-one-family-out, grouped permutation importance,
label-permutation null) on the compression study (identical crops at c0, c23 and c40):

  1. within level      every model trained and tested at one level (c0, c23, c40 separately);
  2. across levels     the same fits score the held-out split pairs at EVERY level (train c0 -> test c23/c40,
                       train c40 -> test c0, ...) and a model trained on all levels pooled ("mixed");
  3. contribution      which families keep their predictive contribution as compression gets heavier,
                       next to the statistical signal retention of Section II.6 (stability classes);
  4. grid16            optional rerun on the resampling features with the H.264 grid fix (Section II.14).

Reuses `combination_cv` (models, folds, audit, metrics, permutation importance) without modifying it.
"""
