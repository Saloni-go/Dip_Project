"""Feature-combination study: do individually weak classical features become useful when combined?

Reads the existing per-crop branch features of the main study (no new extraction) and evaluates
logistic regression and gradient boosting under grouped (split-pair) cross-validation with a
label-permutation null. Goes beyond the original no-classifier scope of the project.
"""
