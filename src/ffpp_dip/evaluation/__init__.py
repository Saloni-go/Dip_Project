"""Integrated statistical evaluation of the four analysis branches (wavelet, spatial, resampling, colour).

Consumes <outputs.dir>/<branch>/features.parquet (one row per face crop, id columns + feature columns),
builds a common long feature table, and compares real and manipulated crops with methods that respect
the sampling structure: crops are clustered in videos, and every manipulated video is paired with the
original video it was made from (same target id, same frame indices, same crop window).
See docs/statistics_methodology.md.
"""
