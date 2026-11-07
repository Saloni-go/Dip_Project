"""Frequency-domain branch: one-level 2D Haar DWT of RGB face crops (Marini et al., 2026).

This branch reuses only the paper's *decomposition* (and its preprocessing, done in
ffpp_dip.faces). The paper feeds the 12 stacked sub-bands to a modified ResNet-50
classifier; here the sub-bands are summarised by explicitly defined statistics and
compared between matched real and manipulated frames. No classifier, no learned features.
"""
