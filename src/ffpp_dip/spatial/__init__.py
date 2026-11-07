"""Spatial-domain branch: multi-scale Laplacian pyramid residuals and gradient statistics.

Reference: Zhang et al. (2025), MLPN. MLPN fuses five-scale Laplacian residuals with
XceptionNet semantic features in a localisation network. This branch implements only the
classical part - the Laplacian pyramid residuals - plus Sobel gradient and Laplacian-operator
statistics, and compares them between matched real and manipulated crops. It does not
reproduce MLPN: no XceptionNet, no feature fusion, no SPPFCSPC, no mask prediction, no training.
"""
