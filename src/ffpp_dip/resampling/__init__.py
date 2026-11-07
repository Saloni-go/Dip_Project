"""Resampling-artifact branch: spectral-correlation resampling detection with a contrario
false-alarm control, following Li, Bammey, Gardella, Nikoukhah, Grompone von Gioi, Colom and
Morel, "Image Resampling Detection via Spectral Correlation with False Alarm Control"
(TechRxiv preprint, 19 March 2025, doi:10.36227/techrxiv.174235422.29936668/v1).

Implemented from the paper (Sec. III, Eq. 15-23, Alg. 1, App. F). Parameters the paper does not
state (patch size, r, beta, reference thresholds) are taken from the authors' public reference
implementation (github.com/li-yanhao/ird); behaviours where that code differs from the paper are
available as variant="official_code". The default variant="paper" follows the paper text.
See docs/resampling_method.md for the paper-to-code map and every ambiguity.
"""
