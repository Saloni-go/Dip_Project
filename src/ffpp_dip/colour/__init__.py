"""Colour-domain branch: luminance and chrominance channels and their high-pass residuals.

Reference: Talib et al. (2025), "Chrominance and luminance: a study to detect deepfakes",
Multimedia Tools and Applications 84:35513-35531. The paper converts MTCNN face crops with OpenCV
to YCbCr, LAB and HSV, splits chrominance {Cb, Cr, a, b, H, S} from luminance {Y, L, V}, filters
every component with the high-pass kernel [[0,-1,0],[-1,4,-1],[0,-1,0]] (Eq. 2-3), and feeds the
residuals to DenseNet models (ColorDense / LightDense). This branch keeps the colour extraction and
the residual filtering and replaces the networks by explicitly defined statistics compared between
matched real and manipulated crops. ColorDense/LightDense are not reproduced: no DenseNet, no
training, no classifier.
"""
