"""Descripteurs classiques LBP et HOG compatibles scikit-learn."""
from __future__ import annotations

import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin


class LBPTransformer(BaseEstimator, TransformerMixin):
    """Histogrammes LBP uniformes calculés par cellules."""
    def __init__(self, points=8, radius=1, grid=(8, 8)):
        self.points = points
        self.radius = radius
        self.grid = grid

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        bins = self.points + 2
        for image in X:
            h, w = image.shape[:2]
            # LBP compare des intensités; l'entier évite les artefacts de précision
            # flottante signalés par scikit-image pour les petits écarts numériques.
            image_uint8 = np.clip(image * 255 if image.max() <= 1 else image, 0, 255).astype(np.uint8)
            lbp = local_binary_pattern(image_uint8, self.points, self.radius, method="uniform")
            vectors = []
            for row in np.array_split(lbp, self.grid[0], axis=0):
                for cell in np.array_split(row, self.grid[1], axis=1):
                    hist, _ = np.histogram(cell, bins=np.arange(bins + 1), range=(0, bins))
                    hist = hist.astype(np.float32)
                    vectors.append(hist / (hist.sum() + 1e-8))
            features.append(np.concatenate(vectors))
        return np.asarray(features, dtype=np.float32)


class HOGTransformer(BaseEstimator, TransformerMixin):
    """Descripteur HOG pour images en niveaux de gris."""
    def __init__(self, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([
            hog(image, orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm="L2-Hys")
            for image in X
        ], dtype=np.float32)
