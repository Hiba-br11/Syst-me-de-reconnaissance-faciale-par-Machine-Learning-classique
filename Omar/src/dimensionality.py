"""Transformations de réduction de dimensionnalité."""
from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA


def make_pca(n_components=40, whiten=False, random_state=42):
    """Construit une PCA; l'ajustement doit rester dans le Train/Pipeline."""
    return PCA(n_components=n_components, whiten=whiten, random_state=random_state)


def make_lda(solver="svd", shrinkage=None):
    """Construit une LDA; elle doit être ajustée uniquement sur le Train."""
    kwargs = {"solver": solver}
    if solver == "lsqr" and shrinkage is not None:
        kwargs["shrinkage"] = shrinkage
    return LinearDiscriminantAnalysis(**kwargs)
