import os
import numpy as np
import cv2
from sklearn.base import BaseEstimator, TransformerMixin


def to_gray(img):
    """Convertit en niveaux de gris si l'image a 3 canaux (utile pour LFW)."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize(img, size):
    """Redimensionne vers size = (hauteur, largeur)."""
    h, w = size
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def apply_clahe(img01, clip_limit=2.0, tile=(8, 8)):
    """CLAHE : égalisation locale de l'histogramme (atténue les variations d'éclairage).
    CLAHE travaille sur des entiers 0-255, d'où la conversion aller-retour."""
    img8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    return clahe.apply(img8).astype(np.float32) / 255.0


class Preprocessor(BaseEstimator, TransformerMixin):
    """Pipeline de prétraitement : gris -> redimensionnement -> CLAHE (option)
    -> normalisation [0, 1] -> standardisation par pixel (option)."""

    def __init__(self, size=(64, 64), use_clahe=False, standardize=False):
        self.size = size
        self.use_clahe = use_clahe
        self.standardize = standardize

    def _prepare(self, X):
        out = []
        for img in X:
            img = to_gray(img).astype(np.float32)
            if img.max() > 1.0:          # image en 0-255 -> ramener à [0, 1]
                img = img / 255.0
            img = resize(img, self.size)
            if self.use_clahe:
                img = apply_clahe(img)
            out.append(np.clip(img, 0.0, 1.0))
        return np.stack(out).astype(np.float32)

    def fit(self, X, y=None):
        if self.standardize:
            Xp = self._prepare(X)
            self.mean_ = Xp.mean(axis=0)            # calculé sur le Train uniquement
            self.std_ = Xp.std(axis=0) + 1e-6       # évite la division par zéro
        return self

    def transform(self, X):
        Xp = self._prepare(X)
        if self.standardize:
            Xp = ((Xp - self.mean_) / self.std_).astype(np.float32)
        return Xp


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data_loading import load_olivetti, get_split

    X, y = load_olivetti()
    X_train, X_test, y_train, y_test = get_split(X, y)

    # Configuration de base (ce que recevront Omar et Eya par défaut)
    prep = Preprocessor(size=(64, 64), use_clahe=False, standardize=False)
    Xtr = prep.fit(X_train).transform(X_train)
    Xte = prep.transform(X_test)
    print("Base     :", Xtr.shape, Xtr.dtype, "| plage", Xtr.min(), "à", Xtr.max())

    # Avec CLAHE
    prep_c = Preprocessor(size=(64, 64), use_clahe=True)
    Xtr_c = prep_c.fit(X_train).transform(X_train)
    print("CLAHE    :", Xtr_c.shape, "| plage", Xtr_c.min(), "à", Xtr_c.max())

    # Avec standardisation : les statistiques viennent du Train seul
    prep_s = Preprocessor(size=(64, 64), standardize=True)
    Xtr_s = prep_s.fit(X_train).transform(X_train)
    Xte_s = prep_s.transform(X_test)
    print(f"Standard.: moyenne Train = {Xtr_s.mean():.3f}, moyenne Test = {Xte_s.mean():.3f}")

    # Autre taille
    prep_32 = Preprocessor(size=(32, 32))
    print("Taille 32:", prep_32.fit(X_train).transform(X_train).shape)

    # Figure avant / après
    os.makedirs("results/figures", exist_ok=True)
    idx = [0, 25, 90, 150]
    fig, axes = plt.subplots(3, len(idx), figsize=(8, 6.5))
    for j, i in enumerate(idx):
        axes[0, j].imshow(X_train[i], cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(Xtr[i], cmap="gray", vmin=0, vmax=1)
        axes[2, j].imshow(Xtr_c[i], cmap="gray", vmin=0, vmax=1)
    for ax in axes.ravel():
        ax.axis("off")
    for r, name in enumerate(["Original", "Prétraité (base)", "Avec CLAHE"]):
        axes[r, 0].set_title(name, fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig("results/figures/05_pretraitement.png", dpi=150)
    print("Figure : results/figures/05_pretraitement.png")