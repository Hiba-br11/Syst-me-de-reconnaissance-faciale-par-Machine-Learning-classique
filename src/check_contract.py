import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline_data import prepare_data

X_train, X_test, y_train, y_test = prepare_data()

# Vérifications automatiques du contrat
assert X_train.ndim == 3 and X_test.ndim == 3, "X doit avoir la forme (N, H, W)"
assert X_train.dtype == np.float32, "X doit être en float32"
assert 0.0 <= X_train.min() and X_train.max() <= 1.0, "pixels hors de [0, 1]"
assert 0.0 <= X_test.min() and X_test.max() <= 1.0, "pixels hors de [0, 1]"
assert len(X_train) == len(y_train) and len(X_test) == len(y_test), "X et y désalignés"
assert set(np.unique(y_train)) == set(np.unique(y_test)), "identités différentes Train/Test"
assert not np.isnan(X_train).any() and not np.isnan(X_test).any(), "NaN détectés"
print("Contrat respecté.")
print("Train :", X_train.shape, "| Test :", X_test.shape)

# Contrôle visuel : 10 images de Train, 10 images de Test, avec leur label
os.makedirs("results/figures", exist_ok=True)
fig, axes = plt.subplots(2, 10, figsize=(14, 3.4))
for j in range(10):
    axes[0, j].imshow(X_train[j], cmap="gray", vmin=0, vmax=1)
    axes[0, j].set_title(f"Train {y_train[j]}", fontsize=7)
    axes[1, j].imshow(X_test[j], cmap="gray", vmin=0, vmax=1)
    axes[1, j].set_title(f"Test {y_test[j]}", fontsize=7)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig("results/figures/06_controle_final.png", dpi=150)
print("Figure : results/figures/06_controle_final.png")