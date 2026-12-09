import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # sauvegarde des figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt

from data_loading import load_olivetti

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)

X, y = load_olivetti()

# 1. Images par personne
counts = np.bincount(y)
plt.figure(figsize=(9, 3))
plt.bar(range(len(counts)), counts)
plt.xlabel("Identité (label)")
plt.ylabel("Nombre d'images")
plt.title("Images par personne")
plt.tight_layout()
plt.savefig(f"{OUT}/01_images_par_personne.png", dpi=150)
plt.close()

# 2. Échantillons : 5 personnes x 10 images
n_people, n_imgs = 5, 10
fig, axes = plt.subplots(n_people, n_imgs, figsize=(12, 6.5))
for p in range(n_people):
    idx = np.where(y == p)[0][:n_imgs]
    for j, i in enumerate(idx):
        axes[p, j].imshow(X[i], cmap="gray", vmin=0, vmax=1)
        axes[p, j].axis("off")
    axes[p, 0].set_title(f"label {p}", fontsize=8, loc="left")
plt.suptitle("Échantillons : 5 personnes x 10 images")
plt.tight_layout()
plt.savefig(f"{OUT}/02_echantillons.png", dpi=150)
plt.close()

# 3. Visage moyen et variabilité par pixel
mean_face = X.mean(axis=0)
std_face = X.std(axis=0)
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(mean_face, cmap="gray"); axes[0].set_title("Visage moyen")
axes[1].imshow(std_face, cmap="hot"); axes[1].set_title("Écart type par pixel")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/03_visage_moyen.png", dpi=150)
plt.close()

# 4. Luminosité par image + détection d'anomalies
brightness = X.mean(axis=(1, 2))
plt.figure(figsize=(6, 3))
plt.hist(brightness, bins=30)
plt.xlabel("Luminosité moyenne d'une image")
plt.ylabel("Nombre d'images")
plt.title("Distribution de la luminosité")
plt.tight_layout()
plt.savefig(f"{OUT}/04_luminosite.png", dpi=150)
plt.close()

# 5. Rapport texte
print("Forme de X :", X.shape, "| valeurs :", X.min(), "à", X.max())
print("Images par personne (min, max) :", counts.min(), counts.max())
print(f"Luminosité moyenne : {brightness.mean():.3f} "
      f"(min {brightness.min():.3f}, max {brightness.max():.3f})")

low, high = np.argsort(brightness)[:3], np.argsort(brightness)[-3:]
print("3 images les plus sombres (index, label) :", [(int(i), int(y[i])) for i in low])
print("3 images les plus claires (index, label) :", [(int(i), int(y[i])) for i in high])

hashes = [img.tobytes() for img in X]
print("Images en double :", len(hashes) - len(set(hashes)))
print("Valeurs manquantes (NaN) :", int(np.isnan(X).sum()))
print("Figures sauvegardées dans :", OUT)