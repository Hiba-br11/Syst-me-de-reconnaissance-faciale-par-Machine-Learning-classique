import os
import re
import numpy as np
import pandas as pd
import cv2

PATTERN = re.compile(r"(yaleB\d+)_P00A([+-]\d{3})E([+-]\d{2})\.pgm$")


def load_yale_b(root="data/raw/CroppedYale", size=(96, 84)):
    records, images = [], []
    for subject in sorted(os.listdir(root)):
        folder = os.path.join(root, subject)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            m = PATTERN.match(fname)
            if m is None:        
                continue
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_UNCHANGED)
            if img is None:     
                print("Fichier illisible, ignoré :", fname)
                continue
            h, w = size
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            images.append(img.astype(np.float32) / 255.0)
            records.append({"subject": m.group(1),
                            "azimuth": int(m.group(2)),
                            "elevation": int(m.group(3)),
                            "file": fname})
    df = pd.DataFrame(records)
    labels = {s: i for i, s in enumerate(sorted(df["subject"].unique()))}
    df["label"] = df["subject"].map(labels)
    X = np.stack(images).astype(np.float32)
    y = df["label"].to_numpy()
    return X, y, df


def split_by_lighting(df, max_angle=20):
    frontal = (df["azimuth"].abs() <= max_angle) & (df["elevation"].abs() <= max_angle)
    return np.where(frontal)[0], np.where(~frontal)[0]


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, y, df = load_yale_b()
    print("X :", X.shape, X.dtype, "| pixels", X.min(), "à", X.max())
    print("personnes :", len(np.unique(y)))
    counts = np.bincount(y)
    print("images par personne (min, max) :", counts.min(), counts.max())
    print("azimut :", df["azimuth"].min(), "à", df["azimuth"].max(),
          "| élévation :", df["elevation"].min(), "à", df["elevation"].max())

    idx_train, idx_test = split_by_lighting(df)
    print("Train (éclairage frontal) :", len(idx_train),
          "| Test (éclairage extrême) :", len(idx_test))
    print("personnes présentes dans les deux :",
          len(set(y[idx_train]) & set(y[idx_test])))

    
    os.makedirs("results/figures", exist_ok=True)
    rows = np.where(df["label"] == 0)[0]
    pick = rows[np.linspace(0, len(rows) - 1, 10).astype(int)]
    fig, axes = plt.subplots(1, 10, figsize=(14, 2.4))
    for ax, i in zip(axes, pick):
        ax.imshow(X[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"A{df['azimuth'][i]} E{df['elevation'][i]}", fontsize=6)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/figures/07_yaleb_eclairages.png", dpi=150)
    print("Figure : results/figures/07_yaleb_eclairages.png")