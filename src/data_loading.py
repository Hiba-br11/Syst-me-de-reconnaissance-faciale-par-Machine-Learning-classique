import numpy as np
from sklearn.datasets import fetch_olivetti_faces
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def load_olivetti():
    data = fetch_olivetti_faces()      
    X = data.images.astype(np.float32)  
    y = data.target.astype(int)         
    return X, y



def build_metadata(y):
    df = pd.DataFrame({"image_id": np.arange(len(y)), "label": y})
    df["subject"] = "s" + (df["label"] + 1).astype(str)
    df["image_num"] = df.groupby("label").cumcount() + 1
    return df


def build_label_map(df):
    return (df[["label", "subject"]]
            .drop_duplicates()
            .sort_values("label")
            .reset_index(drop=True))

def get_split(X, y, test_size=0.3, random_state=42):
    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


if __name__ == "__main__":
    X, y = load_olivetti()
    X_train, X_test, y_train, y_test = get_split(X, y)

    print("Train :", X_train.shape, "| Test :", X_test.shape)
    print("images par personne en Train :", np.unique(np.bincount(y_train)))
    print("images par personne en Test  :", np.unique(np.bincount(y_test)))

    
    _, _, y_train2, _ = get_split(X, y)
    print("reproductible :", np.array_equal(y_train, y_train2))

    
    train_set = {img.tobytes() for img in X_train}
    overlap = sum(img.tobytes() in train_set for img in X_test)
    print("images communes Train/Test :", overlap)