"""Étude de l'impact du nombre de composantes PCA."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from sklearn.svm import SVC
from data_loading import load_olivetti
from splitting import stratified_indices
from pipelines import make_pca_pipeline
from evaluation import evaluate_model


def main():
    root = Path(__file__).resolve().parents[1]
    X, y = load_olivetti()
    train, test = stratified_indices(y, random_state=42)
    rows = []
    for components in [10, 20, 40, 80, 120]:
        result = evaluate_model(
            make_pca_pipeline(SVC(C=10), n_components=components),
            X[train], y[train], X[test], y[test], f"PCA_SVM_{components}"
        )
        result.pop("confusion_matrix"); result.pop("predictions")
        result["n_components"] = components
        rows.append(result)
        print(components, result["accuracy"], result["f1_macro"])
    pd.DataFrame(rows).to_csv(root / "results/tables/pca_components_study.csv", index=False)


if __name__ == "__main__":
    main()
