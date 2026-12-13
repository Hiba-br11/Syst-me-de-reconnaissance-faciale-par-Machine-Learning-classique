"""Métriques et mesure des temps pour une comparaison équitable."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report,
)


def evaluate_model(model, X_train, y_train, X_test, y_test, name="model"):
    """Entraîne une fois et mesure train/prediction/métriques sur le Test."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time = time.perf_counter() - start
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "fit_time_s": fit_time,
        "predict_time_ms_per_image": predict_time / len(X_test) * 1000,
        "n_test": len(y_test),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "predictions": predictions,
    }


def results_table(results):
    """Convertit des résultats d'évaluation en tableau sérialisable."""
    columns = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
               "fit_time_s", "predict_time_ms_per_image", "n_test"]
    return pd.DataFrame([{key: result[key] for key in columns} for result in results])


def save_results(results, path):
    """Sauvegarde les métriques hors matrices et prédictions."""
    results_table(results).to_csv(path, index=False)
